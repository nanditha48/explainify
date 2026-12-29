"""
Builds the Under the Hood code catalogue and system map from the manifests in `learning/`.

    cd backend && python -m learning_tools.build_catalogue          # regenerate (all or nothing)
    cd backend && python -m learning_tools.build_catalogue --check  # compare, write nothing

Inputs (hand-written, reviewed): `learning/system-map.toml`, `learning/coverage.toml` and one
`learning/concepts/<id>.toml` per concept. Code is named by SYMBOL (`file::Class.method`), never by
line number; line notes are anchored to a fragment of code.

Output (generated, committed): `frontend/src/app/features/learn/content/` holds one JSON file per
code entry and per concept, `system-map.json` and the `index.ts` loaders.

The generator is all or nothing. It builds everything in memory, collects every problem (manifest,
entry and what is wrong) and writes nothing unless there are none. It then writes the output to a
temporary directory and moves it into place. Every snippet is read from the committed file
(`git show HEAD:<path>`) and recorded with the last commit that changed that file and the file's
blob hash. A file with uncommitted changes, an untracked or ignored file, or a file outside the
allowed directories is refused. See docs/part2-redesign-spec.md §5.
"""

import argparse
import ast
import json
import os
import re
import shutil
import sys
import textwrap
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from pygments import lex
from pygments.lexers import PostgresLexer, PythonLexer, TypeScriptLexer
from pygments.token import STANDARD_TYPES

from learning_tools.callers import CallGraph, module_name
from learning_tools.git_repo import GitError, GitRepo
from learning_tools.symbols import SymbolError, extent, ts_code_only
from learning_tools.text import blocks, headings, inline

# Snippets may only come from these directories. This list lives in code, not in a manifest, so a
# manifest can't widen it.
ALLOWED_PREFIXES = ("backend/app/", "backend/evaluation/", "backend/training/scripts/", "frontend/src/app/")
OUTPUT_DIR = "frontend/src/app/features/learn/content"
LANGUAGES = {".py": "python", ".ts": "typescript", ".sql": "sql"}
MAX_SNIPPET_LINES = 160  # a longer symbol is an error (pick a smaller one), never a truncated snippet
LAYERS = ("interface", "api", "orchestration", "retrieval", "models", "quality", "memory", "training")
# The node pictures the Explorer can draw (frontend/src/app/features/learn/explorer/icons.ts).
ICONS = ("screen", "door", "spark", "answer", "flow", "scroll", "plug", "scissors", "library", "compass", "search",
         "merge", "podium", "magnifier", "chip", "brain", "check", "recorder", "grade", "notebook", "person", "flask")
LEARN_KEYS = ("friendly", "what", "why", "takes", "gives")
ID = re.compile(r"^[a-z0-9][a-z0-9.-]*[a-z0-9]$")
ALIAS = re.compile(r"^[a-z0-9]+( [a-z0-9]+)*$")
# Concept pages live at /how-ai-works/<id>, beside these fixed pages: an id may not take their names.
RESERVED_CONCEPT_IDS = {"paths", "playground"}

SECRET_PATTERNS = (
    ("credentials in a URL", re.compile(r"://[^/\s:@'\"]+:[^/\s@'\"]+@")),
    ("a password, secret, key or token assigned a literal value", re.compile(
        r"(?i)\b(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?key|auth[_-]?token|token)\b"
        r"\s*[:=]\s*[\"'][^\"'\s]{4,}[\"']")),
    ("a private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("an AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("a provider API token", re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{20,}|\bgh[pousr]_[A-Za-z0-9]{30,}"
                                        r"|\bxox[abpr]-[A-Za-z0-9-]{10,}")),
)
# The only line allowed to match a pattern: the local development database default (spec §5.4).
SECRET_SCAN_EXCLUSIONS = frozenset({
    ("backend/app/core/config.py",
     '    database_url: str = "postgresql://explainify:explainify@localhost:5433/explainify"'),
})

TRACING_CALLS = {"span": 0, "mark": 0, "record_since_start": 0, "trace_scope": 1}


class CatalogueErrors(Exception):
    def __init__(self, errors: list[str]):
        super().__init__("\n".join(errors))
        self.errors = errors


@dataclass
class Problems:
    errors: list[str] = field(default_factory=list)

    def add(self, where: str, message: str) -> None:
        self.errors.append(f"{where}: {message}")


# --- Manifests -------------------------------------------------------------------------------------

def _load_toml(path: Path, rel: str, problems: Problems) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        problems.add(rel, "manifest not found")
    except tomllib.TOMLDecodeError as exc:
        problems.add(rel, f"invalid TOML: {exc}")
    return {}


def _keys(obj: dict, where: str, required: set[str], optional: set[str], problems: Problems) -> bool:
    missing = required - obj.keys()
    unknown = obj.keys() - required - optional
    for k in sorted(missing):
        problems.add(where, f"missing '{k}'")
    for k in sorted(unknown):
        problems.add(where, f"unknown key '{k}'")
    return not missing


def _text(obj: dict, key: str, where: str, problems: Problems, required: bool = True) -> str:
    value = obj.get(key, "")
    if not isinstance(value, str) or (required and not value.strip()):
        problems.add(where, f"'{key}' must be non-empty text")
        return ""
    return value.strip()


# --- Code entries ----------------------------------------------------------------------------------

@dataclass
class Entry:
    id: str
    manifest: str
    file: str
    symbol: str
    spec: dict
    language: str = ""
    start: int = 0
    end: int = 0
    snippet: str = ""
    commit: str = ""
    blob: str = ""
    lines: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    @property
    def where(self) -> str:
        return f"{self.manifest} · entry '{self.id}'"


def _allowed(path: str) -> str | None:
    """Why `path` may not be catalogued, or None when it may."""
    if path.startswith("/") or ".." in path.split("/") or "\\" in path:
        return "must be a plain repo-relative path"
    if any(part.startswith(".") for part in path.split("/")):
        return "hidden files and directories (e.g. .env) are never catalogued"
    if path.startswith(OUTPUT_DIR + "/"):
        return "the generated catalogue can't catalogue itself"
    if not path.startswith(ALLOWED_PREFIXES):
        return f"outside the allowed directories ({', '.join(ALLOWED_PREFIXES)})"
    if Path(path).suffix not in LANGUAGES:
        return f"unsupported file type '{Path(path).suffix}'"
    return None


def _highlight(language: str, snippet: str) -> list[list[list[str]]]:
    lexer = {"python": PythonLexer, "typescript": TypeScriptLexer, "sql": PostgresLexer}[language](
        stripnl=False, ensurenl=False, tabsize=0)
    lines: list[list[list[str]]] = [[]]
    for ttype, value in lex(snippet, lexer):
        cls = STANDARD_TYPES.get(ttype)
        t = ttype
        while cls is None and t.parent is not None:
            t = t.parent
            cls = STANDARD_TYPES.get(t)
        cls = cls or ""
        for i, piece in enumerate(value.split("\n")):
            if i:
                lines.append([])
            if piece:
                line = lines[-1]
                if line and line[-1][0] == cls:
                    line[-1][1] += piece
                else:
                    line.append([cls, piece])
    text = "\n".join("".join(p[1] for p in line) for line in lines)
    if text != snippet:
        raise ValueError("highlighting changed the text")
    return lines


def _secret_findings(entry: Entry) -> list[str]:
    found = []
    for offset, line in enumerate(entry.snippet.split("\n")):
        if (entry.file, line) in SECRET_SCAN_EXCLUSIONS:
            continue
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(line):
                found.append(f"line {entry.start + offset} looks like {label}")
    return found


def _occurrences(haystack: str, needle: str) -> list[int]:
    out, i = [], haystack.find(needle)
    while i != -1:
        out.append(i)
        i = haystack.find(needle, i + 1)
    return out


def _resolve_entry(entry: Entry, repo: GitRepo, problems: Problems) -> None:
    where = entry.where
    reason = _allowed(entry.file)
    if reason:
        problems.add(where, f"file '{entry.file}' {reason}")
        return
    try:
        if not repo.is_tracked(entry.file) or not repo.in_head(entry.file):
            problems.add(where, f"file '{entry.file}' doesn't exist in HEAD (missing or untracked)")
            return
        if repo.is_ignored(entry.file):
            problems.add(where, f"file '{entry.file}' is git-ignored")
            return
        if not repo.is_clean(entry.file):
            problems.add(where, f"file '{entry.file}' has uncommitted changes: commit it, then regenerate")
            return
        raw = repo.show(entry.file)
        head_blob = repo.blob(entry.file)
        commit = repo.last_commit(entry.file)
        commit_blob = repo.blob(entry.file, commit)
        work_blob = repo.hash_object(entry.file)
    except GitError as exc:
        problems.add(where, str(exc))
        return
    if not (head_blob == commit_blob == work_blob):
        problems.add(where, f"blob hash mismatch for '{entry.file}': commit {commit[:12]} has {commit_blob[:12]}, "
                            f"HEAD has {head_blob[:12]}, working copy has {work_blob[:12]}")
        return
    try:
        source = raw.decode("utf-8")
    except UnicodeDecodeError:
        problems.add(where, f"file '{entry.file}' isn't UTF-8 text")
        return
    entry.language = LANGUAGES[Path(entry.file).suffix]
    try:
        ext = extent(entry.language, source, entry.symbol)
    except SymbolError as exc:
        problems.add(where, f"{entry.file}: {exc}")
        return
    if ext.end - ext.start + 1 > MAX_SNIPPET_LINES:
        problems.add(where, f"'{entry.symbol}' is {ext.end - ext.start + 1} lines (limit {MAX_SNIPPET_LINES}): "
                            "catalogue a smaller symbol rather than a truncated one")
        return
    file_lines = source.split("\n")
    entry.start, entry.end = ext.start, ext.end
    entry.snippet = "\n".join(file_lines[ext.start - 1:ext.end])
    # Byte-for-byte: the snippet is exactly these lines of the committed file.
    committed = "\n".join(repo.show(entry.file).decode("utf-8").split("\n")[ext.start - 1:ext.end])
    if committed != entry.snippet:
        problems.add(where, "the extracted snippet differs from the committed file")
        return
    entry.commit, entry.blob = commit, head_blob
    for finding in _secret_findings(entry):
        problems.add(where, f"secret scan: {finding}")
    try:
        entry.lines = _highlight(entry.language, entry.snippet)
    except ValueError as exc:
        problems.add(where, str(exc))
    notes = entry.spec.get("note", [])
    if not isinstance(notes, list):
        problems.add(where, "'note' must be a list of [[code.note]] tables")
        notes = []
    for n, note in enumerate(notes, start=1):
        nwhere = f"{where} · note {n}"
        if not _keys(note, nwhere, {"anchor", "beginner", "technical"}, set(), problems):
            continue
        anchor = note["anchor"]
        if not isinstance(anchor, str) or not anchor.strip() or "\n" in anchor:
            problems.add(nwhere, "the anchor must be one line of code text")
            continue
        hits = _occurrences(entry.snippet, anchor)
        if not hits:
            problems.add(nwhere, f"anchor {anchor!r} isn't in the snippet of '{entry.symbol}'")
            continue
        if len(hits) > 1:
            problems.add(nwhere, f"anchor {anchor!r} occurs {len(hits)} times in the snippet: make it unique")
            continue
        line = entry.start + entry.snippet.count("\n", 0, hits[0])
        if not entry.start <= line <= entry.end:
            problems.add(nwhere, "the note points outside its snippet")
            continue
        entry.notes.append({"n": n, "line": line, "anchor": anchor,
                            "beginner": inline(" ".join(_text(note, "beginner", nwhere, problems).split())),
                            "technical": inline(" ".join(_text(note, "technical", nwhere, problems).split()))})


def _qualname(entry: Entry) -> str | None:
    """The module:qualname a trace's code_ref uses for this entry (Python only)."""
    return f"{module_name(entry.file)}:{entry.symbol}" if entry.language == "python" else None


# --- What the backend can emit ---------------------------------------------------------------------

def _call_name(node: ast.Call) -> str | None:
    f = node.func
    if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "tracing":
        return f.attr
    return None


def _dict_keys(tree: ast.Module, name: str) -> list[str] | None:
    for node in tree.body:
        value = None
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            value = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            value = node.value
        if isinstance(value, ast.Dict) and all(isinstance(k, ast.Constant) and isinstance(k.value, str)
                                               for k in value.keys):
            return [k.value for k in value.keys]  # type: ignore[union-attr]
    return None


def inventory(sources: dict[str, str], coverage: dict, problems: Problems) -> tuple[dict, dict, list]:
    """Span names (→ where) and code refs (→ where) the backend can emit, found with `ast`.

    Dynamic span names must be declared in coverage.toml and are expanded from the code; dynamic
    code refs must be declared too (they are listed, not expanded)."""
    spans: dict[str, list[str]] = {}
    refs: dict[str, list[str]] = {}
    dynamic_refs: list[dict] = []
    declared_spans = {(d.get("file"), d.get("prefix")): d for d in coverage.get("dynamic_span", [])}
    declared_refs = {(d.get("file"), d.get("expression")): d for d in coverage.get("dynamic_code_ref", [])}
    used_span_decl, used_ref_decl = set(), set()
    for path, text in sorted(sources.items()):
        if path == "backend/app/core/tracing.py":
            continue  # the tracer itself passes names through; it emits none of its own
        tree = ast.parse(text)
        module = module_name(path)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            here = f"{path}:{node.lineno}"
            name = _call_name(node)
            if name in TRACING_CALLS:
                idx = TRACING_CALLS[name]
                arg = node.args[idx] if len(node.args) > idx else next(
                    (k.value for k in node.keywords if k.arg in ("name", "root_name")), None)
                if arg is None and name == "trace_scope":
                    spans.setdefault("request", []).append(here)
                elif isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    spans.setdefault(arg.value, []).append(here)
                elif (isinstance(arg, ast.JoinedStr) and len(arg.values) == 2
                      and isinstance(arg.values[0], ast.Constant) and isinstance(arg.values[1], ast.FormattedValue)
                      and (path, arg.values[0].value) in declared_spans):
                    decl = declared_spans[(path, arg.values[0].value)]
                    used_span_decl.add((path, arg.values[0].value))
                    keys = _dict_keys(tree, decl.get("names_from", ""))
                    if not keys:
                        problems.add("learning/coverage.toml",
                                     f"dynamic span {arg.values[0].value}… in {path}: '{decl.get('names_from')}' "
                                     "is not a module-level dict literal with text keys")
                    for key in keys or []:
                        spans.setdefault(arg.values[0].value + key, []).append(here)
                else:
                    problems.add("learning/coverage.toml",
                                 f"{here}: span name {ast.unparse(arg) if arg else '?'} isn't a literal and isn't "
                                 "declared as a dynamic span")
            for kw in node.keywords:
                if kw.arg != "code_ref":
                    continue
                v = kw.value
                if isinstance(v, ast.Constant) and isinstance(v.value, str):
                    refs.setdefault(v.value, []).append(here)
                elif (isinstance(v, ast.JoinedStr) and len(v.values) == 2
                      and isinstance(v.values[0], ast.FormattedValue)
                      and isinstance(v.values[0].value, ast.Name) and v.values[0].value.id == "__name__"
                      and isinstance(v.values[1], ast.Constant) and str(v.values[1].value).startswith(":")):
                    refs.setdefault(module + str(v.values[1].value), []).append(here)
                else:
                    expr = ast.unparse(v)
                    if (path, expr) in declared_refs:
                        used_ref_decl.add((path, expr))
                        dynamic_refs.append({"file": path, "line": node.lineno, "expression": expr,
                                             "why": str(declared_refs[(path, expr)].get("why", ""))})
                    else:
                        problems.add("learning/coverage.toml",
                                     f"{here}: code_ref {expr} isn't a literal and isn't declared as dynamic")
    for key in declared_spans.keys() - used_span_decl:
        problems.add("learning/coverage.toml", f"declared dynamic span {key[1]}… in {key[0]} isn't in the code")
    for key in declared_refs.keys() - used_ref_decl:
        problems.add("learning/coverage.toml", f"declared dynamic code_ref {key[1]} in {key[0]} isn't in the code")
    return spans, refs, sorted(dynamic_refs, key=lambda d: (d["file"], d["line"]))


# --- Build -----------------------------------------------------------------------------------------

def _identifier_line(entry: Entry, name: str) -> int | None:
    """First line of `entry` where `name` is used as an identifier (not in a comment or string)."""
    if entry.language == "python":
        try:
            tree = ast.parse(textwrap.dedent(entry.snippet))
        except SyntaxError:
            return None
        hits = sorted(n.lineno for n in ast.walk(tree)
                      if (isinstance(n, ast.Name) and n.id == name) or (isinstance(n, ast.Attribute) and n.attr == name))
        return entry.start + hits[0] - 1 if hits else None
    code = ts_code_only(entry.snippet) if entry.language == "typescript" else entry.snippet
    m = re.search(rf"(?<![\w$]){re.escape(name)}(?![\w$])", code)
    return entry.start + code.count("\n", 0, m.start()) if m else None


def build(root: Path) -> dict[str, bytes]:
    """The whole output, as {relative path: bytes}. Raises CatalogueErrors listing every problem."""
    root = Path(root).resolve()
    repo = GitRepo(root)
    problems = Problems()
    learning = root / "learning"
    system = _load_toml(learning / "system-map.toml", "learning/system-map.toml", problems)
    coverage = _load_toml(learning / "coverage.toml", "learning/coverage.toml", problems)
    concept_files = sorted((learning / "concepts").glob("*.toml"))
    concepts_raw = [(f"learning/concepts/{p.name}", _load_toml(p, f"learning/concepts/{p.name}", problems))
                    for p in concept_files]
    if problems.errors:
        raise CatalogueErrors(problems.errors)

    # Code entries, from every manifest.
    entries: dict[str, Entry] = {}
    references: list[tuple[str, str]] = []  # (where, id): a concept reusing an entry defined elsewhere
    owners: list[tuple[str, list[dict]]] = [("learning/system-map.toml", system.get("code", []))]
    owners += [(rel, data.get("code", [])) for rel, data in concepts_raw]
    for rel, specs in owners:
        for spec in specs:
            where = f"{rel} · [[code]] {spec.get('id', '?')}"
            if rel != "learning/system-map.toml" and set(spec) == {"id"}:
                references.append((where, spec["id"]))  # checked once every entry is known
                continue
            if not _keys(spec, where, {"id", "source"}, {"title", "inputs", "outputs", "note"}, problems):
                continue
            eid, source = spec["id"], spec["source"]
            if not isinstance(eid, str) or not ID.match(eid):
                problems.add(where, "id must be lowercase letters, digits, '.' and '-'")
                continue
            if eid in entries:
                problems.add(where, f"duplicate code entry id (also in {entries[eid].manifest})")
                continue
            if not isinstance(source, str) or source.count("::") != 1:
                problems.add(where, "source must be 'path/to/file::Symbol'")
                continue
            file, symbol = source.split("::")
            entries[eid] = Entry(eid, rel, file, symbol, spec)
    for where, eid in references:
        if eid not in entries:
            problems.add(where, f"no code entry '{eid}' is defined in any manifest")
    for entry in entries.values():
        _resolve_entry(entry, repo, problems)

    # Committed backend sources: for callers, span names and code refs.
    try:
        py_files = [p for p in repo.ls_files("backend/app") if p.endswith(".py")]
        sources = {p: repo.show(p).decode("utf-8") for p in py_files}
    except GitError as exc:
        raise CatalogueErrors([f"git: {exc}"]) from exc
    graph = CallGraph(sources)
    spans, refs, dynamic_refs = inventory(sources, coverage, problems)

    by_location = {(e.file, e.symbol): e for e in entries.values() if e.language == "python"}

    def entry_for(file: str, qual: str) -> Entry | None:
        """The catalogue entry a caller belongs to: its own symbol, else its enclosing class."""
        parts = qual.split(".")
        for i in range(len(parts), 0, -1):
            hit = by_location.get((file, ".".join(parts[:i])))
            if hit:
                return hit
        return None

    called_by: dict[str, list[dict]] = {}
    calls: dict[str, list[dict]] = {e: [] for e in entries}
    for e in entries.values():
        if e.language != "python" or not e.start:
            called_by[e.id] = []
            continue
        sites = []
        for site in graph.callers(e.file, e.symbol):
            caller_entry = entry_for(site.file, site.caller)
            sites.append({"symbol": site.caller, "file": site.file, "line": site.line, "how": "static",
                          "entry": caller_entry.id if caller_entry else None})
            if caller_entry and caller_entry.id != e.id and all(c["entry"] != e.id for c in calls[caller_entry.id]):
                calls[caller_entry.id].append({"entry": e.id, "symbol": e.symbol})
        called_by[e.id] = sites

    # Code refs: which entry explains each one (the most specific entry that contains it).
    explained: dict[str, str] = {}
    for ref in refs:
        module, _, qual = ref.partition(":")
        best = None
        for e in entries.values():
            q = _qualname(e)
            if not q:
                continue
            emod, _, equal = q.partition(":")
            if emod == module and (qual == equal or qual.startswith(equal + ".")):
                if best is None or len(equal) > len(best.symbol):
                    best = e
        if best:
            explained[ref] = best.id
    # The index the browser uses to open a span's code: every literal code_ref explained above, plus
    # the exact module:qualname of each Python entry. The second covers code_refs computed at run time
    # (a LangGraph node names the node function that ran), but only when exactly one entry is that
    # function: a trace never opens code that isn't exactly what it names.
    ref_index = dict(explained)
    by_qualname: dict[str, list[str]] = {}
    for e in entries.values():
        q = _qualname(e)
        if q:
            by_qualname.setdefault(q, []).append(e.id)
    for q, ids in by_qualname.items():
        if len(ids) == 1:
            ref_index.setdefault(q, ids[0])
    not_yet = coverage.get("not_yet_explained", [])
    external = coverage.get("external", [])
    for name, listed in (("not_yet_explained", not_yet), ("external", external)):
        if not isinstance(listed, list) or not all(isinstance(x, str) for x in listed):
            problems.add("learning/coverage.toml", f"'{name}' must be a list of code refs")
    for ref in sorted(refs):
        if ref not in explained and ref not in not_yet and ref not in external:
            problems.add("learning/coverage.toml",
                         f"code_ref '{ref}' ({refs[ref][0]}) has no catalogue entry and isn't listed as "
                         "not_yet_explained or external")
    for ref in [*not_yet, *external]:
        if ref not in refs:
            problems.add("learning/coverage.toml", f"listed code_ref '{ref}' isn't emitted anywhere in backend/app")
        elif ref in explained:
            problems.add("learning/coverage.toml",
                         f"code_ref '{ref}' is explained by entry '{explained[ref]}': remove it from the list")
    for ref in external:
        if ref.startswith(("app.", "evaluation.", "training.")):
            problems.add("learning/coverage.toml", f"'{ref}' is Explainify's own code, not external")

    # Concepts (ids first, so components can refer to them).
    concept_ids = {data.get("id") for _, data in concepts_raw}

    # Components and the span mapping.
    components = system.get("component", [])
    comp_ids: set[str] = set()
    span_owner: dict[str, str] = {}
    comp_out = []
    for comp in components:
        where = f"learning/system-map.toml · component '{comp.get('id', '?')}'"
        if not _keys(comp, where, {"id", "layer", "name", "in_production", "span_names", "code", "beginner",
                                   "technical", "icon", *LEARN_KEYS}, {"concepts"}, problems):
            continue
        cid = comp["id"]
        if not ID.match(cid) or cid in comp_ids:
            problems.add(where, "id must be unique, lowercase letters, digits, '.' and '-'")
            continue
        comp_ids.add(cid)
        if comp["layer"] not in LAYERS:
            problems.add(where, f"layer must be one of {', '.join(LAYERS)}")
        if comp["icon"] not in ICONS:
            problems.add(where, f"icon must be one of {', '.join(ICONS)}")
        for k in LEARN_KEYS:
            _text(comp, k, where, problems)
        for s in comp["span_names"]:
            if s not in spans:
                problems.add(where, f"span '{s}' isn't emitted anywhere in backend/app")
            elif s in span_owner:
                problems.add(where, f"span '{s}' is already mapped to component '{span_owner[s]}'")
            else:
                span_owner[s] = cid
        for eid in comp["code"]:
            if eid not in entries:
                problems.add(where, f"code entry '{eid}' doesn't exist")
        for k in comp.get("concepts", []):
            if k not in concept_ids:
                problems.add(where, f"concept '{k}' doesn't exist")
        comp_out.append(comp)
    for s in sorted(spans):
        if s not in span_owner:
            problems.add("learning/system-map.toml", f"span '{s}' ({spans[s][0]}) isn't mapped to any component")

    # Edges: each verified in the code.
    comp_by_id = {c["id"]: c for c in comp_out}
    edges_out: dict[str, list[dict]] = {c["id"]: [] for c in comp_out}
    seen_pairs: set[tuple[str, str]] = set()
    for n, edge in enumerate(system.get("edge", []), start=1):
        where = f"learning/system-map.toml · edge {n} ({edge.get('from', '?')} → {edge.get('to', '?')})"
        if not _keys(edge, where, {"from", "to"}, {"identifier", "text"}, problems):
            continue
        src, dst = comp_by_id.get(edge["from"]), comp_by_id.get(edge["to"])
        if src is None or dst is None:
            problems.add(where, "unknown component")
            continue
        if (edge["from"], edge["to"]) in seen_pairs:
            problems.add(where, "a second edge between the same two components: keep one")
            continue
        seen_pairs.add((edge["from"], edge["to"]))
        src_entries = [entries[e] for e in src["code"] if e in entries and entries[e].start]
        dst_entries = [entries[e] for e in dst["code"] if e in entries and entries[e].start]
        evidence = None
        if "identifier" in edge:
            name = edge["identifier"]
            names_in_dst = {p for e in dst_entries for p in e.symbol.split(".")}
            if name not in names_in_dst:
                problems.add(where, f"'{name}' isn't a symbol of any code entry of '{dst['id']}'")
                continue
            for e in src_entries:
                line = _identifier_line(e, name)
                if line:
                    evidence = {"kind": "identifier", "value": name, "entry": e.id, "file": e.file, "line": line}
                    break
            if not evidence:
                problems.add(where, f"no code entry of '{src['id']}' refers to '{name}'")
                continue
        elif "text" in edge:
            text = edge["text"]
            in_src = next((e for e in src_entries if text in e.snippet), None)
            in_dst = next((e for e in dst_entries if text in e.snippet), None)
            if not (in_src and in_dst):
                problems.add(where, f"the text {text!r} must appear in a code entry of both components")
                continue
            line = in_src.start + in_src.snippet.count("\n", 0, in_src.snippet.index(text))
            evidence = {"kind": "text", "value": text, "entry": in_src.id, "file": in_src.file, "line": line,
                        "matchedIn": in_dst.id}
        else:
            problems.add(where, "an edge needs 'identifier' or 'text' evidence")
            continue
        edges_out[src["id"]].append({"to": dst["id"], "evidence": evidence})

    # Tours: illustrated walkthroughs of a question, each step tied to real components and spans.
    linked = {(a, d["to"]) for a, ds in edges_out.items() for d in ds}
    linked |= {(b, a) for a, b in linked}
    tours_out = []
    tour_ids: set[str] = set()
    for n, tour in enumerate(system.get("tour", []), start=1):
        where = f"learning/system-map.toml · tour {tour.get('id', n)}"
        if not _keys(tour, where, {"id", "title", "question", "step"}, set(), problems):
            continue
        if not ID.match(str(tour["id"])) or tour["id"] in tour_ids:
            problems.add(where, "id must be unique, lowercase letters, digits, '.' and '-'")
            continue
        tour_ids.add(tour["id"])
        in_tour = {c for st in tour["step"] for c in st.get("components", [])}
        steps = []
        for i, st in enumerate(tour["step"], start=1):
            swhere = f"{where} · step {i}"
            if not _keys(st, swhere, {"components", "spans", "say"}, {"when"}, problems):
                continue
            if not st["components"]:
                problems.add(swhere, "a step needs at least one component")
            for c in st["components"]:
                if c not in comp_by_id:
                    problems.add(swhere, f"component '{c}' doesn't exist")
                elif len(in_tour) > 1 and not any((c, o) in linked for o in in_tour if o != c):
                    problems.add(swhere, f"component '{c}' has no edge to any other component of this tour")
            for sp in st["spans"]:
                if sp not in spans:
                    problems.add(swhere, f"span '{sp}' isn't emitted anywhere in backend/app")
                elif span_owner.get(sp) not in st["components"]:
                    problems.add(swhere, f"span '{sp}' belongs to '{span_owner.get(sp)}', which isn't in this step")
            steps.append({"components": st["components"], "spans": st["spans"],
                          "say": inline(" ".join(_text(st, "say", swhere, problems).split())),
                          "when": inline(" ".join(st["when"].split())) if st.get("when") else None})
        tours_out.append({"id": tour["id"], "title": tour["title"], "question": tour["question"], "steps": steps})

    # Concepts.
    doc_cache: dict[str, dict[str, str] | None] = {}

    def doc_heading(source: str, where: str) -> str | None:
        path, _, anchor = source.partition("#")
        if not path.startswith("docs/") or not path.endswith(".md") or not anchor:
            problems.add(where, f"source {source!r} must be 'docs/<file>.md#<heading-anchor>'")
            return None
        if path not in doc_cache:
            try:
                doc_cache[path] = headings(repo.show(path).decode("utf-8")) if repo.in_head(path) else None
            except GitError:
                doc_cache[path] = None
        found = doc_cache[path]
        if found is None:
            problems.add(where, f"design document '{path}' isn't committed")
            return None
        if anchor not in found:
            problems.add(where, f"heading '#{anchor}' isn't in {path}")
            return None
        return found[anchor]

    concepts_out: dict[str, dict] = {}
    alias_owner: dict[str, str] = {}
    for rel, data in concepts_raw:
        where = f"{rel}"
        if not _keys(data, where, {"id", "title", "path", "order", "implemented", "icon", "hook", "summary",
                                   "understand", "visualise", "code", "components", "related", "deep"},
                     {"decision", "aliases", "builds_on"}, problems):
            continue
        cid = data["id"]
        if not ID.match(str(cid)) or Path(rel).stem != cid:
            problems.add(where, "id must match the file name")
            continue
        if cid in RESERVED_CONCEPT_IDS:
            problems.add(where, f"id '{cid}' is the name of a page under /how-ai-works")
            continue
        if data["implemented"] not in ("yes", "partly", "experiment", "general"):
            problems.add(where, "implemented must be yes, partly, experiment or general")
        summary = data["summary"]
        u = data["understand"]
        _keys(summary, f"{where} · summary", {"beginner", "technical"}, set(), problems)
        _keys(u, f"{where} · understand", {"beginner", "technical", "analogy", "why", "everyday", "example", "limits",
                                            "check"}, set(), problems)
        deep = data["deep"]
        _keys(deep, f"{where} · deep", {"terms", "tradeoffs", "interview"}, {"math"}, problems)
        terms = deep.get("terms", [])
        if not terms or not all(isinstance(t, list) and len(t) == 2 and all(isinstance(x, str) and x.strip() for x in t)
                                for t in terms):
            problems.add(f"{where} · deep", "terms must be a non-empty list of [term, meaning] pairs")
            terms = []
        interview = deep.get("interview", [])
        if len(interview) < 2:
            problems.add(f"{where} · deep", "the deep dive needs at least 2 interview questions")
        if not isinstance(data["icon"], str) or not data["icon"].strip() or len(data["icon"]) > 4:
            problems.add(where, "icon must be one emoji")
        if not isinstance(data["related"], list) or cid in data["related"]:
            problems.add(where, "related must list other concepts")
        # Topics on the Learn page that this concept teaches, matched as whole words after the topic
        # is lowercased and every run of other characters becomes one space (frontend: ai-bridge.ts).
        aliases = data.get("aliases", [])
        if not isinstance(aliases, list) or not all(isinstance(a, str) and ALIAS.match(a) for a in aliases):
            problems.add(where, "aliases must be lowercase words (a-z, 0-9) separated by single spaces")
            aliases = []
        for a in aliases:
            if a in alias_owner and alias_owner[a] != cid:
                problems.add(where, f"alias '{a}' is already used by {alias_owner[a]}")
            alias_owner.setdefault(a, cid)
        # The ideas this one builds on, shown as guidance (never a lock). Checked once every concept
        # is known: each must exist and come earlier in the reading order, so there is never a cycle.
        builds_on = data.get("builds_on", [])
        if (not isinstance(builds_on, list) or not all(isinstance(b, str) for b in builds_on)
                or len(set(builds_on)) != len(builds_on) or cid in builds_on):
            problems.add(where, "builds_on must list other concepts, each once")
            builds_on = []
        checks = u.get("check", [])
        if len(checks) < 3:
            problems.add(where, "understand needs at least 3 self-check questions")
        for k in data["components"]:
            if k not in comp_ids:
                problems.add(where, f"component '{k}' doesn't exist")
        visuals = []
        for i, v in enumerate(data["visualise"], start=1):
            vwhere = f"{where} · visualise {i}"
            kind = v.get("kind")
            if kind == "illustration":
                if not _keys(v, vwhere, {"kind", "title", "caption", "stages"}, set(), problems):
                    continue
                if not all(isinstance(s, list) and s and all(isinstance(b, str) for b in s) for s in v["stages"]):
                    problems.add(vwhere, "stages must be lists of box labels")
                    continue
                visuals.append({"kind": "illustration", "title": v["title"], "caption": blocks(v["caption"]),
                                "stages": v["stages"]})
            elif kind == "your-run":
                if not _keys(v, vwhere, {"kind", "title", "caption", "spans", "view"}, set(), problems):
                    continue
                for s in v["spans"]:
                    if s not in spans:
                        problems.add(vwhere, f"span '{s}' isn't emitted anywhere in backend/app")
                if v["view"] not in ("stations", "retrieval"):
                    problems.add(vwhere, "view must be 'stations' or 'retrieval'")
                visuals.append({"kind": "your-run", "title": v["title"], "caption": blocks(v["caption"]),
                                "spans": v["spans"], "view": v["view"]})
            else:
                problems.add(vwhere, "kind must be 'illustration' or 'your-run'")
        code_ids = [c.get("id") for c in data["code"]]
        decisions = []
        for i, d in enumerate(data.get("decision", []), start=1):
            dwhere = f"{where} · decision {i}"
            if not _keys(d, dwhere, {"text", "source"}, set(), problems):
                continue
            heading = doc_heading(d["source"], dwhere)
            if heading:
                decisions.append({"text": blocks(d["text"]), "source": d["source"], "heading": heading})
        try:
            understand = {
                "beginner": blocks(u.get("beginner", "")), "technical": blocks(u.get("technical", "")),
                "analogy": blocks(u.get("analogy", "")), "why": blocks(u.get("why", "")),
                "everyday": blocks(u.get("everyday", "")), "example": blocks(u.get("example", "")),
                "limits": blocks(u.get("limits", "")),
                "check": [{"question": inline(" ".join(_text(q, "question", where, problems).split())), "answer": blocks(q.get("answer", ""))}
                          for q in checks],
            }
            deep_out = {
                "terms": [{"term": t, "meaning": inline(" ".join(m.split()))} for t, m in terms],
                "math": blocks(deep["math"]) if deep.get("math") else [],
                "tradeoffs": blocks(deep.get("tradeoffs", "")),
                "interview": [{"question": inline(" ".join(_text(q, "question", where, problems).split())),
                               "answer": blocks(q.get("answer", ""))} for q in interview],
            }
        except ValueError as exc:
            problems.add(where, str(exc))
            continue
        concepts_out[cid] = {
            "id": cid, "title": data["title"], "path": data["path"], "order": data["order"],
            "implemented": data["implemented"], "icon": data["icon"], "hook": " ".join(str(data["hook"]).split()),
            "summary": {"beginner": blocks(summary.get("beginner", "")), "technical": blocks(summary.get("technical", ""))},
            "understand": understand, "visualise": visuals, "code": code_ids, "decisions": decisions,
            "components": data["components"], "related": data["related"], "deep": deep_out,
            "aliases": sorted(set(aliases)), "buildsOn": builds_on,
        }

    for k, c in concepts_out.items():
        for r in c["related"]:
            if r not in concepts_out:
                problems.add(f"learning/concepts/{k}.toml", f"related concept '{r}' has no manifest")

    for k, c in concepts_out.items():
        for b in c["buildsOn"]:
            if b not in concepts_out:
                problems.add(f"learning/concepts/{k}.toml", f"builds_on concept '{b}' has no manifest")
            elif (concepts_out[b]["path"], concepts_out[b]["order"]) >= (c["path"], c["order"]):
                problems.add(f"learning/concepts/{k}.toml",
                             f"builds_on concept '{b}' must come before it in the reading order (path, then order)")

    # Learning paths.
    paths_out = []
    for p in system.get("path", []):
        where = f"learning/system-map.toml · path {p.get('number', '?')}"
        if not _keys(p, where, {"number", "title"}, {"concepts", "planned", "teaches"}, problems):
            continue
        listed = p.get("concepts", [])
        for k in listed:
            if k not in concepts_out:
                problems.add(where, f"concept '{k}' has no manifest")
            elif concepts_out[k]["path"] != p["number"]:
                problems.add(where, f"concept '{k}' says it is in path {concepts_out[k]['path']}")
        orders = [concepts_out[k]["order"] for k in listed if k in concepts_out]
        if orders != sorted(orders) or len(set(orders)) != len(orders):
            problems.add(where, "concepts must be listed in their 'order'")
        paths_out.append({"number": p["number"], "title": p["title"], "concepts": listed,
                          "teaches": inline(" ".join(str(p.get("teaches", "")).split())),
                          "planned": p.get("planned", [])})
    in_paths = {k for p in paths_out for k in p["concepts"]}
    for k in concepts_out:
        if k not in in_paths:
            problems.add(f"learning/concepts/{k}.toml", "the concept isn't listed in any learning path")

    if problems.errors:
        raise CatalogueErrors(problems.errors)

    # --- Output -----------------------------------------------------------------------------------
    used_by: dict[str, dict[str, list[str]]] = {e: {"components": [], "concepts": []} for e in entries}
    for c in comp_out:
        for eid in c["code"]:
            used_by[eid]["components"].append(c["id"])
    for k, c in concepts_out.items():
        for eid in c["code"]:
            used_by[eid]["concepts"].append(k)
    refs_of: dict[str, list[str]] = {}
    for ref, eid in sorted(explained.items()):
        refs_of.setdefault(eid, []).append(ref)

    def summary_of(e: Entry) -> dict:
        return {"id": e.id, "title": e.spec.get("title") or e.symbol, "language": e.language, "file": e.file,
                "symbol": e.symbol, "startLine": e.start, "endLine": e.end}

    files: dict[str, bytes] = {}
    for e in sorted(entries.values(), key=lambda x: x.id):
        files[f"code/{e.id}.json"] = _json({
            **summary_of(e), "commit": e.commit, "blobSha": e.blob, "lines": e.lines, "notes": e.notes,
            "inputs": blocks(e.spec.get("inputs", "")), "outputs": blocks(e.spec.get("outputs", "")),
            "calledBy": called_by.get(e.id, []), "calls": calls.get(e.id, []),
            "codeRefs": refs_of.get(e.id, []), "usedBy": used_by[e.id],
        })
    for k, c in sorted(concepts_out.items()):
        files[f"concepts/{k}.json"] = _json({**{x: v for x, v in c.items() if x not in ("aliases", "buildsOn")}, "codeEntries": [summary_of(entries[eid]) for eid in c["code"]]})
    files["system-map.json"] = _json({
        "layers": list(LAYERS),
        "components": [{
            "id": c["id"], "layer": c["layer"], "name": c["name"], "inProduction": c["in_production"],
            "summary": {"beginner": blocks(c["beginner"]), "technical": blocks(c["technical"])},
            "spanNames": c["span_names"], "codeEntries": [summary_of(entries[e]) for e in c["code"]],
            "concepts": c.get("concepts", []), "dependsOn": edges_out[c["id"]],
            "learn": {"friendly": c["friendly"], "icon": c["icon"],
                      **{k: inline(" ".join(c[k].split())) for k in LEARN_KEYS if k != "friendly"}},
        } for c in comp_out],
        "tours": tours_out,
        "spanIndex": {s: span_owner[s] for s in sorted(span_owner)},
        "codeRefIndex": dict(sorted(ref_index.items())),
        "coverage": {"codeRefs": len(refs), "explained": len(explained), "notYetExplained": sorted(not_yet),
                     "external": sorted(external), "dynamic": dynamic_refs},
        "paths": sorted(paths_out, key=lambda p: p["number"]),
        "concepts": [{"id": k, "title": c["title"], "path": c["path"], "order": c["order"], "icon": c["icon"],
                      "hook": c["hook"], "implemented": c["implemented"], "aliases": c["aliases"],
                      "buildsOn": c["buildsOn"]}
                     for k, c in sorted(concepts_out.items(), key=lambda kv: (kv[1]["path"], kv[1]["order"]))],
    })
    files["index.ts"] = _index_ts(sorted(entries), sorted(concepts_out)).encode()
    return files


def _json(obj: object) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=1) + "\n").encode("utf-8")


def _index_ts(entry_ids: list[str], concept_ids: list[str]) -> str:
    code = "\n".join(f"  '{e}': () => import('./code/{e}.json').then((m) => m.default as unknown as CodeEntry),"
                     for e in entry_ids)
    concepts = "\n".join(
        f"  '{k}': () => import('./concepts/{k}.json').then((m) => m.default as unknown as ConceptContent),"
        for k in concept_ids)
    return (
        "// Generated by backend/learning_tools/build_catalogue.py from learning/. Do not edit by hand:\n"
        "// change the manifests (or the code), then run `python -m learning_tools.build_catalogue`.\n"
        "import type { CodeEntry, ConceptContent, SystemMap } from '../catalogue.model';\n\n"
        "export const CODE_ENTRIES: Record<string, () => Promise<CodeEntry>> = {\n" + code + "\n};\n\n"
        "export const CONCEPTS: Record<string, () => Promise<ConceptContent>> = {\n" + concepts + "\n};\n\n"
        "export const loadSystemMap = (): Promise<SystemMap> =>\n"
        "  import('./system-map.json').then((m) => m.default as unknown as SystemMap);\n"
    )


# --- Writing and checking --------------------------------------------------------------------------

def _existing(out: Path) -> dict[str, bytes]:
    if not out.is_dir():
        return {}
    return {p.relative_to(out).as_posix(): p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()}


def diff(files: dict[str, bytes], out: Path) -> list[str]:
    have = _existing(out)
    changes = [f"missing from the committed catalogue: {k}" for k in sorted(files.keys() - have.keys())]
    changes += [f"no longer generated: {k}" for k in sorted(have.keys() - files.keys())]
    changes += [f"out of date: {k}" for k in sorted(files.keys() & have.keys()) if files[k] != have[k]]
    return changes


def write(files: dict[str, bytes], out: Path) -> None:
    """Replace `out` with exactly `files`, atomically: a failure leaves the old catalogue in place."""
    out = Path(out)
    tmp = out.with_name(out.name + f".tmp-{os.getpid()}")
    old = out.with_name(out.name + f".old-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        for rel, data in files.items():
            target = tmp / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        if out.exists():
            out.rename(old)
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        if old.exists() and not out.exists():
            old.rename(out)
        raise
    shutil.rmtree(old, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="compare with the committed output; write nothing")
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[2]), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    root = Path(args.root)
    out = root / OUTPUT_DIR
    try:
        files = build(root)
    except CatalogueErrors as exc:
        print(f"Catalogue NOT written: {len(exc.errors)} problem(s).", file=sys.stderr)
        for e in exc.errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    if args.check:
        changes = diff(files, out)
        if changes:
            print("The committed catalogue is out of date. Run: python -m learning_tools.build_catalogue",
                  file=sys.stderr)
            for c in changes:
                print(f"  - {c}", file=sys.stderr)
            return 1
        print(f"Catalogue up to date ({len(files)} files).")
        return 0
    write(files, out)
    print(f"Catalogue written: {len(files)} files in {OUTPUT_DIR}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
