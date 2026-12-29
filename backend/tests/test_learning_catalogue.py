"""
The code catalogue generator (learning_tools/build_catalogue.py).

Most tests build a small throwaway git repository with the same layout as Explainify (backend/app,
frontend/src/app, learning/, docs/), commit it, and run the generator on it: every way a manifest
or the code can be wrong must be reported, and then nothing is written. The last tests run the
generator on this repository itself: the committed catalogue must be exactly what the committed
code and manifests produce (the drift test), and each snippet must be the committed source.
"""

import json
import subprocess
import textwrap
from pathlib import Path

import pytest

from learning_tools import build_catalogue as bc
from learning_tools.callers import CallGraph
from learning_tools.git_repo import GitRepo
from learning_tools.symbols import SymbolError, extent

REPO = Path(__file__).resolve().parents[2]

# --- A small repository ----------------------------------------------------------------------------

TRACING = """\
def span(name, **kw):
    ...
"""

SEARCH = '''\
from app.core import tracing


class Index:
    """A tiny index."""

    def lookup(self, term: str) -> list[int]:
        with tracing.span("search.lookup", code_ref=f"{__name__}:Index.lookup"):
            return [len(term)]


def search(index: Index, term: str) -> list[int]:
    with tracing.span("search.run", code_ref=f"{__name__}:search"):
        hits = index.lookup(term)
        return sorted(hits)


def unrelated(thing) -> int:
    return thing.lookup("x")  # an untyped receiver: not a caller of Index.lookup


@staticmethod
def decorated() -> int:
    return 1
'''

API = '''\
from app.core import tracing
from app.services.search import Index, search as run_search


def handle(term: str) -> list[int]:
    """GET /search."""
    with tracing.span("request.handle", code_ref="app.api:handle"):
        return run_search(Index(), term)
'''

TS = """\
/** Calls the backend. */
export class Api {
  private readonly base = '/api';

  /** Search for a term. */
  search(term: string): Promise<number[]> {
    const close = '}';
    const url = `${this.base}/search?q=${term}&c=${close}`;
    return fetch(url).then((r) => r.json());
  }
}

export const LIMIT = 10;
"""

SQL = """\
-- The items table.
CREATE TABLE IF NOT EXISTS items (
    id bigint PRIMARY KEY,
    name text NOT NULL -- a comment; with a semicolon
);

CREATE INDEX IF NOT EXISTS items_name ON items (name);
"""

DOC = """\
# Design

## Why search

Because.
"""

SYSTEM_MAP = """\
[[path]]
number = 1
title = "Searching"
teaches = "How to find **things**."
concepts = ["searching"]

[[path]]
number = 2
title = "Later"
planned = ["Something later"]

[[component]]
id = "web"
layer = "interface"
name = "Web app"
friendly = "The Web Page"
icon = "screen"
what = "What it is."
why = "Why it exists."
takes = "Input."
gives = "Output."
in_production = true
span_names = []
code = ["fe.search"]
beginner = "The page."
technical = "Angular."

[[component]]
id = "api"
layer = "api"
name = "API"
friendly = "The Front Door"
icon = "door"
what = "What it is."
why = "Why it exists."
takes = "Input."
gives = "Output."
in_production = true
span_names = ["request.handle"]
code = ["api.handle"]
beginner = "Receives requests."
technical = "FastAPI."

[[component]]
id = "search"
layer = "retrieval"
name = "Search"
friendly = "The Researcher"
icon = "magnifier"
what = "What it is."
why = "Why it exists."
takes = "Input."
gives = "Output."
in_production = true
span_names = ["search.run", "search.lookup"]
code = ["search.search", "search.lookup"]
concepts = ["searching"]
beginner = "Finds things."
technical = "An index."

[[edge]]
from = "api"
to = "search"
identifier = "Index"

[[edge]]
from = "web"
to = "api"
text = "/search"

[[code]]
id = "api.handle"
source = "backend/app/api.py::handle"

[[code]]
id = "fe.search"
source = "frontend/src/app/api.ts::Api.search"

[[tour]]
id = "ask"
title = "A search"
question = "Find things"

[[tour.step]]
components = ["web"]
spans = []
say = "You ask."

[[tour.step]]
components = ["api", "search"]
spans = ["request.handle", "search.run"]
say = "It is handled and searched."
when = "always"
"""

COVERAGE = """\
not_yet_explained = []
external = []
"""

CONCEPT = '''\
id = "searching"
title = "Searching"
path = 1
order = 1
implemented = "yes"
components = ["search"]
icon = "🔎"
hook = "Find things."
related = []

[summary]
beginner = "Finding things."
technical = "An `Index`."

[understand]
why = "Because lists get long."
everyday = "- A phone book."
analogy = "A library card index."
beginner = """
A paragraph.

- one
- **two**
"""
technical = "Technical."
example = "An example."
limits = "- Limited."

[[understand.check]]
question = "One?"
answer = "Yes."

[[understand.check]]
question = "Two?"
answer = "Yes."

[[understand.check]]
question = "Three?"
answer = "Yes."

[[visualise]]
kind = "illustration"
title = "Steps"
caption = "How."
stages = [["Question"], ["Lookup", "Sort"]]

[[visualise]]
kind = "your-run"
title = "Your run"
caption = "Yours."
spans = ["search.run"]
view = "stations"

[[decision]]
text = "Search is simple."
source = "docs/design.md#why-search"

[deep]
terms = [["Index", "A lookup table."]]
math = "O(1) per lookup."
tradeoffs = "- Memory for speed."

[[deep.interview]]
question = "Why an index?"
answer = "Speed."

[[deep.interview]]
question = "What does it cost?"
answer = "Memory."

[[code]]
id = "search.search"
source = "backend/app/services/search.py::search"
inputs = "An index and a term."

[[code.note]]
anchor = "hits = index.lookup(term)"
beginner = "Look it up."
technical = "`Index.lookup`."

[[code]]
id = "search.lookup"
source = "backend/app/services/search.py::Index.lookup"

[[code]]
id = "db.items"
source = "backend/app/db/schema.sql::items"
'''

FILES = {
    "backend/app/__init__.py": "",
    "backend/app/core/__init__.py": "",
    "backend/app/core/tracing.py": TRACING,
    "backend/app/services/__init__.py": "",
    "backend/app/services/search.py": SEARCH,
    "backend/app/api.py": API,
    "backend/app/db/schema.sql": SQL,
    "frontend/src/app/api.ts": TS,
    "docs/design.md": DOC,
    "learning/system-map.toml": SYSTEM_MAP,
    "learning/coverage.toml": COVERAGE,
    "learning/concepts/searching.toml": CONCEPT,
}


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout


def commit(root: Path, message: str = "change") -> None:
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", message)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    for rel, text in FILES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    git(root.parent, "init", "-q", str(root))
    git(root, "config", "user.email", "test@example.invalid")
    git(root, "config", "user.name", "Test")
    git(root, "config", "commit.gpgsign", "false")
    commit(root, "initial")
    return root


def edit(root: Path, rel: str, old: str, new: str) -> None:
    path = root / rel
    text = path.read_text()
    assert old in text, f"{old!r} not in {rel}"
    path.write_text(text.replace(old, new, 1))


def append(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text((path.read_text() if path.exists() else "") + textwrap.dedent(text))


def errors(root: Path) -> list[str]:
    with pytest.raises(bc.CatalogueErrors) as exc:
        bc.build(root)
    return exc.value.errors


def one_error(root: Path, *fragments: str) -> str:
    errs = errors(root)
    hits = [e for e in errs if all(f in e for f in fragments)]
    assert hits, f"no error with {fragments} in {errs}"
    return hits[0]


def load(files: dict[str, bytes], rel: str) -> dict:
    return json.loads(files[rel])


def file_lines(root: Path, rel: str) -> list[str]:
    return (root / rel).read_text().split("\n")


def line_of(root: Path, rel: str, text: str) -> int:
    return next(i for i, line in enumerate(file_lines(root, rel), start=1) if text in line)


def snippet(entry: dict) -> str:
    return "\n".join("".join(t[1] for t in line) for line in entry["lines"])


# --- A good repository builds ----------------------------------------------------------------------

def test_builds_python_typescript_and_sql_entries_with_exact_lines(repo: Path):
    files = bc.build(repo)
    rel = "backend/app/services/search.py"
    s = load(files, "code/search.search.json")
    assert (s["startLine"], s["endLine"]) == (line_of(repo, rel, "def search("), line_of(repo, rel, "return sorted(hits)"))
    assert snippet(s) == "\n".join(file_lines(repo, rel)[s["startLine"] - 1:s["endLine"]])
    assert s["language"] == "python"

    m = load(files, "code/search.lookup.json")
    assert m["startLine"] == line_of(repo, rel, "def lookup(")
    assert snippet(m).splitlines()[-1].strip() == "return [len(term)]"

    ts = load(files, "code/fe.search.json")
    assert ts["language"] == "typescript"
    # A method starts at its JSDoc and ends at its own closing brace, despite '}' in a string.
    assert ts["startLine"] == line_of(repo, "frontend/src/app/api.ts", "/** Search for a term. */")
    assert ts["endLine"] == line_of(repo, "frontend/src/app/api.ts", "return fetch(url)") + 1
    assert snippet(ts).splitlines()[-1] == "  }"

    sql = load(files, "code/db.items.json")
    assert sql["language"] == "sql"
    assert snippet(sql).startswith("CREATE TABLE IF NOT EXISTS items (")
    assert snippet(sql).endswith(");")


def test_records_the_commit_and_blob_of_each_file(repo: Path):
    first = git(repo, "rev-parse", "HEAD").strip()
    append(repo, "backend/app/api.py", "\n\ndef other() -> int:\n    return 2\n")
    commit(repo, "touch api.py only")
    files = bc.build(repo)
    api = load(files, "code/api.handle.json")
    search = load(files, "code/search.search.json")
    # Each entry names the last commit that changed its own file.
    assert api["commit"] == git(repo, "rev-parse", "HEAD").strip()
    assert search["commit"] == first
    for e, rel in ((api, "backend/app/api.py"), (search, "backend/app/services/search.py")):
        assert e["blobSha"] == git(repo, "rev-parse", f"HEAD:{rel}").strip()
        assert e["blobSha"] == git(repo, "hash-object", rel).strip()
        committed = git(repo, "show", f"{e['commit']}:{rel}").split("\n")
        assert snippet(e) == "\n".join(committed[e["startLine"] - 1:e["endLine"]])


def test_notes_point_at_the_line_of_their_anchor(repo: Path):
    s = load(bc.build(repo), "code/search.search.json")
    assert [n["line"] for n in s["notes"]] == [line_of(repo, "backend/app/services/search.py", "hits = index.lookup")]
    assert s["notes"][0]["technical"] == [["c", "Index.lookup"], ["t", "."]]


def test_static_callers_follow_types_and_imports_and_skip_untyped_receivers(repo: Path):
    files = bc.build(repo)
    search = load(files, "code/search.search.json")
    lookup = load(files, "code/search.lookup.json")
    # `search` is imported under another name and still found.
    assert search["calledBy"] == [{"symbol": "handle", "file": "backend/app/api.py",
                                   "line": line_of(repo, "backend/app/api.py", "run_search(Index(), term)"),
                                   "how": "static", "entry": "api.handle"}]
    # `index: Index` is typed; `thing` in `unrelated` isn't, so that call is not claimed.
    assert [(c["symbol"], c["entry"]) for c in lookup["calledBy"]] == [("search", "search.search")]
    assert load(files, "code/api.handle.json")["calls"] == [{"entry": "search.search", "symbol": "search"}]


def test_system_map_maps_spans_edges_and_code_refs(repo: Path):
    m = load(bc.build(repo), "system-map.json")
    assert m["spanIndex"] == {"request.handle": "api", "search.lookup": "search", "search.run": "search"}
    deps = {c["id"]: c["dependsOn"] for c in m["components"]}
    assert deps["api"] == [{"to": "search", "evidence": {
        "kind": "identifier", "value": "Index", "entry": "api.handle", "file": "backend/app/api.py",
        "line": line_of(repo, "backend/app/api.py", "run_search(Index(), term)")}}]
    assert deps["web"][0]["evidence"]["kind"] == "text"
    assert deps["web"][0]["evidence"]["matchedIn"] == "api.handle"
    assert m["codeRefIndex"]["app.services.search:Index.lookup"] == "search.lookup"
    assert m["coverage"]["codeRefs"] == m["coverage"]["explained"] == 3
    assert m["paths"][0]["teaches"] == [["t", "How to find "], ["b", "things"], ["t", "."]]
    assert m["paths"][1] == {"number": 2, "title": "Later", "concepts": [], "teaches": [], "planned": ["Something later"]}


def test_concept_text_is_compiled_to_safe_blocks(repo: Path):
    c = load(bc.build(repo), "concepts/searching.json")
    assert c["understand"]["beginner"] == [
        {"type": "p", "parts": [["t", "A paragraph."]]},
        {"type": "ul", "items": [[["t", "one"]], [["b", "two"]]]},
    ]
    assert c["decisions"] == [{"text": [{"type": "p", "parts": [["t", "Search is simple."]]}],
                               "source": "docs/design.md#why-search", "heading": "Why search"}]
    assert [e["id"] for e in c["codeEntries"]] == ["search.search", "search.lookup", "db.items"]


def test_wrapped_bullet_lines_continue_their_item():
    from learning_tools.text import blocks
    assert blocks("- one\n  still one\n- two") == [
        {"type": "ul", "items": [[["t", "one still one"]], [["t", "two"]]]}]
    assert blocks("Not a list\n- dash") == [{"type": "p", "parts": [["t", "Not a list - dash"]]}]


def test_output_is_byte_for_byte_reproducible(repo: Path):
    assert bc.build(repo) == bc.build(repo)


# --- Symbols and anchors ---------------------------------------------------------------------------

def test_missing_symbol_is_reported(repo: Path):
    edit(repo, "learning/concepts/searching.toml", "search.py::search", "search.py::find")
    one_error(repo, "search.search", "symbol 'find' not found")


def test_ambiguous_symbol_is_reported(repo: Path):
    append(repo, "backend/app/services/search.py", "\n\ndef search(x):\n    return x\n")
    commit(repo)
    one_error(repo, "search.search", "ambiguous")


def test_symbol_extraction_rejects_bad_symbols():
    with pytest.raises(SymbolError):
        extent("typescript", TS, "Api.missing")
    with pytest.raises(SymbolError):
        extent("sql", SQL, "nothing")
    with pytest.raises(SymbolError):
        extent("typescript", TS, "a.b.c")
    lines = SEARCH.split("\n")
    deco = extent("python", SEARCH, "decorated")  # starts at its decorator
    assert lines[deco.start - 1] == "@staticmethod"
    assert lines[deco.end - 1] == "    return 1"
    limit = extent("typescript", TS, "LIMIT")
    assert TS.split("\n")[limit.start - 1] == "export const LIMIT = 10;" and limit.end == limit.start


@pytest.mark.parametrize("anchor, message", [
    ("no_such_code()", "isn't in the snippet"),
    ("index", "occurs"),
    ("hits = index\\nreturn", "one line"),
])
def test_bad_anchor_is_reported(repo: Path, anchor: str, message: str):
    edit(repo, "learning/concepts/searching.toml", 'anchor = "hits = index.lookup(term)"', f'anchor = "{anchor}"')
    one_error(repo, "search.search", "note 1", message)


def test_too_long_symbol_is_an_error_not_a_truncation(repo: Path):
    body = "".join(f"    x{i} = {i}\n" for i in range(bc.MAX_SNIPPET_LINES + 5))
    append(repo, "backend/app/services/search.py", f"\n\ndef huge() -> None:\n{body}")
    commit(repo)
    edit(repo, "learning/system-map.toml", 'source = "backend/app/api.py::handle"',
         'source = "backend/app/services/search.py::huge"')
    one_error(repo, "api.handle", "lines (limit")


# --- Which files may be catalogued -----------------------------------------------------------------

@pytest.mark.parametrize("source, message", [
    ("README.md::x", "outside the allowed directories"),
    ("backend/tests/test_x.py::x", "outside the allowed directories"),
    ("backend/app/.env::x", "hidden files"),
    ("/etc/passwd::x", "plain repo-relative path"),
    ("backend/app/../../etc/passwd::x", "plain repo-relative path"),
    ("backend/app/notes.txt::x", "unsupported file type"),
    ("frontend/src/app/features/learn/content/index.ts::CODE_ENTRIES", "can't catalogue itself"),
])
def test_files_outside_the_allowlist_are_refused(repo: Path, source: str, message: str):
    edit(repo, "learning/system-map.toml", 'source = "backend/app/api.py::handle"', f'source = "{source}"')
    one_error(repo, "api.handle", message)


def test_untracked_file_is_refused(repo: Path):
    append(repo, "backend/app/new.py", "def handle():\n    return 1\n")
    edit(repo, "learning/system-map.toml", "backend/app/api.py::handle", "backend/app/new.py::handle")
    one_error(repo, "api.handle", "doesn't exist in HEAD")


def test_ignored_file_is_refused_even_when_tracked(repo: Path):
    append(repo, "backend/app/local.py", "def handle():\n    return 1\n")
    commit(repo)
    append(repo, ".gitignore", "backend/app/local.py\n")
    commit(repo)
    edit(repo, "learning/system-map.toml", "backend/app/api.py::handle", "backend/app/local.py::handle")
    one_error(repo, "api.handle", "git-ignored")


def test_file_with_uncommitted_changes_is_refused(repo: Path):
    edit(repo, "backend/app/api.py", '"""GET /search."""', '"""GET /search (edited)."""')
    one_error(repo, "api.handle", "uncommitted changes")


def test_blob_mismatch_is_reported(repo: Path, monkeypatch: pytest.MonkeyPatch):
    real = GitRepo.hash_object
    monkeypatch.setattr(GitRepo, "hash_object",
                        lambda self, path: "0" * 40 if path == "backend/app/api.py" else real(self, path))
    one_error(repo, "api.handle", "blob hash mismatch")


# --- Secrets ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("line", [
    'api_key = "abcd1234efgh"',
    'url = "postgresql://user:hunter22@db.example/prod"',
    'token = "sk-abcdefghijklmnopqrstuvwxyz123456"',
])
def test_secret_scan_refuses_snippets_that_look_like_secrets(repo: Path, line: str):
    edit(repo, "backend/app/api.py", '    """GET /search."""\n', f'    """GET /search."""\n    {line}\n')
    commit(repo)
    one_error(repo, "api.handle", "secret scan")


def test_secret_scan_allows_only_the_local_development_database_default(repo: Path):
    config = textwrap.dedent('''\
        class Settings:
            database_url: str = "postgresql://explainify:explainify@localhost:5433/explainify"
            other_url: str = "postgresql://explainify:explainify@localhost:5433/explainify"
        ''')
    append(repo, "backend/app/core/config.py", config)
    commit(repo)
    append(repo, "learning/system-map.toml", textwrap.dedent('''
        [[code]]
        id = "config.database-url"
        source = "backend/app/core/config.py::Settings.database_url"

        [[code]]
        id = "config.other-url"
        source = "backend/app/core/config.py::Settings.other_url"
        '''))
    errs = errors(repo)
    assert not [e for e in errs if "config.database-url" in e]
    assert [e for e in errs if "config.other-url" in e and "secret scan" in e]


def test_components_carry_their_beginner_identity_and_tours_are_emitted(repo: Path):
    m = load(bc.build(repo), "system-map.json")
    web = next(c for c in m["components"] if c["id"] == "web")
    assert web["learn"] == {"friendly": "The Web Page", "icon": "screen", "what": [["t", "What it is."]],
                            "why": [["t", "Why it exists."]], "takes": [["t", "Input."]], "gives": [["t", "Output."]]}
    assert m["tours"] == [{"id": "ask", "title": "A search", "question": "Find things", "steps": [
        {"components": ["web"], "spans": [], "say": [["t", "You ask."]], "when": None},
        {"components": ["api", "search"], "spans": ["request.handle", "search.run"],
         "say": [["t", "It is handled and searched."]], "when": [["t", "always"]]}]}]


def test_beginner_identity_is_required_and_icons_are_checked(repo: Path):
    edit(repo, "learning/system-map.toml", 'icon = "screen"', 'icon = "unicorn"')
    edit(repo, "learning/system-map.toml", 'friendly = "The Front Door"\n', "")
    one_error(repo, "component 'web'", "icon must be one of")
    one_error(repo, "component 'api'", "missing 'friendly'")


def test_a_tour_step_must_use_real_components_and_their_own_spans(repo: Path):
    edit(repo, "learning/system-map.toml", 'spans = ["request.handle", "search.run"]',
         'spans = ["request.handle", "search.teleport"]')
    one_error(repo, "tour ask · step 2", "span 'search.teleport' isn't emitted")
    edit(repo, "learning/system-map.toml", 'spans = ["request.handle", "search.teleport"]', 'spans = ["search.run"]')
    edit(repo, "learning/system-map.toml", 'components = ["api", "search"]', 'components = ["api"]')
    one_error(repo, "tour ask · step 2", "span 'search.run' belongs to 'search', which isn't in this step")
    edit(repo, "learning/system-map.toml", 'components = ["web"]', 'components = ["web", "ghost"]')
    one_error(repo, "tour ask · step 1", "component 'ghost' doesn't exist")


def test_a_tour_component_must_be_connected_to_the_rest_of_the_tour(repo: Path):
    edit(repo, "learning/system-map.toml", '[[edge]]\nfrom = "web"\nto = "api"\ntext = "/search"\n', "")
    one_error(repo, "tour ask · step 1", "component 'web' has no edge to any other component of this tour")


def test_a_second_edge_between_the_same_components_is_reported(repo: Path):
    append(repo, "learning/system-map.toml", '\n[[edge]]\nfrom = "api"\nto = "search"\nidentifier = "search"\n')
    one_error(repo, "edge 3", "a second edge between the same two components")


# --- Spans, edges, coverage ------------------------------------------------------------------------

def test_a_span_no_component_maps_is_reported(repo: Path):
    edit(repo, "learning/system-map.toml", 'span_names = ["search.run", "search.lookup"]', 'span_names = ["search.run"]')
    one_error(repo, "span 'search.lookup'", "isn't mapped to any component")


def test_an_invented_span_is_reported(repo: Path):
    edit(repo, "learning/system-map.toml", 'span_names = ["search.run", "search.lookup"]',
         'span_names = ["search.run", "search.lookup", "search.teleport"]')
    one_error(repo, "component 'search'", "span 'search.teleport' isn't emitted")


def test_a_span_mapped_to_two_components_is_reported(repo: Path):
    edit(repo, "learning/system-map.toml", 'span_names = ["request.handle"]', 'span_names = ["request.handle", "search.run"]')
    one_error(repo, "span 'search.run' is already mapped")


def test_an_invented_span_in_a_your_run_visual_is_reported(repo: Path):
    edit(repo, "learning/concepts/searching.toml", 'spans = ["search.run"]', 'spans = ["search.magic"]')
    one_error(repo, "visualise 2", "span 'search.magic' isn't emitted")


def test_an_edge_the_code_doesnt_show_is_reported(repo: Path):
    edit(repo, "learning/system-map.toml", 'identifier = "Index"', 'identifier = "lookup"')
    one_error(repo, "edge 1", "no code entry of 'api' refers to 'lookup'")
    edit(repo, "learning/system-map.toml", 'identifier = "lookup"', 'identifier = "Teleporter"')
    one_error(repo, "edge 1", "isn't a symbol of any code entry of 'search'")
    edit(repo, "learning/system-map.toml", 'text = "/search"', 'text = "/teleport"')
    one_error(repo, "edge 2", "must appear in a code entry of both components")


def test_undeclared_dynamic_span_and_code_ref_are_reported(repo: Path):
    append(repo, "backend/app/services/dyn.py", textwrap.dedent('''\
        from app.core import tracing

        NAMES = {"a": 1, "b": 2}


        def run(name, fn):
            with tracing.span(f"dyn.{name}", code_ref=f"{fn.__module__}:{fn.__qualname__}"):
                return fn()
        '''))
    commit(repo)
    one_error(repo, "dyn.py", "span name f'dyn.{name}'", "isn't declared as a dynamic span")
    one_error(repo, "dyn.py", "code_ref f'{fn.__module__}:{fn.__qualname__}'", "isn't declared as dynamic")
    append(repo, "learning/coverage.toml", textwrap.dedent('''
        [[dynamic_span]]
        file = "backend/app/services/dyn.py"
        prefix = "dyn."
        names_from = "NAMES"

        [[dynamic_code_ref]]
        file = "backend/app/services/dyn.py"
        expression = "f'{fn.__module__}:{fn.__qualname__}'"
        why = "Whatever function was passed in."
        '''))
    # Declared: the names are expanded from NAMES, and both new spans must now be mapped.
    one_error(repo, "span 'dyn.a'", "isn't mapped")
    one_error(repo, "span 'dyn.b'", "isn't mapped")
    assert not [e for e in errors(repo) if "isn't declared" in e]


def test_stale_dynamic_declarations_are_reported(repo: Path):
    append(repo, "learning/coverage.toml", textwrap.dedent('''
        [[dynamic_span]]
        file = "backend/app/services/gone.py"
        prefix = "gone."
        names_from = "NAMES"
        '''))
    one_error(repo, "declared dynamic span gone.", "isn't in the code")


def test_coverage_must_account_for_every_code_ref(repo: Path):
    append(repo, "backend/app/services/extra.py", textwrap.dedent('''\
        from app.core import tracing


        def extra():
            with tracing.span("search.run", code_ref="app.services.extra:extra"):
                return 1
        '''))
    commit(repo)
    one_error(repo, "code_ref 'app.services.extra:extra'", "isn't listed as not_yet_explained or external")
    edit(repo, "learning/coverage.toml", "not_yet_explained = []",
         'not_yet_explained = ["app.services.extra:extra", "app.api:handle", "app.nowhere:x"]')
    errs = errors(repo)
    assert not [e for e in errs if "app.services.extra:extra" in e]
    assert [e for e in errs if "'app.api:handle' is explained by entry 'api.handle'" in e]
    assert [e for e in errs if "'app.nowhere:x' isn't emitted" in e]


def test_external_refs_cannot_hide_explainify_code(repo: Path):
    edit(repo, "learning/coverage.toml", "external = []", 'external = ["app.api:handle"]')
    one_error(repo, "'app.api:handle' is Explainify's own code")


def test_a_missing_design_heading_is_reported(repo: Path):
    edit(repo, "learning/concepts/searching.toml", "#why-search", "#why-not")
    one_error(repo, "decision 1", "heading '#why-not' isn't in docs/design.md")


def test_manifest_shape_errors_are_reported(repo: Path):
    edit(repo, "learning/concepts/searching.toml", 'implemented = "yes"', 'implemented = "maybe"\nsurprise = 1')
    errs = errors(repo)
    assert [e for e in errs if "implemented must be" in e]
    assert [e for e in errs if "unknown key 'surprise'" in e]


def test_a_code_reference_must_be_defined_somewhere(repo: Path):
    append(repo, "learning/concepts/searching.toml", '\n[[code]]\nid = "search.nowhere"\n')
    commit(repo)
    one_error(repo, "searching", "no code entry 'search.nowhere' is defined in any manifest")


def test_deep_dive_and_related_are_validated(repo: Path):
    edit(repo, "learning/concepts/searching.toml", 'related = []', 'related = ["searching", "ghost"]')
    edit(repo, "learning/concepts/searching.toml", 'question = "What does it cost?"\nanswer = "Memory."', '')
    edit(repo, "learning/concepts/searching.toml", '[[deep.interview]]\n\n', '')
    errs = errors(repo)
    assert [e for e in errs if "related must list other concepts" in e]
    assert [e for e in errs if "at least 2 interview questions" in e]


def test_deep_dive_and_understand_extras_are_compiled(repo: Path):
    c = load(bc.build(repo), "concepts/searching.json")
    assert c["icon"] == "🔎" and c["hook"] == "Find things." and c["related"] == []
    assert c["understand"]["why"] == [{"type": "p", "parts": [["t", "Because lists get long."]]}]
    assert c["understand"]["everyday"] == [{"type": "ul", "items": [[["t", "A phone book."]]]}]
    assert c["deep"]["terms"] == [{"term": "Index", "meaning": [["t", "A lookup table."]]}]
    assert [q["question"] for q in c["deep"]["interview"]] == [[["t", "Why an index?"]], [["t", "What does it cost?"]]]


def test_aliases_are_optional_normalised_and_only_in_the_summary(repo: Path):
    out = bc.build(repo)
    assert load(out, "system-map.json")["concepts"][0]["aliases"] == []
    edit(repo, "learning/concepts/searching.toml", 'related = []', 'related = []\naliases = ["search engine", "index"]')
    out = bc.build(repo)
    assert load(out, "system-map.json")["concepts"][0]["aliases"] == ["index", "search engine"]
    assert "aliases" not in load(out, "concepts/searching.json")


def test_aliases_must_be_plain_lowercase_words(repo: Path):
    edit(repo, "learning/concepts/searching.toml", 'related = []', 'related = []\naliases = ["Re-ranking"]')
    assert [e for e in errors(repo) if "aliases must be lowercase words" in e]


def add_second_concept(repo: Path, builds_on: str = "[]") -> None:
    """A second concept, "finding", after "searching" in path 1 (it only references a code entry)."""
    text = CONCEPT[: CONCEPT.index("[[code]]")] + '[[code]]\nid = "search.search"\n'
    text = text.replace('id = "searching"', 'id = "finding"').replace("order = 1", "order = 2")
    text = text.replace("related = []", f"related = []\nbuilds_on = {builds_on}")
    (repo / "learning/concepts/finding.toml").write_text(text)
    edit(repo, "learning/system-map.toml", 'concepts = ["searching"]\n\n[[path]]', 'concepts = ["searching", "finding"]\n\n[[path]]')


def test_builds_on_is_optional_and_only_in_the_summary(repo: Path):
    add_second_concept(repo, '["searching"]')
    out = bc.build(repo)
    summaries = {c["id"]: c for c in load(out, "system-map.json")["concepts"]}
    assert summaries["searching"]["buildsOn"] == [] and summaries["finding"]["buildsOn"] == ["searching"]
    assert "buildsOn" not in load(out, "concepts/finding.json")


def test_builds_on_must_name_earlier_concepts_that_exist(repo: Path):
    add_second_concept(repo, '["ghost"]')
    one_error(repo, "finding", "builds_on concept 'ghost' has no manifest")
    edit(repo, "learning/concepts/finding.toml", 'builds_on = ["ghost"]', "builds_on = []")
    edit(repo, "learning/concepts/searching.toml", "related = []", 'related = []\nbuilds_on = ["finding"]')
    # "searching" comes first, so building on "finding" would contradict the reading order.
    one_error(repo, "searching", "builds_on concept 'finding' must come before it in the reading order")


def test_builds_on_may_not_repeat_or_name_itself(repo: Path):
    add_second_concept(repo, '["searching", "searching"]')
    one_error(repo, "finding", "builds_on must list other concepts, each once")
    edit(repo, "learning/concepts/finding.toml", 'builds_on = ["searching", "searching"]', 'builds_on = ["finding"]')
    one_error(repo, "finding", "builds_on must list other concepts, each once")


def test_a_concept_id_may_not_take_a_page_name(repo: Path):
    (repo / "learning/concepts/paths.toml").write_text(CONCEPT.replace('id = "searching"', 'id = "paths"'))
    one_error(repo, "paths.toml", "id 'paths' is the name of a page under /how-ai-works")


def test_every_problem_is_reported_at_once(repo: Path):
    edit(repo, "learning/concepts/searching.toml", "search.py::search", "search.py::find")
    edit(repo, "learning/concepts/searching.toml", "#why-search", "#why-not")
    edit(repo, "learning/system-map.toml", 'identifier = "Index"', 'identifier = "Teleporter"')
    assert len(errors(repo)) >= 3


# --- Writing and the drift check -------------------------------------------------------------------

def run_main(repo: Path, *args: str) -> int:
    return bc.main(["--root", str(repo), *args])


def test_check_detects_drift_after_the_code_changes(repo: Path, capsys: pytest.CaptureFixture):
    assert run_main(repo) == 0
    assert run_main(repo, "--check") == 0
    edit(repo, "backend/app/services/search.py", "class Index:", "# moved down a line\nclass Index:")
    commit(repo, "shift lines")
    assert run_main(repo, "--check") == 1
    assert "out of date: code/search.lookup.json" in capsys.readouterr().err
    assert run_main(repo) == 0
    assert run_main(repo, "--check") == 0


def test_check_detects_a_hand_edited_or_extra_file(repo: Path, capsys: pytest.CaptureFixture):
    assert run_main(repo) == 0
    out = repo / bc.OUTPUT_DIR
    (out / "code" / "api.handle.json").write_text("{}\n")
    (out / "code" / "invented.json").write_text("{}\n")
    assert run_main(repo, "--check") == 1
    err = capsys.readouterr().err
    assert "out of date: code/api.handle.json" in err
    assert "no longer generated: code/invented.json" in err


def test_nothing_is_written_when_there_is_a_problem(repo: Path, capsys: pytest.CaptureFixture):
    assert run_main(repo) == 0
    out = repo / bc.OUTPUT_DIR
    before = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    edit(repo, "learning/concepts/searching.toml", "search.py::search", "search.py::find")
    assert run_main(repo) == 1
    assert "Catalogue NOT written:" in capsys.readouterr().err
    after = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert after == before
    assert not [p for p in out.parent.iterdir() if ".tmp-" in p.name or ".old-" in p.name]


def test_a_failed_write_keeps_the_old_catalogue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    out = tmp_path / "content"
    bc.write({"a.json": b"old\n"}, out)
    real = Path.rename

    def fail_on_swap(self: Path, target):
        if self.name.startswith("content.tmp-"):
            raise OSError("disk full")
        return real(self, target)

    monkeypatch.setattr(Path, "rename", fail_on_swap)
    with pytest.raises(OSError):
        bc.write({"a.json": b"new\n"}, out)
    assert (out / "a.json").read_bytes() == b"old\n"


# --- This repository -------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def generated() -> dict[str, bytes]:
    return bc.build(REPO)


def test_committed_catalogue_matches_the_code_and_manifests(generated: dict[str, bytes]):
    """The drift test: regenerate after changing catalogued code or the manifests."""
    assert bc.diff(generated, REPO / bc.OUTPUT_DIR) == []


def test_every_snippet_is_the_committed_source(generated: dict[str, bytes]):
    repo = GitRepo(REPO)
    for rel in sorted(k for k in generated if k.startswith("code/")):
        e = json.loads(generated[rel])
        assert bc._allowed(e["file"]) is None
        assert e["blobSha"] == repo.blob(e["file"]), rel
        committed = repo.show(e["file"], e["commit"]).decode("utf-8").split("\n")
        assert snippet(e) == "\n".join(committed[e["startLine"] - 1:e["endLine"]]), rel


def test_every_backend_span_maps_to_exactly_one_component(generated: dict[str, bytes]):
    m = json.loads(generated["system-map.json"])
    sources = {p: GitRepo(REPO).show(p).decode() for p in GitRepo(REPO).ls_files("backend/app") if p.endswith(".py")}
    coverage = bc.tomllib.loads((REPO / "learning/coverage.toml").read_text())
    problems = bc.Problems()
    spans, _, _ = bc.inventory(sources, coverage, problems)
    assert problems.errors == []
    assert sorted(m["spanIndex"]) == sorted(spans)
    owners = [s for c in m["components"] for s in c["spanNames"]]
    assert sorted(owners) == sorted(spans)


def test_static_callers_of_real_code_are_type_resolved():
    sources = {p: GitRepo(REPO).show(p).decode() for p in GitRepo(REPO).ls_files("backend/app") if p.endswith(".py")}
    graph = CallGraph(sources)
    callers = {(c.file, c.caller) for c in graph.callers("backend/app/services/retrieval/reranker.py",
                                                         "CrossEncoderReranker.score")}
    assert callers == {("backend/app/services/retrieval/retrieval_service.py", "RetrievalService._rerank")}
    # DocumentsRepository.search is called by the dense retriever; BM25Index.search (same method
    # name, different class) must not be credited to it.
    repo_search = {c.caller for c in graph.callers("backend/app/db/documents_repo.py", "DocumentsRepository.search")}
    assert repo_search == {"DenseRetriever.retrieve"}
