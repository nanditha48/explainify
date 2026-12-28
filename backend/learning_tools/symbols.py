"""
Locating a named symbol in source text: exact first and last line (1-based, inclusive).

Nothing is guessed. A symbol that can't be found, or is found more than once, is an error, and so is
an extent that can't be determined with certainty (e.g. unbalanced brackets in TypeScript).

* Python: `ast`. `name`, `Class.method`, `Class.attribute` (an annotated or plain assignment in
  the class body). Decorators are included. The extracted lines must parse again on their own.
* TypeScript: a small lexer (comments, strings, template literals, regex literals) plus bracket
  matching. Top-level declarations (`function`, `class`, `interface`, `type`, `enum`, `const`,
  `let`; exported or not) and `Class.member`. A JSDoc block directly above is included.
* SQL: one `CREATE TABLE|INDEX|EXTENSION ... name ... ;` statement.
"""

import ast
import re
import textwrap
from dataclasses import dataclass


class SymbolError(ValueError):
    pass


@dataclass(frozen=True)
class Extent:
    start: int  # 1-based, inclusive
    end: int    # 1-based, inclusive


# --- Python ----------------------------------------------------------------------------------------

_PY_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _py_named(body: list[ast.stmt], name: str) -> list[ast.stmt]:
    found = []
    for node in body:
        if isinstance(node, _PY_DEFS) and node.name == name:
            found.append(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            found.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            found.append(node)
    return found


def python_extent(source: str, symbol: str) -> Extent:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise SymbolError(f"the file doesn't parse as Python: {exc}") from exc
    body: list[ast.stmt] = tree.body
    node: ast.stmt | None = None
    parts = symbol.split(".")
    for i, part in enumerate(parts):
        found = _py_named(body, part)
        where = ".".join(parts[:i]) or "module level"
        if not found:
            raise SymbolError(f"symbol '{symbol}' not found ('{part}' is not defined at {where})")
        if len(found) > 1:
            lines = ", ".join(str(n.lineno) for n in found)
            raise SymbolError(f"symbol '{symbol}' is ambiguous: '{part}' is defined {len(found)} times "
                              f"at {where} (lines {lines})")
        node = found[0]
        if i < len(parts) - 1:
            if not isinstance(node, ast.ClassDef):
                raise SymbolError(f"symbol '{symbol}': '{part}' is not a class")
            body = node.body
    assert node is not None
    start = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
    end = node.end_lineno or node.lineno
    snippet = "\n".join(source.splitlines()[start - 1:end])
    try:
        ast.parse(textwrap.dedent(snippet))
    except SyntaxError as exc:
        raise SymbolError(f"the extracted lines {start}-{end} of '{symbol}' don't parse on their own: {exc}") from exc
    return Extent(start, end)


# --- TypeScript ------------------------------------------------------------------------------------

_OPEN = {"(": ")", "[": "]", "{": "}"}
_CLOSE = {")", "]", "}"}
# After these characters (or at the start), a "/" starts a regex literal rather than a division.
_REGEX_AFTER = set("(,=:[!&|?{};+-*%<>~^") | {""}
_REGEX_KEYWORDS = ("return", "typeof", "case", "do", "else", "in", "of", "void", "yield", "await")


class _Scan:
    """Walks TypeScript source once, yielding code characters with their bracket depth.

    `code[i]` is True for characters that are code (not inside a comment, string or regex), so
    searches can ignore text in comments and strings."""

    def __init__(self, src: str):
        self.src = src
        n = len(src)
        self.code = [False] * n
        self.depth = [0] * n  # bracket depth BEFORE the character
        stack: list[str] = []
        i = 0
        last = ""  # last significant code character
        last_word = ""
        while i < n:
            c = src[i]
            nxt = src[i + 1] if i + 1 < n else ""
            if c == "/" and nxt == "/":
                j = src.find("\n", i)
                i = n if j == -1 else j
                continue
            if c == "/" and nxt == "*":
                j = src.find("*/", i + 2)
                if j == -1:
                    raise SymbolError("unterminated block comment")
                i = j + 2
                continue
            if c in "'\"":
                i = self._string(i, c)
                last = c
                continue
            if c == "`":
                i = self._template(i)
                last = "`"
                continue
            if c == "/" and (last in _REGEX_AFTER or last_word in _REGEX_KEYWORDS):
                i = self._regex(i)
                last = "/"
                continue
            self.code[i] = True
            self.depth[i] = len(stack)
            if c in _OPEN:
                stack.append(_OPEN[c])
            elif c in _CLOSE:
                if not stack or stack.pop() != c:
                    raise SymbolError(f"unbalanced '{c}' at line {src.count(chr(10), 0, i) + 1}")
            if not c.isspace():
                if c.isalnum() or c in "_$":
                    j = i
                    while j < n and (src[j].isalnum() or src[j] in "_$"):
                        self.code[j] = True
                        self.depth[j] = len(stack)
                        j += 1
                    last_word = src[i:j]
                    last = src[j - 1]
                    i = j
                    continue
                last, last_word = c, ""
            i += 1
        self.balanced = not stack

    def _string(self, i: int, quote: str) -> int:
        j = i + 1
        while j < len(self.src):
            if self.src[j] == "\\":
                j += 2
                continue
            if self.src[j] == quote:
                return j + 1
            if self.src[j] == "\n":
                break
            j += 1
        raise SymbolError(f"unterminated string at line {self.src.count(chr(10), 0, i) + 1}")

    def _template(self, i: int) -> int:
        j = i + 1
        while j < len(self.src):
            c = self.src[j]
            if c == "\\":
                j += 2
                continue
            if c == "`":
                return j + 1
            if c == "$" and self.src[j + 1:j + 2] == "{":
                # A nested expression: scan it as code until its closing brace.
                depth, j = 1, j + 2
                while j < len(self.src) and depth:
                    if self.src[j] in "'\"":
                        j = self._string(j, self.src[j])
                        continue
                    if self.src[j] == "`":
                        j = self._template(j)
                        continue
                    depth += {"{": 1, "}": -1}.get(self.src[j], 0)
                    j += 1
                continue
            j += 1
        raise SymbolError(f"unterminated template literal at line {self.src.count(chr(10), 0, i) + 1}")

    def _regex(self, i: int) -> int:
        j, in_class = i + 1, False
        while j < len(self.src):
            c = self.src[j]
            if c == "\\":
                j += 2
                continue
            if c == "\n":
                break
            if c == "[":
                in_class = True
            elif c == "]":
                in_class = False
            elif c == "/" and not in_class:
                j += 1
                while j < len(self.src) and self.src[j].isalpha():
                    j += 1
                return j
            j += 1
        raise SymbolError(f"unterminated regex literal at line {self.src.count(chr(10), 0, i) + 1}")

    def line_of(self, i: int) -> int:
        return self.src.count("\n", 0, i) + 1

    def code_text(self) -> str:
        """The source with comments, strings and regexes blanked (newlines kept)."""
        return "".join(c if (self.code[i] or c == "\n") else " " for i, c in enumerate(self.src))


_TS_DECL = r"(?:export\s+(?:default\s+)?)?(?:declare\s+)?(?:abstract\s+)?(?:async\s+)?" \
           r"(?P<kind>function\*?|class|interface|type|enum|const|let)\s+{name}\b"
_TS_MEMBER = r"(?:(?:public|private|protected|readonly|static|async|override|get|set|declare)\s+)*" \
             r"{name}\s*(?:<[^>\n]*>\s*)?(?:\(|[?!]?\s*[:=])"
_BLOCK_KINDS = {"function", "function*", "class", "interface", "enum"}


def _ts_find(scan: _Scan, pattern: str, depth: int, lo: int, hi: int) -> list[tuple[int, re.Match]]:
    """Matches of `pattern` that start at a code position of bracket depth `depth`, at the start of
    a line (after indentation), within [lo, hi)."""
    hits = []
    code = scan.code_text()
    for m in re.finditer(r"(?m)^[ \t]*(" + pattern + ")", code[lo:hi]):
        pos = lo + m.start(1)
        if scan.code[pos] and scan.depth[pos] == depth:
            hits.append((pos, m))
    return hits


def _ts_end(scan: _Scan, start: int, block: bool) -> int:
    """Index of the character that ends the declaration starting at `start`."""
    src, base = scan.src, scan.depth[start]
    opened = False
    for i in range(start, len(src)):
        if not scan.code[i]:
            continue
        c, d = src[i], scan.depth[i]
        if block:
            if c == "{" and d == base and not opened:
                opened = True
            elif c == "}" and d == base + 1 and opened:
                return i
        else:
            if c == ";" and d == base:
                return i
        if d < base:
            break
    raise SymbolError("couldn't find where the declaration ends")


def _jsdoc_start(lines: list[str], first: int) -> int:
    """1-based line where a JSDoc block that ends right above line `first` starts (else `first`)."""
    i = first - 2
    if i >= 0 and lines[i].strip().endswith("*/"):
        j = i
        while j >= 0 and not lines[j].strip().startswith("/**"):
            if lines[j].strip().startswith("/*") and not lines[j].strip().startswith("/**"):
                return first
            j -= 1
        if j >= 0:
            return j + 1
    return first


def typescript_extent(source: str, symbol: str) -> Extent:
    scan = _Scan(source)
    if not scan.balanced:
        raise SymbolError("the file's brackets don't balance")
    lines = source.splitlines()
    parts = symbol.split(".")
    if len(parts) > 2:
        raise SymbolError(f"symbol '{symbol}': only 'name' or 'Class.member' are supported in TypeScript")
    name = re.escape(parts[0])
    hits = _ts_find(scan, _TS_DECL.format(name=name), 0, 0, len(source))
    if not hits:
        raise SymbolError(f"symbol '{parts[0]}' not found as a top-level declaration")
    if len(hits) > 1:
        raise SymbolError(f"symbol '{parts[0]}' is ambiguous: declared {len(hits)} times "
                          f"(lines {', '.join(str(scan.line_of(p)) for p, _ in hits)})")
    pos, m = hits[0]
    kind = m.group("kind")
    end = _ts_end(scan, pos, kind in _BLOCK_KINDS)
    if len(parts) == 2:
        if kind not in ("class", "interface"):
            raise SymbolError(f"symbol '{symbol}': '{parts[0]}' is a {kind}, not a class")
        body_start = source.index("{", pos)
        while not scan.code[body_start]:
            body_start = source.index("{", body_start + 1)
        members = _ts_find(scan, _TS_MEMBER.format(name=re.escape(parts[1])), 1, body_start + 1, end)
        if not members:
            raise SymbolError(f"symbol '{symbol}': member '{parts[1]}' not found in {parts[0]}")
        if len(members) > 1:
            raise SymbolError(f"symbol '{symbol}' is ambiguous: '{parts[1]}' is declared {len(members)} times "
                              f"(lines {', '.join(str(scan.line_of(p)) for p, _ in members)})")
        pos, m = members[0]
        is_method = m.group(1).rstrip().endswith("(")
        end = _ts_end(scan, pos, block=False) if not is_method else _ts_member_method_end(scan, pos)
    first = scan.line_of(pos)
    return Extent(_jsdoc_start(lines, first), scan.line_of(end))


def _ts_member_method_end(scan: _Scan, start: int) -> int:
    """A method: its body is the first `{` at member depth after the parameter list closes."""
    src, base = scan.src, scan.depth[start]
    seen_params = False
    for i in range(start, len(src)):
        if not scan.code[i]:
            continue
        c, d = src[i], scan.depth[i]
        if c == "(" and d == base:
            seen_params = True
        elif c == "{" and d == base and seen_params:
            for j in range(i + 1, len(src)):
                if scan.code[j] and src[j] == "}" and scan.depth[j] == base + 1:
                    return j
            break
        elif c == ";" and d == base and seen_params:
            return i  # an overload signature or abstract method
    raise SymbolError("couldn't find where the method ends")


# --- SQL -------------------------------------------------------------------------------------------

def sql_extent(source: str, symbol: str) -> Extent:
    pattern = re.compile(
        r"(?im)^\s*CREATE\s+(?:UNIQUE\s+)?(?:TABLE|INDEX|EXTENSION)\s+(?:IF\s+NOT\s+EXISTS\s+)?"
        + re.escape(symbol) + r"\b"
    )
    hits = list(pattern.finditer(source))
    if not hits:
        raise SymbolError(f"no CREATE statement for '{symbol}'")
    if len(hits) > 1:
        raise SymbolError(f"'{symbol}' is created {len(hits)} times")
    i = hits[0].start() + (len(hits[0].group(0)) - len(hits[0].group(0).lstrip()))
    depth, j = 0, i
    while j < len(source):
        c = source[j]
        if source.startswith("--", j):
            j = source.find("\n", j)
            if j == -1:
                break
            continue
        if c == "'":
            k = source.find("'", j + 1)
            if k == -1:
                raise SymbolError("unterminated SQL string")
            j = k + 1
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif c == ";" and depth == 0:
            return Extent(source.count("\n", 0, i) + 1, source.count("\n", 0, j) + 1)
        j += 1
    raise SymbolError(f"the statement for '{symbol}' has no terminating ';'")


def extent(language: str, source: str, symbol: str) -> Extent:
    if language == "python":
        return python_extent(source, symbol)
    if language == "typescript":
        return typescript_extent(source, symbol)
    if language == "sql":
        return sql_extent(source, symbol)
    raise SymbolError(f"unsupported language '{language}'")


def ts_code_only(source: str) -> str:
    """TypeScript with comments, strings and regex literals blanked: for identifier searches."""
    return _Scan(source).code_text()
