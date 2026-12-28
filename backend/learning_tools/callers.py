"""
Static caller analysis for Python: "who calls this?", found with `ast` and declared types.

A call site is reported only when it can be tied to the symbol, never by name alone:

* a function `f` defined in module M: `f(...)` where `f` is M's own or imported from M, or
  `m.f(...)` where `m` is module M imported under that name;
* a method `C.m`: `x.m(...)` where `x`'s class is known to be C, from
    - `self.m(...)` / `cls.m(...)` inside C or a class directly derived from C,
    - a parameter annotated `C` (or `C | None`, `Optional[C]`),
    - a local assigned `C(...)`,
    - `self.a.m(...)` where `self.a` was assigned an annotated parameter or `C(...)` in the class,
      or is declared `a: C` in the class body,
  and C is defined in this module or imported from M.

A function handed to `asyncio.to_thread(f, ...)` counts as called. Everything else, such as calls
through dependency injection, attributes of objects whose type isn't declared, or re-exports, is
missed. The results are therefore labelled "found by static analysis" wherever they're shown: they
are real call sites, but not necessarily all of them.
"""

import ast
from dataclasses import dataclass


@dataclass(frozen=True)
class CallSite:
    file: str
    line: int
    caller: str  # qualified name of the enclosing function or method ('<module>' at top level)


def module_name(path: str) -> str:
    """backend/app/x/y.py → app.x.y (the module path the app itself uses)."""
    p = path[len("backend/"):] if path.startswith("backend/") else path
    p = p[:-3] if p.endswith(".py") else p
    parts = p.split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _annotation_names(node: ast.expr | None) -> set[str]:
    """Class names an annotation can mean: `C`, `C | None`, `Optional[C]`, `"C"`, `mod.C`."""
    if node is None:
        return set()
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            return _annotation_names(ast.parse(node.value, mode="eval").body)
        except SyntaxError:
            return set()
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.Attribute):
        return {node.attr}
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _annotation_names(node.left) | _annotation_names(node.right)
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "Optional":
        return _annotation_names(node.slice)
    return set()


def _constructed(node: ast.expr | None) -> set[str]:
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            return {node.func.id}
        if isinstance(node.func, ast.Attribute):
            return {node.func.attr}
    return set()


@dataclass(frozen=True)
class _Call:
    name: str
    line: int
    caller: str
    kind: str          # "plain" f(...), "self" self.m(...), "typed" x.m(...) with x's classes, "module" m.f(...)
    types: frozenset   # class names the receiver may be ("typed"), or the module alias ("module")


class _Index(ast.NodeVisitor):
    def __init__(self, module: str):
        self.module = module
        self.scope: list[str] = []
        self.class_stack: list[str] = []
        self.bases: dict[str, set[str]] = {}  # class → its direct base class names
        self.calls: list[_Call] = []
        self.from_imports: dict[str, tuple[str, str]] = {}  # local name → (module, name)
        self.module_imports: dict[str, str] = {}  # local name → module
        self.attr_types: dict[tuple[str, str], set[str]] = {}  # (class, attribute) → class names
        self.locals: list[dict[str, set[str]]] = []

    # imports
    def _resolve(self, node: ast.ImportFrom) -> str:
        if node.level == 0:
            return node.module or ""
        base = self.module.split(".")[: -node.level]
        return ".".join([*base, node.module] if node.module else base)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.asname:
                self.module_imports[alias.asname] = alias.name

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        source = self._resolve(node)
        for alias in node.names:
            self.from_imports[alias.asname or alias.name] = (source, alias.name)

    # scopes and declared types
    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.bases[node.name] = set().union(*(_annotation_names(b) for b in node.bases)) if node.bases else set()
        for stmt in node.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                self.attr_types.setdefault((node.name, stmt.target.id), set()).update(
                    _annotation_names(stmt.annotation))
        # Attribute types from every method's `self.a = <annotated param> | C(...)`.
        for stmt in node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                params = {a.arg: _annotation_names(a.annotation)
                          for a in [*stmt.args.args, *stmt.args.kwonlyargs] if a.annotation is not None}
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Assign):
                        targets = [t for t in sub.targets if isinstance(t, ast.Attribute)
                                   and isinstance(t.value, ast.Name) and t.value.id == "self"]
                        value_types = _constructed(sub.value)
                        if isinstance(sub.value, ast.Name) and sub.value.id in params:
                            value_types = params[sub.value.id]
                        for t in targets:
                            if value_types:
                                self.attr_types.setdefault((node.name, t.attr), set()).update(value_types)
                        # self.a, self.b = a, b
                        if (len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Tuple)
                                and isinstance(sub.value, ast.Tuple)):
                            for t, v in zip(sub.targets[0].elts, sub.value.elts, strict=False):
                                if (isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
                                        and t.value.id == "self"):
                                    vt = params.get(v.id, set()) if isinstance(v, ast.Name) else _constructed(v)
                                    if vt:
                                        self.attr_types.setdefault((node.name, t.attr), set()).update(vt)
        self.class_stack.append(node.name)
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()
        self.class_stack.pop()

    def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        local = {a.arg: _annotation_names(a.annotation)
                 for a in [*node.args.args, *node.args.kwonlyargs] if a.annotation is not None}
        for sub in ast.walk(node):
            if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                if _constructed(sub.value):
                    local.setdefault(sub.targets[0].id, set()).update(_constructed(sub.value))
            elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
                local.setdefault(sub.target.id, set()).update(_annotation_names(sub.annotation))
        self.locals.append(local)
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()
        self.locals.pop()

    visit_FunctionDef = _function
    visit_AsyncFunctionDef = _function

    def _receiver(self, value: ast.expr) -> tuple[str, frozenset]:
        if isinstance(value, ast.Name):
            if value.id in ("self", "cls") and self.class_stack:
                cls = self.class_stack[-1]
                return "self", frozenset({cls, *self.bases.get(cls, set())})
            if self.locals and value.id in self.locals[-1]:
                return "typed", frozenset(self.locals[-1][value.id])
            if value.id in self.module_imports or value.id in self.from_imports:
                return "module", frozenset({value.id})
        if (isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name)
                and value.value.id == "self" and self.class_stack):
            return "typed", frozenset(self.attr_types.get((self.class_stack[-1], value.attr), set()))
        return "unknown", frozenset()

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if ((isinstance(func, ast.Attribute) and func.attr == "to_thread")
                or (isinstance(func, ast.Name) and func.id == "to_thread")) and node.args:
            func = node.args[0]
        caller = ".".join(self.scope) or "<module>"
        if isinstance(func, ast.Name):
            self.calls.append(_Call(func.id, node.lineno, caller, "plain", frozenset()))
        elif isinstance(func, ast.Attribute):
            kind, types = self._receiver(func.value)
            if kind != "unknown":
                self.calls.append(_Call(func.attr, node.lineno, caller, kind, types))
        self.generic_visit(node)

    # resolution
    def sees(self, module: str, name: str) -> set[str]:
        """Local names under which `module.name` is visible here."""
        names = {local for local, ref in self.from_imports.items() if ref == (module, name)}
        if self.module == module:
            names.add(name)
        return names

    def is_module(self, alias: str, module: str) -> bool:
        if self.module_imports.get(alias) == module:
            return True
        parent, _, last = module.rpartition(".")
        return self.from_imports.get(alias) == (parent, last)


class CallGraph:
    def __init__(self, sources: dict[str, str]):
        """`sources`: repo-relative path → Python source (as committed)."""
        self._indexes: dict[str, _Index] = {}
        for path, text in sorted(sources.items()):
            index = _Index(module_name(path))
            try:
                index.visit(ast.parse(text))
            except SyntaxError:
                continue
            self._indexes[path] = index

    def callers(self, path: str, symbol: str) -> list[CallSite]:
        module = module_name(path)
        parts = symbol.split(".")
        sites = set()
        for file, index in self._indexes.items():
            if len(parts) == 1:
                visible = index.sees(module, parts[0])
                for c in index.calls:
                    plain = c.kind == "plain" and c.name in visible
                    via_module = (c.kind == "module" and c.name == parts[0]
                                  and any(index.is_module(alias, module) for alias in c.types))
                    if (plain or via_module) and not (file == path and c.caller == symbol):
                        sites.add(CallSite(file, c.line, c.caller))
            elif len(parts) == 2:
                cls, method = parts
                class_names = index.sees(module, cls)
                if not class_names:
                    continue
                for c in index.calls:
                    if c.name != method or (file == path and c.caller == symbol):
                        continue
                    if c.kind in ("self", "typed") and c.types & class_names:
                        sites.add(CallSite(file, c.line, c.caller))
        return sorted(sites, key=lambda s: (s.file, s.line, s.caller))
