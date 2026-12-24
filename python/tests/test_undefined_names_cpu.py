"""No module of the package reads a global name that nothing defines: a runner's device path is not covered by the CPU
tests, and a name lost in a move would only fail on the GPU."""
import ast
import builtins
import symtable

from perseus._paths import PKG

MODULE_NAMES = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__path__", "__package__", "__spec__"}


def undefined(path):
    src = path.read_text()
    if any(isinstance(n, ast.ImportFrom) and n.names[0].name == "*" for n in ast.walk(ast.parse(src))):
        return set()
    top = symtable.symtable(src, str(path), "exec")
    tables, defined, read = [top], set(MODULE_NAMES), set()
    while tables:
        t = tables.pop()
        tables += t.get_children()
        for s in t.get_symbols():
            if (t is top or s.is_declared_global()) and (s.is_assigned() or s.is_imported() or s.is_namespace()):
                defined.add(s.get_name())
            if s.is_referenced() and (t is top or s.is_global()):
                read.add(s.get_name())
    return read - defined


def test_every_global_name_is_defined():
    bad = {str(p.relative_to(PKG)): names for p in sorted(PKG.rglob("*.py")) if (names := undefined(p))}
    assert not bad, bad
