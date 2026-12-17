"""Which code shaped a saved result, down to the function.

The scoring hash (param_set.scoring_params_hash) sees weights and gates, not a
change to how an input is read: debt, capital spending, a fair value. A saved
result that takes hours to rebuild then passes for current when it is not.

``units(roots)`` walks from the named functions through everything they mention
in data/, models/ and scripts/, and hashes each function, class and constant it
reaches. Comments, docstrings and layout do not count. Names are matched by
spelling, not resolved, so it errs towards including too much.
"""
import ast
import hashlib
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGES = ('data', 'models', 'scripts')


def _module_file(root, module):
    base = os.path.join(root, *module.split('.'))
    return next((p for p in (base + '.py', os.path.join(base, '__init__.py'))
                 if os.path.exists(p)), None)


def _imports(tree):
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            yield from (a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            yield n.module
            yield from (f'{n.module}.{a.name}' for a in n.names)


def _strip_docstrings(tree):
    for n in ast.walk(tree):
        body = getattr(n, 'body', None)
        if (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and body
                and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            n.body = body[1:] or [ast.Pass()]
    return tree


def _top_level(tree):
    """``(name, node)`` for each function, class and assigned constant."""
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield n.name, n
        elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                yield from ((x.id, n) for x in ast.walk(t) if isinstance(x, ast.Name))


def _mentions(node):
    return ({x.id for x in ast.walk(node) if isinstance(x, ast.Name)}
            | {x.attr for x in ast.walk(node) if isinstance(x, ast.Attribute)})


def units(entry, roots, files=(), ignore=(), root=ROOT):
    """``{'models/dcf.py:two_stage_ev': hash}`` for all that *roots* (names in
    the module *entry*) reach, plus each of *files* whole. *ignore* names files
    or folders (``'data/db/'``) that cannot shape the result."""
    todo, defs, seen = [_module_file(root, entry)], {}, set()
    first = os.path.relpath(todo[0], root)
    while todo:
        path = todo.pop()
        rel = os.path.relpath(path, root)
        if path in seen or rel.startswith(tuple(ignore)):
            continue
        seen.add(path)
        with open(path, encoding='utf-8') as f:
            tree = _strip_docstrings(ast.parse(f.read()))
        for name, node in _top_level(tree):
            defs.setdefault(name, []).append((rel, node))
        for m in _imports(tree):
            if m.split('.')[0] in PACKAGES:
                p = _module_file(root, m)
                if p:
                    todo.append(p)
    out, names = {}, [(n, first) for n in roots]
    done = set()
    while names:
        name, only = names.pop()
        if name in done:
            continue
        done.add(name)
        body = {}
        for rel, node in defs.get(name, ()):
            if only and rel != only:
                continue
            body.setdefault(rel, []).append(ast.dump(node))
            names += [(m, None) for m in _mentions(node)]
        for rel, dumps in body.items():
            out[f'{rel}:{name}'] = _digest('\n'.join(dumps).encode())
    for p in files:
        with open(p, 'rb') as f:
            out[os.path.relpath(p, root)] = _digest(f.read())
    return out


def _digest(data):
    return hashlib.sha256(data).hexdigest()[:12]


def combined(parts):
    return _digest('\n'.join(f'{k} {v}' for k, v in sorted(parts.items())).encode())


def changed(old, new):
    return sorted(k for k in {*old, *new} if old.get(k) != new.get(k))
