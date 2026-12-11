"""work-package (scratch): which test functions reach a full default optimizer run or a command-line optimizer run in a
subprocess, by AST over each test file (helpers and fixtures defined in the same file followed transitively).
Full default run = a call of `optimize(...)` / `X.optimize(...)` with neither `operators=` nor `max_candidates=`.
CLI run in a subprocess = a call whose arguments hold the string "optimize" and whose callee is not `main`
(the in-process CLI, which these tests run with a fake optimizer) and not a BatchSpec / setattr.
Usage: python -I optscan.py <tree> > out.json"""
import ast, glob, json, os, sys

tree = sys.argv[1]
out = {}
for path in sorted(glob.glob(os.path.join(tree, "ajslice/tests/test_*.py")) +
                   glob.glob(os.path.join(tree, "ajslice/tests/blind/test_*.py"))):
    rel = os.path.relpath(path, tree)
    mod = ast.parse(open(path, encoding="utf-8").read())
    funcs = {}            # name -> FunctionDef (module level and class methods, by bare name)
    tests = []            # (qualname, node)
    for node in mod.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.setdefault(node.name, node)
            if node.name.startswith("test"):
                tests.append((node.name, node))
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    funcs.setdefault(sub.name, sub)
                    if sub.name.startswith("test") and node.name.startswith("Test"):
                        tests.append((node.name + "::" + sub.name, sub))

    def direct(fn):
        default, cli, called = [], [], set()
        for n in ast.walk(fn):
            if isinstance(n, ast.Call):
                f = n.func
                name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
                if name:
                    called.add(name)
                kws = {k.arg for k in n.keywords}
                if name == "optimize" and not ({"operators", "max_candidates"} & kws):
                    default.append(n.lineno)
                strs = []
                for a in n.args:
                    if isinstance(a, ast.Constant):
                        strs.append(a.value)
                    elif isinstance(a, (ast.List, ast.Tuple)):
                        strs += [e.value for e in a.elts if isinstance(e, ast.Constant)]
                if "optimize" in strs and name not in ("main", "setattr", "BatchSpec", "check_spec", "_batch", "get",
                                                       "startswith", "index", "count"):
                    cli.append((name, n.lineno))
            elif isinstance(n, ast.Name):
                called.add(n.id)        # helpers passed by name, e.g. map(run, ...)
        return default, cli, called

    info = {name: direct(fn) for name, fn in funcs.items()}

    def reach(name, seen):
        if name in seen or name not in info:
            return [], []
        seen.add(name)
        d, c, called = info[name]
        d, c = list(d), list(c)
        fn = funcs[name]
        params = [a.arg for a in fn.args.args]
        for x in list(called) + params:
            if x != name:
                d2, c2 = reach(x, seen)
                d += d2; c += c2
        return d, c

    for q, fn in tests:
        d, c = reach(fn.name, set())
        if d or c:
            out[rel + "::" + q] = {"default_opt_lines": sorted(set(d)), "cli_opt": sorted(set(map(tuple, c)))}
json.dump(out, sys.stdout, indent=1)
