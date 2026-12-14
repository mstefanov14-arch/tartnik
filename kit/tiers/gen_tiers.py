"""work-package (scratch): derive the tier of every collected test from 1.6.0's timings, the test sources (AST) and the
probe runs; write the table of ajslice/tests/tiers.py.  Every number it prints is (ours).
Usage: python -I gen_tiers.py <tree> <collect.txt> <out_dir> [probe.jsonl ...]

tier0   = real 1.6.0 timing (passed / failed), under 0.5 s, no subprocess, no shared module resource (a module- or
          session-scoped fixture of its file, or a module-level memo dict its helpers fill) whose first user took
          0.5 s or more, not nightly, and in every probe run given: passed, built no QApplication, started no process,
          under 0.5 s.
nightly = 60 s or more alone (its own seconds, or a shared resource it needs whose first user took 60 s or more);
          reaches a full default optimizer run (`optimize(...)` with neither operators= nor max_candidates=);
          runs the command-line optimizer in a subprocess (listed by hand below, from optscan.py's sites).
tier1   = everything else, and every test with no real timing."""
import ast, collections, glob, json, os, sys

TREE, COLLECT, OUT = sys.argv[1:4]
PROBES = sys.argv[4:]
# the per-test timings: 1.6.0's by default; TIERS_TIMINGS=<json with {"tests": {node: {"s", "outcome", "subprocess"}}}>
# for a later run (update_tiers.py makes one from the runner's outcomes/*.tsv)
T = json.load(open(os.environ.get("TIERS_TIMINGS") or os.path.join(TREE, "docs/qa/TIMINGS_v1.6.0.json")))["tests"]
order = [l.strip() for l in open(COLLECT) if "::" in l]

# Default-run sites that do no optimizer work (read by hand): `_optimize` is replaced by a fake in test_v16_gate's
# `calls` fixture; test_v10_core3d's cancel test cancels before any work; the CLI tests that only check a refusal.
NOT_A_RUN = {
    "ajslice/tests/test_v16_gate.py::test_rooms_held_open_and_nothing_offered_tries_the_15_route",
    "ajslice/tests/test_v16_gate.py::test_a_design_offered_runs_once",
    "ajslice/tests/test_v16_gate.py::test_no_room_held_open_runs_once",
    "ajslice/tests/test_v16_gate.py::test_the_15_route_offers_nothing_either_keeps_the_first_answer",
    "ajslice/tests/test_v10_core3d.py::test_optimize_cancel_and_bad_intent",
    "ajslice/tests/test_v11_gui.py::test_a2_sheet_optimizer_and_diagnoses_get_the_same_profile",
    "ajslice/tests/blind/test_v10_cli.py::test_optimize_rejects_bad_input_before_working",
    "ajslice/tests/blind/test_v10_cli.py::test_optimize_refuses_a_non_empty_out_and_a_missing_mesh",
    "ajslice/tests/blind/test_v10_cli.py::test_optimize_needs_an_intent",
}
MEMO = {"_RUNS", "_CACHE", "_RENDER", "_RUN", "_PLANS", "_TABLE", "_RES"}


def scope_of(dec):
    for d in dec:
        if isinstance(d, ast.Call):
            for k in d.keywords:
                if k.arg == "scope" and isinstance(k.value, ast.Constant):
                    return k.value.value, any(kk.arg == "autouse" and getattr(kk.value, "value", False)
                                              for kk in d.keywords)
            if any(kk.arg == "autouse" and getattr(kk.value, "value", False) for kk in d.keywords):
                return "function", True
    return None, False


def analyse(rel):
    mod = ast.parse(open(os.path.join(TREE, rel), encoding="utf-8").read())
    funcs, tests, shared, autouse = {}, [], set(), []
    memo_globals = {n.target.id if isinstance(n, ast.AnnAssign) else n.targets[0].id
                    for n in mod.body if isinstance(n, (ast.Assign, ast.AnnAssign))
                    and isinstance(n.target if isinstance(n, ast.AnnAssign) else n.targets[0], ast.Name)
                    and (n.target.id if isinstance(n, ast.AnnAssign) else n.targets[0].id) in MEMO}

    def add(fn, cls=None):
        funcs.setdefault(fn.name, fn)
        sc, au = scope_of(fn.decorator_list)
        if sc in ("module", "session", "package", "class"):
            shared.add(fn.name)
        if au:
            autouse.append(fn.name)
        if fn.name.startswith("test") and (cls is None or cls.startswith("Test")):
            tests.append(((cls + "::" if cls else "") + fn.name, fn))
    for n in mod.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add(n)
        elif isinstance(n, ast.ClassDef):
            for s in n.body:
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    add(s, n.name)
    info = {}
    for name, fn in funcs.items():
        names, default = set(), False
        for x in ast.walk(fn):
            if isinstance(x, ast.Name):
                names.add(x.id)
            elif isinstance(x, ast.Attribute):
                names.add(x.attr)
            if isinstance(x, ast.Call):
                f = x.func
                nm = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
                if nm == "optimize" and not ({"operators", "max_candidates"} & {k.arg for k in x.keywords}):
                    default = True
        names |= {a.arg for a in fn.args.args}
        info[name] = (names, default)
    out = {}
    for q, fn in tests:
        seen, res, default, stack = set(), set(), False, [fn.name] + autouse
        while stack:
            nm = stack.pop()
            if nm in seen:
                continue
            seen.add(nm)
            if nm in shared and nm != fn.name:
                res.add("fx:" + nm)
            if nm in memo_globals:
                res.add("memo:" + nm)
            if nm in info:
                names, d = info[nm]
                default |= d
                stack += [x for x in names if x in info or x in memo_globals]
        out[q] = {"res": sorted(res), "default_opt": default}
    return out


files = sorted({k.split("::")[0] for k in order})
static = {}
for f in files:
    for q, v in analyse(f).items():
        static[f + "::" + q] = v


def func_of(node):                                   # node id -> file::[Class::]func (no parameters)
    return node.split("[", 1)[0]


real = lambda n: T[n]["outcome"] in ("passed", "failed")
# cost of a shared resource = seconds of its first user that ran (collection order), (ours)
cost = {}
for n in order:
    st = static.get(func_of(n), {"res": []})
    for r in st["res"]:
        key = (n.split("::")[0], r)
        if key not in cost and real(n):
            cost[key] = T[n]["s"]
# CLI optimizer runs in a subprocess (from optscan.py's sites, read by hand)
CLI_RUNS = {"ajslice/tests/blind/test_v10_cli.py::test_optimize_never_changes_the_source"}
for k in static:
    if k.startswith("ajslice/tests/blind/test_v10_optimizer.py::") and static[k]["res"]:
        CLI_RUNS.add(k)

probe = {}
for p in PROBES:
    for line in open(p):
        r = json.loads(line)
        probe.setdefault(r["node"], []).append(r)

tier, why = {}, {}
for n in order:
    fq, f = func_of(n), n.split("::")[0]
    st = static.get(fq, {"res": [], "default_opt": False})
    v = T[n]
    rcost = max([cost.get((f, r), 0.0) for r in st["res"]] or [0.0])
    alone = max(v["s"] if real(n) else 0.0, rcost)
    if alone >= 60:
        tier[n], why[n] = "nightly", "60 s or more alone (%.0f s)" % alone
    elif st["default_opt"] and fq not in NOT_A_RUN:
        tier[n], why[n] = "nightly", "full default optimizer run"
    elif fq in CLI_RUNS:
        tier[n], why[n] = "nightly", "command-line optimizer run"
    elif not real(n):
        tier[n], why[n] = "tier1", "no real timing"
    elif v["s"] >= 0.5 or v["subprocess"] or rcost >= 0.5:
        tier[n], why[n] = "tier1", "slow, subprocess or slow shared resource"
    else:
        ps = probe.get(n, [])
        if PROBES and not ps:
            tier[n], why[n] = "tier1", "not in a probe run"
        elif any(r.get("outcome") != "passed" or r.get("qapp") or r.get("popen") or r.get("mp") or r["s"] >= 0.5
                 for r in ps):
            tier[n], why[n] = "tier1", "probe: " + ",".join(sorted({k for r in ps for k in ("qapp", "popen", "mp")
                                                                     if r.get(k)} | ({"slow"} if any(
                r["s"] >= 0.5 for r in ps) else set()) | ({"outcome"} if any(
                r.get("outcome") != "passed" for r in ps) else set())))
        else:
            tier[n], why[n] = "tier0", "fast"

os.makedirs(OUT, exist_ok=True)
json.dump({"tier": tier, "why": why}, open(os.path.join(OUT, "tiers_full.json"), "w"), indent=0)
open(os.path.join(OUT, "tier0_candidates.txt"), "w").write("\n".join(n for n in order if tier[n] == "tier0") + "\n")
c = collections.Counter(tier.values())
secs = collections.defaultdict(float)
for n, t in tier.items():
    if real(n):
        secs[t] += T[n]["s"]
print({t: (c[t], round(secs[t], 1)) for t in ("tier0", "tier1", "nightly")}, "total", len(tier))
print(collections.Counter(why.values()).most_common(20))
