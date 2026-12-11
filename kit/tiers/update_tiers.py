"""Update ajslice/tests/tiers.py after a wave, from a nightly run of the runner (kit/suite.sh nightly, cache off).
Usage: python -I update_tiers.py <tree> <nightly OUTDIR> <work dir> <label of the run>
1. collect list: <work dir>/collect.txt must hold `pytest --collect-only` of <tree> (node ids).
2. timings: the runner's per-test rows, OUTDIR/outcomes/*.tsv (node id, outcome, seconds) -> <work dir>/timings.json.
3. gen_tiers.py (same rules as work-package, no probe runs) on those timings gives every test's tier by the rules.
4. What changes in the table: NIGHTLY is what the rules now give (a test made cheap leaves it, a new long test
   enters it).  A run a test reads through the test cache (cachekit) is not a "shared resource" of the rules: the
   test is judged by its own seconds, so with an empty cache the first test of the middle tier that needs such a
   run pays for it once. TIER0 only loses entries (a test that is gone, or that the rules now put in nightly); no test ENTERS
   tier0 here, because that needs the one-process probe runs of work-package (kit/tiers/t1probe.py).  Everything else is
   tier1.  Tests with an explicit marker keep it whatever the table says (conftest.py).
Every number printed is (ours)."""
import collections, glob, importlib.util, json, os, subprocess, sys

TREE, RUN, WORK, LABEL = sys.argv[1:5]
HERE = os.path.dirname(os.path.abspath(__file__))
collect = os.path.join(WORK, "collect.txt")
order = [l.strip() for l in open(collect) if "::" in l]
rows = {}
for f in glob.glob(os.path.join(RUN, "outcomes", "*.tsv")):
    for line in open(f, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 3 and "::" in p[0]:
            rows[p[0]] = (p[1], float(p[2]))
missing = [n for n in order if n not in rows]
T = {n: {"s": rows[n][1] if n in rows else 0.0, "outcome": rows[n][0] if n in rows else "skipped", "subprocess": 0}
     for n in order}
json.dump({"tests": T, "source": LABEL}, open(os.path.join(WORK, "timings.json"), "w"))
print("collected", len(order), "| with a timing row", len(order) - len(missing), "| without", len(missing))
subprocess.run([sys.executable, "-I", os.path.join(HERE, "gen_tiers.py"), TREE, collect, WORK], check=True,
               env=dict(os.environ, TIERS_TIMINGS=os.path.join(WORK, "timings.json")))
G = json.load(open(os.path.join(WORK, "tiers_full.json")))
spec = importlib.util.spec_from_file_location("tiers_now", os.path.join(TREE, "ajslice/tests/tiers.py"))
now = importlib.util.module_from_spec(spec); spec.loader.exec_module(now)
old0, oldN = set(now.TIER0), set(now.NIGHTLY)
# Hand entries (read by hand): a full default optimizer run on a small model, measured at 10 s or less in the run
# named in the label, stays in the middle tier (the rule is there because a default run is usually long).
KEEP_TIER1 = {
    "ajslice/tests/test_v17_j1.py::test_parts_the_original_holds_none_of_give_one_design_of_separate_parts",
    "ajslice/tests/test_v17_j1.py::test_the_app_shows_a_design_of_separate_parts_as_one_design",
    "ajslice/tests/test_v17_t3.py::test_the_name_labels_the_run_and_nothing_else",
}
tier, why = {}, {}
for n in order:
    g, w = G["tier"][n], G["why"][n]
    if n in KEEP_TIER1 and w == "full default optimizer run" and T[n]["s"] < 60:
        tier[n], why[n] = "tier1", "hand: a short default run"
    elif g == "nightly":
        tier[n], why[n] = g, w
    elif n in old0:
        tier[n], why[n] = "tier0", "fast"
    else:
        tier[n], why[n] = "tier1", w if g != "tier0" else "not in a probe run"
json.dump({"tier": tier, "why": why}, open(os.path.join(WORK, "tiers_merged.json"), "w"), indent=0)
newN = {n for n in order if tier[n] == "nightly"}
new0 = {n for n in order if tier[n] == "tier0"}
ch = {"nightly -> tier1": sorted(n for n in oldN - newN if n in tier), "tier1 -> nightly": sorted(newN - oldN - old0),
      "tier0 -> nightly": sorted(old0 & newN), "tier0 gone (test no longer collected)": sorted(old0 - set(order)),
      "nightly gone (test no longer collected)": sorted(oldN - set(order))}
json.dump(ch, open(os.path.join(WORK, "changes.json"), "w"), indent=1)
for k, v in ch.items():
    print(f"{k}: {len(v)}")
secs = collections.defaultdict(float)
for n in order:
    secs[tier[n]] += T[n]["s"]
print({t: (sum(1 for n in order if tier[n] == t), round(secs[t])) for t in ("tier0", "tier1", "nightly")},
      "(tests, seconds in that run; explicit markers on tests not applied here)")
subprocess.run([sys.executable, "-I", os.path.join(HERE, "emit_tiers.py"), os.path.join(WORK, "tiers_merged.json"),
                collect, os.path.join(WORK, "tiers.py")], check=True, env=dict(os.environ, TIERS_LABEL=LABEL))
