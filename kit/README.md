# Release kit (from Tartnik 1.6.0)

Scripts the 1.6.0 release used, made path-independent. Run them from a shell on the build machine; set `LOCKDIR` to a
scratch folder (the shared lock files `heavy.lock` / `heavy2.lock` live there, rule E-10).

| Script | Does | Usage |
|---|---|---|
| `suite.sh` | the tests by tier (1.7): `fast` = one process, the `tier0` tests; `middle` = one file per process, two workers, `tier1`; `nightly` = every file; resumable; each file's state read from pytest's summary line (PASS, FAIL, CRASH_AT_EXIT, EMPTY, SKIPPED = skipped at module level, TIMEOUT …), with xfailed / xpassed counted and the file's seconds pytest's own (`wait=` = time spent waiting for a slot, apart). Since 1.7: each test's outcome and seconds in `OUT/outcomes/` (JUnit `.xml` + `.tsv`); killing the runner (process group, Ctrl-C or pid) stops the pytest it started and frees its slot, and a resume stops a still-running earlier run of a file before running it again; `middle` / `nightly` run the longest file first (1.6.0's seconds; a file with no timing counts as long). Also: `middle`'s collect step lists node ids whatever the tree's `-q` / `-v` and is judged by what it collected (pytest's collection line or node ids), so a crash at exit after it is noted in `progress.txt` and the run goes on; a tree with no `blind/` gives no `ls` noise | `suite.sh fast\|middle\|nightly TREE OUT [PRIORITY_LIST]`; `HEAVY=<lock command>`, `WORKERS`, `TIMEOUT`, `PYTEST_ARGS="…"` (extra pytest arguments; the caller's `PYTHONPATH` is kept after TREE, so `-p plugin` needs no HEAVY wrapper), `OUTCOMES=0` (off), `TIMINGS=<json>`; 1.6.0's form `suite.sh TREE OUT [PRIORITY_LIST] [reverse]` still works (its order unchanged). No extra `-q`: `pyproject.toml` has one |
| `suite.sh joints` / `gui` / `release` (1.7a) | `joints`: every test (nightly ones included) of the joint files — `test_v17_j0`, `j1`, `j1b`, `j2`, `j2c`, `j3`, `j5`, `j6`, `j7`, `j8`, `test_v13_joints`, `test_v14_loop_pins`, `test_v15_pins`, `test_v17a_pins_rank`, `test_v17a_w2_joints`, `test_v17a_tangent_planes` (`JOINT_FILES` overrides) — one file per process, resumable per file, a listed file the tree lacks is `state=MISSING` (a failure). **A joint package's merge runs it** beside the fast tier and the link matrix (once, a regression of `test_v17_j8`, nightly tier, was merged because the gate ran neither). `gui`: every file whose source names PySide6, `ajslice.gui` or "screenshot", every test in it — **a GUI package's merge runs it** (once, a screenshot test outside the files checked failed later). `release`: `-m release` (the release step's own tests: `test_v17_p.py`'s full sweep, 177 units); a plain or nightly run leaves them out (`conftest.py`; `AJSLICE_RELEASE=1` takes them in) | `suite.sh joints\|gui\|release TREE OUT` (same environment as above) |
| `joint_scorecard.py` | the joint scorecard: the optimizer over the link family (`fixtures/synthetic_v170/`), 24 models × sizes 0.75 / 1 / 1.5 × presets 300 / 300-LFP / 300-NMC, one table per link (expected outcome by formula, the code's reason beside it); resumable, claims per run. 1.7a: `--workers` (default 2) runs two at a time, each run through `--wrap` (one lock per run). **Finding, not changed (A4, row K, 2026-11-23):** the expected rule for a manifest link that holds nothing (`hold: none`, e.g. `neighbours150`) is *separate* whatever the distance, while the code calls two parts a link only when they are closer than the joint gap g (`joint_gap_um`); where 150 µm × size is over g the code sees two unlinked bodies and offers ordinary designs, which the table counts as a miss. Not a defect of the optimizer; the expected rule is kept as it is so that the wave's comparison uses the same measuring stick (ours, `joint_gap_um` on this tree: 150 µm × size is over g in 5 of the 9 runs — all three sizes at 300, g = 87.5 µm; size 1.5 at 300-LFP and 300-NMC, 225 against g = 161.2 µm — the five a blind test scorecard counted as missed) | `python kit/joint_scorecard.py run --out DIR [--slice first\|all] --wrap heavy [--workers 2]`; `… table --out DIR` |
| `ruler.py` (1.8, C0) | the timing ruler: wraps the slicer stages, the layer rules (classify, overhang, widen, support), each check of `rules/constraints.py`, `metrics.compare` and its parts, the optimizer (each candidate, each operator, the repair rounds and every re-slice a repair makes, with layers re-sliced against layers changed), the pairwise loops (exact pair tests counted) and the LISP writer **at run time, from outside `ajslice/`**, and takes every wrapper out when it closes (`test_v18_ruler.py`: ruler on = ruler off, same flags and `.lsp` bytes). One event per call as it ends (`events.jsonl`; a killed run keeps them; SIGTERM writes the open calls), one row per stage (per candidate for the optimizer) per run (`rows.csv`), which `Metrics` fields each `compare` result had read (`compare_reads.json`). Seconds from `time.perf_counter` in `kit/` only. A stage already open is not timed again; the CLI's estimate before slicing is labelled `estimate › …`. `--cprofile` (in a spec) adds a top-functions listing. Results in `docs/v1.8/RULER_WAVE1.md` | `python kit/ruler.py plans DIR` (the run lists); `python kit/ruler.py campaign --plan DIR/x.json --out OUT --wrap heavy` (resumable: a run with `done` is skipped; each run is `heavy timeout -s TERM <limit> python kit/ruler.py one --spec RUN/spec.json`); `python kit/ruler.py rows RUN` (rows of a killed run); `python kit/ruler.py table OUT… --out t.json` (the note's numbers). In Python: `with Ruler(out_dir, meta): …` |
| `tlog.py` | pytest plugin: each test's seconds as it ends, and every in-process slicer / optimizer call with a key (the timing tables of `docs/qa/TIMINGS_v1.6.0.md`) | `PYTHONPATH=TREE:TREE/kit TLOG=out.jsonl python -m pytest -p tlog FILE` |
| `tiers/` | how `ajslice/tests/tiers.py` was made (1.7): `optscan.py` (which tests reach a full optimizer run), `t1probe.py` (pytest plugin: which fast tests build a window or start a process), `gen_tiers.py` (timings + sources + probe → a tier per test), `emit_tiers.py` (writes `tiers.py`). Run again after tests are renamed or re-timed | see each script's first lines |
| `gate_opt.py` | the designs the optimizer offers for one model with one tree (version-agnostic) | `python3 -I gate_opt.py TREE MODEL.stl HEIGHT_UM preserve OUT.json` |
| `gate.sh` | the gate over a list of `model:height` lines, resumable | `gate.sh TREE TAG LIST OUTDIR [intent]` |
| `stage_shares.py` | each slicing stage's share of the time, and the ETA's accuracy | `python3 stage_shares.py model.stl:500 …` (with `PYTHONPATH=TREE`) |
| `check_dlls.py` | every DLL a Windows bundle imports is a system DLL or present (needs `pip install pefile`) | `python3 check_dlls.py BUNDLE_DIR` |
| `make_manifest.py` | the changed files between two tags, with hashes, for the desktop sync | in the repo: `python3 make_manifest.py v1.6.0 v1.7.0 manifest.json Tartnik_v1.7.0/` |
| `sync_release.py` | guarded desktop sync: replace a file only if it still matches the old release; never delete | on the desktop: `python3 sync_release.py manifest.json Tartnik_v1.7.0.zip <tools/ajslice>` |

Source ZIP of a tag: `git archive --format=zip --prefix=Tartnik_v1.7.0/ -o Tartnik_v1.7.0.zip v1.7.0`.
Repository bundle: `git bundle create Tartnik_repo_v1.7.0.bundle --all`.
Third-party models (the maintainer's, the corpus) are inputs only: their outputs stay in scratch (E-1).

## The ruler (Tartnik 1.8, package C0): where the seconds go

`kit/ruler.py` times a slice or an optimizer run stage by stage without changing the package: it puts timing
wrappers around a fixed list of functions (`STAGES` in the script, plus every registered optimizer operator) when a
`Ruler` opens and takes them all out when it closes. Nothing under `ajslice/` is edited, and with no ruler open the
wrappers are not there at all. Every number it writes is the software's own time on this machine (ours).

Run it (two CPU cores shared: every run takes the machine lock):
```
cd <tree> && export PYTHONPATH=$PWD QT_QPA_PLATFORM=offscreen
python kit/ruler.py plans scratch/c0/plans          # the run lists, one JSON per item
python kit/ruler.py campaign --plan scratch/c0/plans/synth.json --out OUT --wrap heavy
python kit/ruler.py table OUT --out numbers.json                      # the cost tables over the finished runs
```
A run is a spec (`{"run_id", "kind": "slice" | "optimize", "model", "height_um" | "scale", "preset", "limit_s"}`):
`slice` runs the CLI's `ajslice slice` in the ruler's process (preset `300` with the usual values typed: droplet 30 µm,
layer 2 µm, critical 40°); `optimize` runs `optimize.worker.run_task` — what the app's *Optimize for AJ* worker runs —
with intent preserve, the target height and an 8000 µm width. Each run folder holds `events.jsonl` (one line per timed
call, written as it ends), `rows.csv` (one row per stage, and per candidate for the optimizer: calls, seconds, own
seconds, real sliced layers, pieces per layer, extras such as pair tests or layers re-sliced / changed),
`compare_reads.json`, `result.json`, `console.log`. A campaign is resumable: a folder with `done` is skipped, a
half-done one is run again; a run stopped at its limit keeps its events and says so in `stopped.txt`.
Third-party models (the maintainer's, the corpus): their run folders stay in scratch (E-1).
