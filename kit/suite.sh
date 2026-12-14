#!/bin/bash
# Tartnik test runner by tier (release kit; tiers from 1.7: ajslice/tests/tiers.py).
#   usage: suite.sh fast|middle|nightly|joints|gui|release TREE OUTDIR [PRIORITY_LIST]
#     fast    = one process, -m tier0 (budget about 5 minutes)
#     middle  = one file per process, WORKERS at once, -m tier1, only the files that have a tier1 test (and any file
#               that fails to collect); resumable; longest first (below)
#     nightly = every test file, one per process, WORKERS at once, no marker filter (the `release` tests are left out
#               by conftest); resumable; longest first
#     joints  = (1.7a) the joint files below ($JOINT_FILES), every test in them, nightly ones included, one file per
#               process; resumable per file; a listed file the tree lacks is state=MISSING (a failure).  The gate of a
#               joint package's merge, beside the fast tier and the link matrix
#     gui     = (1.7a) every test file whose source opens the app or takes a screenshot (it names PySide6, ajslice.gui
#               or "screenshot"), every test in it; resumable.  The gate of a GUI package's merge
#     release = (1.7a) -m release (the release step's own tests, e.g. test_v17_p.py's full sweep), only the files that
#               have one; resumable
#   1.6.0's form still works: suite.sh TREE OUTDIR [PRIORITY_LIST] [reverse]  (every file, one worker, MARK="-m …")
#   env: PYTHON (python3); WORKERS (2); TIMEOUT seconds per process (fast 1800, middle / gui 3600, nightly / joints /
#        release 0 = no limit); JOINT_FILES (joints: the file names, space-separated; default the list below);
#        HEAVY = a command prefix for every pytest process (default: flock on LOCKDIR/heavy.lock for worker 1 and
#        LOCKDIR/heavy2.lock for worker 2, at nice 10 — rule E-10); LOCKDIR (${TMPDIR:-/tmp});
#        PYTEST_ARGS = extra pytest arguments for every pytest process (e.g. "-p myplugin"); the caller's PYTHONPATH
#        is kept after TREE, so a plugin outside the tree needs no HEAVY wrapper;
#        OUTCOMES (1) = per-test outcomes in OUTDIR/outcomes/NAME.xml (JUnit) and NAME.tsv (node id, outcome
#        passed|failed|error|skipped|xfailed|xpassed, seconds); 0 = off;
#        TIMINGS (TREE/docs/qa/TIMINGS_v1.6.0.json) = the order of middle / nightly: the PRIORITY_LIST first, then
#        files with no timing there (counted as long), then longest first by its per-file seconds.
#   Run one invocation per OUTDIR at a time (the workers share it; rerun the same command to resume).
#   Killing the runner (its process group, Ctrl-C, or its pid) stops the pytest it started within a few seconds and
#   frees its slot (a watchdog beside each pytest); OUTDIR/running/NAME names the live run of each file.  A resume
#   STOPS a run of the same file still alive from an earlier, dead runner before it starts the file again (one run per
#   log); a file a live runner holds is left to it.
# Pass / fail is read from pytest's own summary line, never from the exit code alone.  OUTDIR/results.txt, one line
# per file:  FILE state=S rc=N passed=P failed=F errors=E skipped=K xfailed=X xpassed=Y Ns wait=Ws | summary line
#   (Ns = pytest's own seconds from its summary line, or the process's seconds when there is none; wait = seconds
#   spent waiting for a slot, not in Ns)
#   PASS           summary line, no failed / error, rc 0
#   FAIL           the summary line counts failed or error tests
#   CRASH_AT_EXIT  the summary line counts no failed / error test, but the process ended by a signal (rc > 128,
#                  e.g. 134 abort, 139 segfault) after it was printed — not a failed test, not a pass
#   EMPTY          rc 5, nothing skipped: no test selected or collected (a file whose tests are all in other tiers)
#   SKIPPED        rc 5 and the summary line counts skipped: the file is skipped as a whole (module level)
#   TIMEOUT        rc 124 (TIMEOUT reached)
#   NO_SUMMARY     no summary line (crashed or interrupted before pytest finished)
#   RC_MISMATCH    a clean summary line but rc 1–128 (read the log)
#   MISSING        (joints) a listed file is not in the tree
# Exit status: 0 = every file PASS / EMPTY / SKIPPED; 1 = any FAIL / TIMEOUT / NO_SUMMARY / RC_MISMATCH / MISSING;
# 3 = otherwise,
# when a CRASH_AT_EXIT was recorded.  Logs: OUTDIR/logs/; totals: OUTDIR/summary.txt.
set -u
case "${1:-}" in
  fast|middle|nightly|joints|gui|release) MODE=$1; shift ;;
  *) MODE=legacy ;;
esac
[ $# -ge 2 ] || { sed -n '2,17p' "$0"; exit 2; }
W=$(cd "$1" && pwd) || exit 2; mkdir -p "$2/logs" || exit 2; O=$(cd "$2" && pwd); PRI=$(realpath "${3:-/dev/null}")
REV=""; [ "$MODE" = legacy ] && REV=${4:-}
PY=${PYTHON:-python3}; LOCKDIR=${LOCKDIR:-${TMPDIR:-/tmp}}; mkdir -p "$LOCKDIR"; LOCKDIR=$(cd "$LOCKDIR" && pwd)
case "$MODE" in
  fast) T=${TIMEOUT:-1800}; MK="-m tier0" ;;
  middle) T=${TIMEOUT:-3600}; MK="-m tier1" ;;
  nightly|joints) T=${TIMEOUT:-0}; MK="" ;;
  gui) T=${TIMEOUT:-3600}; MK="" ;;
  release) T=${TIMEOUT:-0}; MK="-m release" ;;
  legacy) T=${TIMEOUT:-3600}; MK=${MARK:-} ;;
esac
NW=${WORKERS:-2}; [ "$MODE" = legacy ] && NW=1
XA=${PYTEST_ARGS:-}; OC=${OUTCOMES:-1}; TIMINGS=${TIMINGS:-$W/docs/qa/TIMINGS_v1.6.0.json}
cd "$W"; export PYTHONPATH=$W${PYTHONPATH:+:$PYTHONPATH} QT_QPA_PLATFORM=offscreen
touch "$O/results.txt"; mkdir -p "$O/running"; [ "$OC" = 1 ] && mkdir -p "$O/outcomes"
MAINPID=$$
# the joint tier (1.7a; wave 1's lesson: a regression of test_v17_j8 reached v17 because the merge gate ran the fast
# tier and the link matrix only).  A file added to the joint work is added here.
JOINT_FILES=${JOINT_FILES:-"test_v17_j0 test_v17_j1 test_v17_j1b test_v17_j2 test_v17_j2c test_v17_j3 test_v17_j5 \
test_v17_j6 test_v17_j7 \
test_v17_j8 test_v13_joints test_v14_loop_pins test_v15_pins test_v17a_pins_rank test_v17a_w2_joints \
test_v17a_tangent_planes"}

heavy() {     # heavy WORKER_INDEX command...   (one of the shared locks, or $HEAVY)
  local i=$1; shift
  if [ -n "${HEAVY:-}" ]; then $HEAVY "$@"; return $?; fi
  local lock=$LOCKDIR/heavy.lock; [ $(( i % 2 )) -eq 0 ] && lock=$LOCKDIR/heavy2.lock
  [ "$REV" = reverse ] && lock=$LOCKDIR/heavy2.lock
  flock "$lock" nice -n 10 "$@"
}
# Every pytest runs under timeout (TIMEOUT 0 = "timeout 0", no limit), so it is in its own process group, and under
# _suite_child, which writes the run's marker and starts a watchdog that stops that group when a runner pid is gone.
TO=(timeout "$T"); [ "$T" -gt 0 ] 2>/dev/null || TO=(timeout 0)
_suite_child() {   # _suite_child MARKER "RUNNER_PIDS" command...  (inside timeout's process group; then exec)
  local m=$1 w=$2 me=$$ pg; shift 2
  pg=$(ps -o pgid= -p $$ | tr -d ' ')
  echo "$me $pg $w $(date +%s)" > "$m"
  # the watchdog is its own small bash (its command line does not repeat pytest's, which 1.6.0's form pgreps for)
  bash -c 'trap "" TERM INT HUP; me=$1 pg=$2 w=$3
    while kill -0 "$me" 2>/dev/null; do
      for p in $w; do
        kill -0 "$p" 2>/dev/null && continue
        kill -TERM -- "-$pg"; for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$me" 2>/dev/null || break; sleep 1; done
        kill -KILL -- "-$pg"; exit 0
      done
      sleep 1
    done' suite-watchdog "$me" "$pg" "$w" 3>&- 4>&- 5>&- 6>&- 7>&- 8>&- 9>&- </dev/null >/dev/null 2>&1 &
  exec "$@"
}
export -f _suite_child
mark_of() { echo "$O/running/$(echo "$1" | tr '/' '_')"; }

stale() {     # stale NAME : 1 = a live runner holds NAME (leave it); 0 = free (an earlier dead runner's run is stopped)
  local m pid pg mp wp st i
  m=$(mark_of "$1"); [ -f "$m" ] || return 0
  read -r pid pg mp wp st < "$m"
  if [ "${mp:-}" != "$MAINPID" ] && kill -0 "${mp:-0}" 2>/dev/null && grep -qa suite.sh "/proc/$mp/cmdline" 2>/dev/null
  then return 1; fi
  if kill -0 "${pid:-0}" 2>/dev/null && grep -qa pytest "/proc/$pid/cmdline" 2>/dev/null \
     && [ "$(ps -o pgid= -p "$pid" | tr -d ' ')" = "$pg" ]; then
    kill -TERM -- "-$pg" 2>/dev/null
    for i in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-$pg" 2>/dev/null; sleep 1
    echo "STOPPED $(date +%T) an earlier run of $1 still alive (pid $pid, group $pg) before starting it again" >> "$O/progress.txt"
  fi
  rm -f "$m"; return 0
}

run_py() {    # run_py WORKER_INDEX NAME LOG pytest-args...   -> rc; sets RW (seconds waited for a slot), RS (process s)
  local i=$1 name=$2 log=$3 m t0 t1 rc pid pg mp wp st; shift 3
  m=$(mark_of "$name"); rm -f "$m"; t0=$(date +%s)
  heavy "$i" "${TO[@]}" bash -c '_suite_child "$@"' _ "$m" "$MAINPID $BASHPID" "$PY" -m pytest -p no:cacheprovider \
    -W ignore::DeprecationWarning -W "ignore:record_property is incompatible:pytest.PytestWarning" $XA "$@" \
    > "$log" 2>&1        # (a test's record_property beside the runner's own --junitxml: the note is not a finding)
  rc=$?; t1=$(date +%s); st=$t0
  [ -f "$m" ] && read -r pid pg mp wp st < "$m"; rm -f "$m"
  RW=$(( ${st:-$t0} - t0 )); RS=$(( t1 - ${st:-$t0} ))
  return $rc
}

junit() {     # junit NAME -> the --junitxml argument for NAME's run (none when OUTCOMES=0)
  [ "$OC" = 1 ] && echo "--junitxml=$O/outcomes/$(echo "$1" | tr '/' '_').xml"
}

outcomes() {  # outcomes NAME LOG -> OUTDIR/outcomes/NAME.tsv from the JUnit file and pytest's XPASS lines (-rX)
  local x; x=$O/outcomes/$(echo "$1" | tr '/' '_').xml
  [ "$OC" = 1 ] && [ -s "$x" ] || return 0
  "$PY" - "$x" "$2" "${x%.xml}.tsv" <<'PYEOF' || echo "outcomes: could not read $x" >> "$O/progress.txt"
import os, re, sys, xml.etree.ElementTree as ET
x, log, out = sys.argv[1:4]
xp = set()
for ln in open(log, errors="replace"):
    m = re.match(r"XPASS (\S+)", ln)
    if m:
        xp.add(m.group(1))
def node(cls, name):
    if not cls:                                   # a whole-file entry (collection error or module-level skip)
        f = name.replace(".", "/") + ".py"
        return f if os.path.isfile(f) else name
    parts = cls.split(".")
    for k in range(len(parts), 0, -1):
        f = "/".join(parts[:k]) + ".py"
        if os.path.isfile(f):
            return "::".join([f, *parts[k:], name])
    return cls + "::" + name
rows = []
for tc in ET.parse(x).iter("testcase"):
    nid = node(tc.get("classname", ""), tc.get("name", ""))
    kids = [c for c in tc if c.tag in ("failure", "error", "skipped")]
    k = kids[0] if kids else None
    if k is None:
        o = "xpassed" if nid in xp else "passed"
    elif k.tag == "failure":
        o = "failed"
    elif k.tag == "error":
        o = "error"
    elif k.get("type") == "pytest.xfail":
        o = "xfailed"
    elif k.get("message") == "xfail-marked test passes unexpectedly":
        o = "failed"
    else:
        o = "skipped"
    rows.append(f"{nid}\t{o}\t{tc.get('time', '')}")
with open(out, "w") as f:
    f.write("\n".join(rows) + ("\n" if rows else ""))
PYEOF
}

record() {    # record NAME LOG RC PROCESS_SECONDS WAIT_SECONDS -> one results line (pytest's summary line decides)
  local f=$1 log=$2 rc=$3 dt=$4 wt=$5 sum n p fl e k xf xp st ps
  sum=$(grep -aE '^(=+ )?(no tests ran|[0-9]+ (passed|failed|errors?|skipped|deselected|xfailed|xpassed|warnings?)).* in [0-9.]+s' "$log" | tail -1)
  n() { echo "$sum" | grep -oE "[0-9]+ $1" | head -1 | grep -oE '^[0-9]+' || echo 0; }
  p=$(n passed); fl=$(n failed); e=$(n 'errors?'); k=$(n skipped); xf=$(n xfailed); xp=$(n xpassed)
  ps=$(echo "$sum" | grep -oE ' in [0-9.]+s' | tail -1 | grep -oE '[0-9.]+'); [ -n "$ps" ] || ps=$dt
  if [ "$rc" = 5 ] && [ "$k" -gt 0 ]; then st=SKIPPED
  elif [ "$rc" = 5 ]; then st=EMPTY
  elif [ "$rc" = 124 ]; then st=TIMEOUT
  elif [ -z "$sum" ]; then st=NO_SUMMARY
  elif [ "$fl" -gt 0 ] || [ "$e" -gt 0 ]; then st=FAIL
  elif [ "$rc" = 0 ]; then st=PASS
  elif [ "$rc" -gt 128 ]; then st=CRASH_AT_EXIT
  else st=RC_MISMATCH; fi
  echo "$f state=$st rc=$rc passed=$p failed=$fl errors=$e skipped=$k xfailed=$xf xpassed=$xp ${ps}s wait=${wt}s | $(echo "${sum:-$(tail -1 "$log")}" | cut -c1-160)"
}

run_file() {  # run_file WORKER_INDEX FILE
  local f=$2 o rc
  o=$O/logs/$(echo "$f" | tr '/' '_').txt
  stale "$f" || return 0
  kill -0 "$MAINPID" 2>/dev/null || return 0
  run_py "$1" "$f" "$o" $(junit "$f") -rfEX $MK "$f"
  rc=$?
  kill -0 "$MAINPID" 2>/dev/null || return 0          # the runner is gone: its watchdog stopped this run; no record
  outcomes "$f" "$o"
  grep -q "^$f state=" "$O/results.txt" || record "$f" "$o" $rc "$RS" "$RW" >> "$O/results.txt"
}

worker() {    # worker INDEX LIST : take the next unclaimed file of LIST (mkdir is the atomic claim; 1.6.0's form: pgrep)
  local f
  while read -r f; do
    kill -0 "$MAINPID" 2>/dev/null || return 0
    [ -f "$f" ] || continue
    grep -q "^$f state=" "$O/results.txt" && continue
    if [ "$MODE" = legacy ]; then pgrep -f "pytest .*$f\$" >/dev/null && continue
    else mkdir "$O/claims/$(echo "$f" | tr '/' '_')" 2>/dev/null || continue; fi
    run_file "$1" "$f"
  done < "$2"
}

summarize() {
  awk '/ state=/{for(i=2;i<=NF;i++){split($i,a,"=");if(a[1]=="state")s[a[2]]++;else if(a[1]~/^(passed|failed|errors|skipped|xfailed|xpassed)$/)c[a[1]]+=a[2]
       else if(a[1]=="wait")w+=a[2]+0}
       if(match($0,/ [0-9.]+s wait=/))sec+=substr($0,RSTART+1,RLENGTH-7); else if(match($0,/ [0-9]+s \|/))sec+=substr($0,RSTART+1,RLENGTH-4)}
       END{printf "files:";for(k in s)printf " %s=%d",k,s[k];
       t=c["passed"]+c["failed"]+c["errors"]+c["skipped"]+c["xfailed"]+c["xpassed"]
       printf " | tests: passed=%d failed=%d errors=%d skipped=%d xfailed=%d xpassed=%d total=%d | test seconds %.1f (pytest), slot wait %d s\n",
       c["passed"],c["failed"],c["errors"],c["skipped"],c["xfailed"],c["xpassed"],t,sec,w}' "$O/results.txt" > "$O/summary.txt"
  cat "$O/summary.txt"
  if grep -qE ' state=(FAIL|TIMEOUT|NO_SUMMARY|RC_MISMATCH|MISSING) ' "$O/results.txt"; then return 1; fi
  if grep -q ' state=CRASH_AT_EXIT ' "$O/results.txt"; then return 3; fi
  return 0
}

T0=$(date +%s)
if [ "$MODE" = fast ]; then
  : > "$O/results.txt"; o=$O/logs/fast.txt
  stale ALL_tier0 || { echo "another runner is running fast in $O"; exit 1; }
  run_py 1 ALL_tier0 "$o" $(junit ALL_tier0) -rfEX -m tier0; rc=$?
  outcomes ALL_tier0 "$o"
  record "ALL_tier0" "$o" $rc "$RS" "$RW" >> "$O/results.txt"
  summarize; st=$?; echo "SUITE DONE fast $(date +%T) wall $(( $(date +%s) - T0 ))s" >> "$O/progress.txt"; exit $st
fi

FL=$O/files.txt; [ "$MODE" = legacy ] && FL=$O/files_legacy${REV:+_$REV}.txt
if [ ! -s "$FL" ]; then
  ALL=$(ls ajslice/tests/test_*.py ajslice/tests/blind/test_*.py 2>/dev/null | sort)   # a tree may have no blind/
  if [ "$MODE" = joints ]; then        # the listed files; one the tree lacks is recorded MISSING (never silent)
    J=""
    for j in $JOINT_FILES; do
      f=ajslice/tests/${j%.py}.py
      if [ -f "$f" ]; then J="$J$f"$'\n'
      else grep -q "^$f state=" "$O/results.txt" || echo "$f state=MISSING rc=- passed=0 failed=0 errors=0 skipped=0 xfailed=0 xpassed=0 0s wait=0s | not in this tree" >> "$O/results.txt"; fi
    done
    ALL=$(echo -n "$J" | sort)
  elif [ "$MODE" = gui ]; then         # what opens a window or takes a screenshot, read from the sources
    ALL=$(grep -lE 'PySide6|ajslice\.gui|from ajslice import [^#]*\bgui\b|screenshot' $ALL 2>/dev/null | sort)
  fi
  if [ "$MODE" = middle ] || [ "$MODE" = release ]; then   # only files with a test of the marker (+ collect errors)
    MKN=tier1; [ "$MODE" = release ] && MKN=release
    c=$O/logs/collect_$MKN.txt
    stale COLLECT_$MKN || { echo "another runner is collecting in $O"; exit 1; }
    # --verbosity=-1 (last, so it wins over the tree's addopts): one node id per line whatever -q / -v the tree sets.
    # Judged by what was collected: pytest's collection summary line or node ids; a crash at exit after them (rc >
    # 128) is noted and the run goes on; only a run that printed neither is a failed collection.
    run_py 1 COLLECT_$MKN "$c" --collect-only -m $MKN --verbosity=-1
    crc=$?
    kill -0 "$MAINPID" 2>/dev/null || exit 1
    if [ $crc -ne 0 ] && [ $crc -ne 5 ]; then
      if grep -aqE '^(=+ )?(no tests collected|[0-9]+(/[0-9]+)? tests? collected|[0-9]+ errors?)( .*)? in [0-9.]+s' "$c" \
         || grep -aq "::" "$c"; then
        [ $crc -gt 128 ] && echo "COLLECT $(date +%T) the collect step ended rc=$crc after it collected; going on: $c" >> "$O/progress.txt"
      else echo "collection failed (rc=$crc): $c"; exit 1; fi
    fi
    SEL=$( (grep -aoE '^ajslice/tests/[^:]+\.py::' "$c" | sed 's/::$//'; grep -a 'ERROR' "$c" | grep -aoE 'ajslice/tests/[^ :]+\.py') | sort -u)
    ALL=$(comm -12 <(echo "$ALL") <(echo "$SEL"))
  fi
  if [ "$MODE" != legacy ]; then       # longest first by 1.6.0's per-file seconds; a file with no timing counts as long
    ALL=$(echo "$ALL" | "$PY" -c '
import json, sys
try:
    t = {r["file"]: float(r.get("wall_s") or 0) for r in json.load(open(sys.argv[1])).get("files", [])}
except (OSError, ValueError, AttributeError, KeyError, TypeError):
    t = {}
fs = [ln.strip() for ln in sys.stdin if ln.strip()]
print("\n".join(sorted(fs, key=lambda f: (f in t, -t.get(f, 0.0), f))))' "$TIMINGS")
  fi
  LIST=$( (grep -v "^#" "$PRI"; echo "$ALL") | awk 'NF && !seen[$0]++')
  [ "$REV" = reverse ] && LIST=$(echo "$LIST" | tac)
  echo "$LIST" > "$FL"
fi
[ "$MODE" = legacy ] || { rm -rf "$O/claims"; mkdir -p "$O/claims"; }
for i in $(seq 1 "$NW"); do worker "$i" "$FL" & done
wait
echo "SUITE DONE $MODE${REV:+ ($REV)} $(date +%T) wall $(( $(date +%s) - T0 ))s" >> "$O/progress.txt"
summarize
