#!/bin/bash
# The regression gate: the optimizer's offered designs for each model with one tree (gate_opt.py), resumable.
#   usage: gate.sh TREE TAG MODELS_LIST OUTDIR [intent]
#   MODELS_LIST: one "path/to/model.stl:height_um" per line.  Third-party models: outputs stay in scratch (E-1).
#   Compare two trees by running the gate for each TAG and reading OUTDIR/summary_<TAG>.txt and the JSON files.
LOCKDIR=${LOCKDIR:-${TMPDIR:-/tmp}}; TAG=$2; INTENT=${5:-preserve}; K=$(cd "$(dirname "$0")" && pwd)
T=$(cd "$1" && pwd); L=$(realpath "$3"); mkdir -p "$4"; O=$(cd "$4" && pwd)
while IFS= read -r pair; do
  [ -z "$pair" ] && continue; case "$pair" in \#*) continue;; esac
  f=${pair%%:*}; h=${pair##*:}; b=$(basename "${f%.*}"); o=$O/${TAG}_${b}_$h.json
  [ -s $o ] && continue
  flock $LOCKDIR/heavy.lock nice -n 10 timeout 5400 python3 -I $K/gate_opt.py $T "$f" $h $INTENT $o > $O/${TAG}_${b}_$h.log 2>&1
  echo "$TAG $b $h rc=$? $(tail -1 $O/${TAG}_${b}_$h.log | cut -c1-300)" >> $O/summary_$TAG.txt
done < $L
echo "GATE $TAG DONE $(date +%T)" >> $O/summary_$TAG.txt
