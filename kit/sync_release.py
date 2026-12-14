"""Guarded sync of the desktop's tools/ajslice from one release to the next.  Tartnik release kit (from 1.6.0).

For each file the release changed (the manifest from make_manifest.py): a modified file is overwritten only when the
desktop copy still equals the old release's (or already equals the new one); a new file is written only where none
exists (or it already matches).  Anything else is a conflict: left untouched and listed.  Nothing is deleted (a file
the release removed is only listed).
usage: python3 sync_release.py <manifest.json> <source zip of the new tag> <tools/ajslice dir>
"""
import hashlib, json, sys, zipfile
from pathlib import Path

man = json.loads(Path(sys.argv[1]).read_text())
zf = zipfile.ZipFile(sys.argv[2])
root = Path(sys.argv[3])
prefix, old, new = man["prefix"], man["from"], man["to"]
done, same, conflicts, removed = [], [], [], []
for e in man["files"]:
    rel, st = e["path"], e["status"]
    dst = root / rel
    cur = hashlib.sha256(dst.read_bytes()).hexdigest() if dst.is_file() else None
    if st == "D":
        removed.append((rel, "still there" if cur else "already gone"))
        continue
    data = zf.read(prefix + rel)
    assert hashlib.sha256(data).hexdigest() == e["sha_new"], rel
    if cur == e["sha_new"]:
        same.append(rel)
        continue
    if (st == "M" and cur == e["sha_old"]) or (st == "A" and cur is None):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        done.append(rel)
    else:
        conflicts.append((rel, st, "missing" if cur is None else f"differs from {old}"))
print(f"{old} -> {new}: written {len(done)}, already current {len(same)}, conflicts {len(conflicts)}, "
      f"removed in {new} {len(removed)}")
for c in conflicts:
    print("CONFLICT", *c)
for r in removed:
    print(f"REMOVED IN {new} (not deleted here)", *r)
