"""The sync manifest between two release tags (run inside the repository): every changed path, its status (M / A / D)
and the SHA-256 of both versions.  Tartnik release kit (from 1.6.0).
usage: python3 make_manifest.py <old tag> <new tag> <out.json> <zip prefix, e.g. Tartnik_v1.7.0/>"""
import hashlib, json, subprocess, sys
old, new, out, prefix = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
rows = []
for line in subprocess.check_output(["git", "diff", "--name-status", "--no-renames", old, new], text=True).splitlines():
    st, path = line.split("\t", 1)
    def sha(ref):
        try:
            return hashlib.sha256(subprocess.check_output(["git", "show", f"{ref}:{path}"])).hexdigest()
        except subprocess.CalledProcessError:
            return None
    rows.append({"path": path, "status": st[0], "sha_old": sha(old) if st[0] != "A" else None,
                 "sha_new": sha(new) if st[0] != "D" else None})
json.dump({"from": old, "to": new, "prefix": prefix, "files": rows}, open(out, "w"), indent=1)
print(len(rows), "files:", {s: sum(r["status"] == s for r in rows) for s in "MAD"})
