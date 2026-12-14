"""Each stage's share of the slicing time (slice / classify / support / rest) on models below 1,000 layers at
preset 300, workers=1 (as the progress test). Tartnik release kit (from 1.6.0).
usage: python3 stage_shares.py <stl>:<height_um> ...   (third-party models: scratch only)"""
import sys, time, json
import trimesh
from ajslice.model import ProcessProfile
from ajslice.pipeline import slice_mesh_obj, STAGE_WEIGHTS
P = ProcessProfile.from_nozzle(300, droplet_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
out = []
for arg in sys.argv[1:]:
    f, h = arg.rsplit(":", 1)
    ev = []
    m = trimesh.load(f, force="mesh")
    t0 = time.perf_counter()
    res = slice_mesh_obj(m, P, target_height_mm=float(h) / 1000.0, progress=lambda e: ev.append((time.perf_counter(), e)), workers=1)
    t1 = time.perf_counter()
    first = {}
    for t, e in ev:
        first.setdefault(e.stage, t)
    st = list(first) + ["_end"]; first["_end"] = t1
    dur = {a: first[b] - first[a] for a, b in zip(st, st[1:])}
    tot = t1 - t0
    r = sorted(e.eta_s / (t1 - t) for t, e in ev if e.eta_s is not None and t - t0 > 0.2 * tot and t1 - t > 2.0)
    rec = dict(model=f.rsplit("/", 1)[-1], h=h, n=res.plan.n_layers, s=round(tot, 1),
               share={k: round(v / tot, 3) for k, v in dur.items() if k in STAGE_WEIGHTS},
               eta_med=round(r[len(r) // 2], 2) if r else None)
    print(json.dumps(rec), flush=True)
