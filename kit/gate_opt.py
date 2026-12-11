"""1.5-regression gate (coordinator, 2026-11-11; maintainer 14:08 "nothing about what ive specified should revert
functionality of 1.5"): the designs the optimizer offers for one model with one tree (1.5.0 or 1.6), preset 300
(30 µm drop, 2 µm layers, 40°).  Version-agnostic.  Third-party models: outputs stay in scratch.
Usage: python3 -I gate_opt.py <tree> <stl> <height_um> <intent> <out.json>"""
import json, logging, sys, time, warnings
warnings.filterwarnings("ignore")
tree, stl, h, intent, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5]
sys.path.insert(0, tree)
notes = []


class Grab(logging.Handler):
    def emit(self, rec):
        if rec.name.startswith("ajslice.optimize"):
            notes.append(rec.getMessage()[:300])


logging.basicConfig(level=logging.WARNING)
lg = logging.getLogger("ajslice.optimize"); lg.setLevel(logging.INFO); lg.addHandler(Grab())
import trimesh, ajslice
from ajslice.model import ProcessProfile
from ajslice.optimize import candidates as C
P = ProcessProfile.from_nozzle(300, droplet_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
t0 = time.time()
res = C.optimize(trimesh.load(stl, force="mesh"), P, intent=intent, target_height_mm=h / 1000.0)
rows = []
for c in res:
    m = c.metrics
    rows.append({"name": c.name, "ops": [r.op for r in c.ops], "fail": int(m.fail_layers), "warn": int(m.warn_layers),
                 "ratio": round(float(m.volume_ratio), 3), "iou": round(float(m.volume_iou), 3),
                 "layers": len(c.stack.sections)})
rec = {"version": ajslice.__version__, "model": stl.rsplit("/", 1)[-1], "height_um": h, "intent": intent,
       "seconds": round(time.time() - t0, 1), "offered": rows, "run_notes": [str(x)[:400] for x in (getattr(res, "notes", None) or [])][:25],
       "notes": [n for n in notes if any(w in n.lower() for w in ("fail", "no design", "nothing", "gave", "skip",
                                                                   "refus", "drop", "lost", "time"))][-40:]}
json.dump(rec, open(out, "w"), indent=1)
print(json.dumps({k: rec[k] for k in ("version", "model", "seconds")}), [(r["name"], r["fail"]) for r in rows])
