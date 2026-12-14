#!/usr/bin/env python3
"""Blind QA wave 4's 14 linked test models (SYNTH_qa4_*) as fixtures, with what user/process decisions predict for each run
(1.7a A6, FOLLOWUPS_v1.7a §3: "QA's 14 models become fixtures ... so the 35 runs that missed are tests").

SYNTHETIC geometry, not data. Units: mm, drawn at µm scale. The construction below is QA's `make_qa4_models.py`
(scratch/qa4, 2026-11-17) unchanged, so the STLs are byte-for-byte QA's; the manifest adds the predictions (`RUNS`,
`predicted()`), from QA's `predictions.md` (written before any run) and the decisions in `docs/v1.7/FOLLOWUPS_v1.7a.md`
(rows A, B, C, E; B-4, B-7, B-8 of the rules card). Read by `ajslice/tests/test_v17a_qa4.py`.

Usage: python fixtures/make_qa4_v17a.py [OUTDIR]   (default fixtures/synthetic_qa4: STLs + MANIFEST.json)
"""
import json
import math
import sys
from pathlib import Path

import manifold3d as M
import numpy as np
import trimesh

U = 1e-3
SEG = 64
HEADER = b"SYNTHETIC QA FIXTURE - ajslice v1.7 blind QA wave 4 - not data"


def box(x0, y0, z0, x1, y1, z1):
    return M.Manifold.cube([(x1 - x0) * U, (y1 - y0) * U, (z1 - z0) * U]).translate([x0 * U, y0 * U, z0 * U])


def cyl(x, y, z0, h, r, seg=SEG):
    return M.Manifold.cylinder(h * U, r * U, r * U, seg).translate([x * U, y * U, z0 * U])


def torus(R, r, seg=SEG):
    """A torus about the z axis, centred at the origin (µm values)."""
    return M.CrossSection.circle(r * U, 32).translate([R * U, 0]).revolve(seg)


def place(m, x, y, z):
    return m.translate([x * U, y * U, z * U])


def vertical(m):           # turn a ring about z into the x-z plane (its hole along y)
    return m.rotate([90.0, 0.0, 0.0])


def tm(m):
    mm = m.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(mm.vert_properties)[:, :3], faces=np.asarray(mm.tri_verts), process=True)


def gap_um(a, b):
    return float(a.min_gap(b, 1.0)) / U


# ---------------------------------------------------------------- the models (each returns a list of bodies)
def eye_pair(ring_R, ring_r, eye_R=110.0, eye_r=30.0):
    """Post A with a vertical eye at its side; post B with an arm to a flat ring threaded through the eye."""
    zc = 180.0
    e = 0.0                                                  # eye centre x
    eye = place(vertical(torus(eye_R, eye_r)), e, 0, zc)
    pa_x = e - eye_R - 90.0
    post_a = cyl(pa_x, 0, 0, zc + eye_R + eye_r, 70.0)
    arm_a = box(pa_x, -eye_r * 0.8, zc - 25, e - eye_R + 5, eye_r * 0.8, zc + 25)
    A = post_a + arm_a + eye
    rc = e + ring_R                                          # ring centre: its wire passes through the eye's centre
    ring = place(torus(ring_R, ring_r), rc, 0, zc)
    pb_x = rc + ring_R + 110.0
    post_b = cyl(pb_x, 0, 0, zc + 60.0, 70.0)
    arm_b = box(rc + ring_R - 5, -ring_r * 0.8, zc - ring_r * 0.8, pb_x, ring_r * 0.8, zc + ring_r * 0.8)
    B = post_b + arm_b + ring
    return [A, B]


def dovetail():
    """Block A with a blind dovetail channel tilted 37° up toward azimuth 20°; key B inside, 20 µm clear."""
    clr = 20.0
    blk = box(-200, -200, 0, 200, 200, 260)

    def dt(w_top, w_bot, hgt, length):        # dovetail prism along +x, section in y-z, wide at top (z=hgt)
        cs = M.CrossSection([[(-w_bot / 2 * U, 0), (w_bot / 2 * U, 0), (w_top / 2 * U, hgt * U),
                              (-w_top / 2 * U, hgt * U)]])
        return cs.extrude(length * U).rotate([0, 90, 0]).rotate([0, 0, 0])
    # extrude along z, then turn so the prism runs along +x: rotate y by 90 maps z→-x; fix with mirror
    chan = M.CrossSection([[(-60 * U, -50 * U), (60 * U, -50 * U), (90 * U, 50 * U), (-90 * U, 50 * U)]]).extrude(700 * U)
    key = M.CrossSection([[(-(60 - clr) * U, -(50 - clr) * U), ((60 - clr) * U, -(50 - clr) * U),
                           ((90 - clr * 1.3) * U, (50 - clr) * U), (-(90 - clr * 1.3) * U, (50 - clr) * U)]]
                         ).extrude(260 * U).translate([0, 0, 40 * U])
    # the channel runs along local +z from 0 (blind end inside the block) ; turn local z toward elev 37°, az 20°
    def orient(m):
        return m.rotate([0, 90 - 37, 0]).rotate([0, 0, 20]).translate([-60 * U, -20 * U, 110 * U])
    A = blk - orient(chan.translate([0, 0, -20 * U]))
    B = orient(key)
    # B's part sticking out of the block is trimmed at the block's top plane? keep it whole (it leaves along the axis)
    return [A, B]


def trapped():
    """Post A with a horizontal bore (Ø100) along x; dumbbell B: a Ø50 bar through it with Ø170 discs at both ends."""
    A = box(-40, -110, 0, 40, 110, 300) - M.Manifold.cylinder(200 * U, 50 * U, 50 * U, SEG).rotate([0, 90, 0]).translate([-100 * U, 0, 170 * U])
    bar = M.Manifold.cylinder(380 * U, 25 * U, 25 * U, SEG).rotate([0, 90, 0]).translate([-190 * U, 0, 170 * U])
    d1 = M.Manifold.cylinder(30 * U, 85 * U, 85 * U, SEG).rotate([0, 90, 0]).translate([-190 * U, 0, 170 * U])
    d2 = M.Manifold.cylinder(30 * U, 85 * U, 85 * U, SEG).rotate([0, 90, 0]).translate([160 * U, 0, 170 * U])
    B = bar + d1 + d2
    return [A, B]


def hook():
    """Block A with a notch (along y) in its top; B: a bar lying in the notch with end plates outside both faces —
    it lifts out upward only (hooked), 20 µm clear all round."""
    A = box(-120, -100, 0, 120, 100, 200) - box(-40, -110, 120, 40, 110, 210)
    B = box(-20, -150, 140, 20, 150, 240) + box(-70, -150, 200, 70, -120, 240) + box(-70, 120, 200, 70, 150, 240)
    return [A, B]


def fused_pair():
    """A cylinder and a box 25 µm apart, held by nothing."""
    A = cyl(-90, 0, 0, 180, 90)
    B = box(25, -70, 0, 205, 70, 140)
    return [A, B]


def three_unlike():
    """A cylinder, a triangular prism and an L block, 30 µm apart, held by nothing."""
    A = cyl(-150, 0, 0, 160, 80)
    tri = M.CrossSection([[(0, -90 * U), (150 * U, 0), (0, 90 * U)]]).extrude(120 * U)
    B = tri.translate([-40 * U, 0, 0])                         # its back edge 30 µm from A's edge (x -70)
    L = box(140, -100, 0, 200, 100, 200) + box(140, 60, 0, 300, 100, 200)
    return [A, B, L]


def pattern():
    """A 3 × 3 grid of like square pads 120 µm, 40 µm apart, 60 µm tall."""
    out = []
    for i in range(3):
        for j in range(3):
            x0, y0 = i * 160.0, j * 160.0
            out.append(box(x0, y0, 0, x0 + 120, y0 + 120, 60))
    return out


def slot_body():
    """One block 420 × 220 × 160 with a 30 µm slot from the top, 110 deep, along y."""
    return [box(0, 0, 0, 420, 220, 160) - box(195, -10, 50, 225, 230, 170)]


def ring_pair(R, r, sx=1.0):
    """Two rings through each other: A flat (hole up-down) resting on a short stand; B vertical, standing on the plate."""
    zc = R + r                                                 # B's bottom on the plate
    B = place(vertical(torus(R, r).scale([sx, 1, 1])), 0, 0, zc)
    A = place(torus(R, r).scale([sx, 1, 1]), R * sx, 0, zc)      # A's wire through B's hole
    return [A, B]


def stadium(R, S, r):
    """A stadium link in the x-y plane, centred at the origin: two half rings (bend radius R) joined by straights of
    length S, wire radius r."""
    half = M.CrossSection.circle(r * U, 32).translate([R * U, 0]).revolve(SEG // 2 * 2, 180.0)
    right = half.rotate([0, 0, -90]).translate([S / 2 * U, 0, 0])
    left = half.rotate([0, 0, 90]).translate([-S / 2 * U, 0, 0])
    st = M.Manifold.cylinder(S * U, r * U, r * U, 32).rotate([0, 90, 0]).translate([-S / 2 * U, 0, 0])
    return right + left + st.translate([0, R * U, 0]) + st.translate([0, -R * U, 0])


def chain(n, R=55.0, S=120.0, r=20.0):
    """n stadium links alternating standing (x-z plane, on the plate) / flat, each through the next's end bend."""
    out = []
    zc = R + r
    for i in range(n):
        t = stadium(R, S, r)
        m = vertical(t) if i % 2 == 0 else t
        out.append(place(m, i * (S + R), 0, zc))
    return out


def held_hooked():
    """eye_pair (held) plus C: an inverted cup over a peg on B's post, 20 µm clear (lifts off upward: hooked)."""
    A, B = eye_pair(120.0, 30.0)
    pbx = 120.0 + 120.0 + 110.0
    B = B + cyl(pbx, 0, 240, 90, 30)                          # B's post ends at 240; the peg to 330
    C = cyl(pbx, 0, 270, 100, 90) - cyl(pbx, 0, 250, 100, 50)   # cup 270..370, bore 50 from below to 350
    return [A, B, C]


def keyring_body():
    """A body with a vertical eye at its top side; a flat ring (hole 80 µm) threaded through it, above the plate."""
    blk = box(-300, -80, 0, -100, 80, 260)
    eye = place(vertical(torus(55.0, 18.0)), -30, 0, 200)
    A = blk + eye + box(-110, -14, 190, -80, 14, 210)
    ring = place(torus(60.0, 20.0), -30 + 60.0, 0, 200)
    return [A, ring]


MODELS = {
    "SYNTH_qa4_eye_pin": lambda: eye_pair(120.0, 30.0),
    "SYNTH_qa4_eye_tight": lambda: eye_pair(73.0, 30.0, eye_R=73.0, eye_r=22.0),
    "SYNTH_qa4_dovetail": dovetail,
    "SYNTH_qa4_trapped": trapped,
    "SYNTH_qa4_hook": hook,
    "SYNTH_qa4_fused_pair": fused_pair,
    "SYNTH_qa4_three_unlike": three_unlike,
    "SYNTH_qa4_pattern": pattern,
    "SYNTH_qa4_slot_body": slot_body,
    "SYNTH_qa4_rings_round": lambda: ring_pair(65.0, 22.0),
    "SYNTH_qa4_rings_oval": lambda: chain(2, R=50.0, S=80.0, r=20.0),
    "SYNTH_qa4_chain4": lambda: chain(4),
    "SYNTH_qa4_held_hooked": held_hooked,
    "SYNTH_qa4_keyring_body": keyring_body,
}


# ---------------------------------------------------------------- what the decisions predict (1.7a A6)
#: QA's three settings (QA_v1.7_wave4.md §2): the CLI flags of each
SETTINGS = {"S1": ["--preset", "300"], "S2": ["--preset", "300-LFP"],
            "S3": ["--preset", "300", "--layer", "2", "--droplet", "30", "--crit", "65"]}
#: a round pin needs a hole of 2 × (droplet + fit) as designed = 2 × (30 + 15) = 90 µm at every setting here
#: (predictions.md; droplet 30 µm, fit 15 µm = half a droplet [ASSUMED in the program until the coupon's fit row])
PIN_NEED_UM = 90.0
#: per model: what it is (predictions.md), the parts it is made of, its hole as designed at native size (the hole a
#: round pin would go in; None: none), whether that hole is vertical (a round pin goes in a vertical hole only), and
#: QA's two heights (µm: native, size 2 — QA's job list)
KINDS = {
    "eye_pin": ("articulated", 2, 180.0, True, (320.0, 144.0)),
    "eye_tight": ("articulated", 2, 86.0, True, (275.0, 316.2)),
    "dovetail": ("separate", 2, None, None, (341.7, 1196.0)),
    "trapped": ("articulated", 2, 100.0, False, (300.0, 780.0)),
    "hook": ("separate", 2, None, None, (240.0, 768.0)),
    "fused_pair": ("separate", 2, None, None, (180.0, 468.0)),
    "three_unlike": ("separate", 3, None, None, (200.0, 440.0)),
    "pattern": ("pattern", 9, None, None, (60.0, 96.0)),
    "slot_body": ("one_body", 1, None, None, (160.0, 352.0)),
    "rings_round": ("articulated", 2, 86.0, True, (174.0, 200.1)),
    "rings_oval": ("articulated", 2, 60.0, True, (140.0, 224.0)),
    "chain4": ("articulated", 4, 70.0, True, (150.0, 202.5)),
    "held_hooked": ("articulated", 3, 180.0, True, (370.0, 166.5)),
    "keyring_body": ("articulated", 2, 80.0, True, (273.0, 327.6)),
}
#: the 35 runs of QA's 86 that missed the prediction (QA_v1.7_wave4.md §2, "agree" = no), with what QA saw; the
#: repeat of rings_round S1 native has the same inputs as its first run (one test)
MISSED = {
    ("eye_tight", "S1", "n"): "Solid body: 2 STL shells for 1 body",
    ("trapped", "S1", "n"): "no design (held pair not seen as two bodies)",
    ("rings_round", "S1", "n"): "no design (held pair not seen as two bodies); the repeat run the same",
    ("chain4", "S1", "n"): "no design (held pair not seen as two bodies)",
    ("held_hooked", "S1", "n"): "Jointed: 20 STL shells for 3 bodies; Solid body 2 for 1",
    ("keyring_body", "S1", "n"): "Solid body: 2 STL shells for 1 body",
    ("trapped", "S1", "s2"): "Hollow support designs, one shell: the locked dumbbell fused to its post",
    ("rings_round", "S1", "s2"): "a pin fits (99 µm), none made, no reason",
    ("rings_oval", "S1", "s2"): "a pin fits (96 µm), none made, no reason; Solid body 8 shells",
    ("chain4", "S1", "s2"): "pins fit (94.5 µm), none made, no reason; Solid body 4 shells",
    ("keyring_body", "S1", "s2"): "a pin fits (96 µm), none made, no reason; Solid body 3 shells",
    ("trapped", "S2", "n"): "no design (held pair not seen as two bodies)",
    ("rings_round", "S2", "n"): "no design (held pair not seen as two bodies)",
    ("chain4", "S2", "n"): "no design (held pair not seen as two bodies)",
    ("held_hooked", "S2", "n"): "Jointed: 5 STL shells for 3 bodies",
    ("keyring_body", "S2", "n"): "Solid body: 2 STL shells for 1 body",
    ("eye_tight", "S2", "s2"): "timeout at 1,200 s",
    ("trapped", "S2", "s2"): "no design (held pair not seen as two bodies)",
    ("rings_round", "S2", "s2"): "a pin fits (99 µm), none made, no reason; a 27 µm slot for a 52 µm wire",
    ("rings_oval", "S2", "s2"): "a pin fits (96 µm), none made, no reason",
    ("chain4", "S2", "s2"): "pins fit (94.5 µm), none made, no reason; Solid body 3 shells",
    ("keyring_body", "S2", "s2"): "Solid body: 2 STL shells for 1 body",
    ("trapped", "S3", "n"): "no design (held pair not seen as two bodies)",
    ("rings_round", "S3", "n"): "no design (held pair not seen as two bodies)",
    ("chain4", "S3", "n"): "no design (held pair not seen as two bodies)",
    ("held_hooked", "S3", "n"): "Jointed: 5 STL shells for 3 bodies; Solid body 2 for 1",
    ("keyring_body", "S3", "n"): "Solid body: 2 STL shells for 1 body",
    ("dovetail", "S3", "s2"): "Separate parts: 4 STL shells for 2 bodies",
    ("trapped", "S3", "s2"): "no design (held pair not seen as two bodies)",
    ("rings_round", "S3", "s2"): "a pin fits (99 µm), none made, no reason",
    ("rings_oval", "S3", "s2"): "a pin fits (96 µm), none made, no reason; Solid body 4 shells",
    ("chain4", "S3", "s2"): "pins fit (94.5 µm), none made, no reason; Solid body 5 shells",
    ("held_hooked", "S3", "s2"): "Jointed: 4 STL shells for 3 bodies; Solid body 2 for 1",
    ("keyring_body", "S3", "s2"): "Solid body: 2 STL shells for 1 body",
}
MISSED_RUNS = 35            # the repeat of rings_round S1 native is the 35th


def predicted(model: str, size: str) -> dict:
    """What the decisions predict for one run (any setting: QA's predictions are the same at S1, S2, S3 here, since no
    size crosses the program's print gap). Checked by test_v17a_qa4.py on the optimizer's summary and STLs."""
    kind, parts, hole, vertical, heights = KINDS[model]
    f = 1.0 if size == "n" else heights[1] / heights[0]
    p = {"kind": kind, "parts": parts, "height_um": heights[0 if size == "n" else 1],
         "every_design": {"fail_layers": 0, "stl_shells_equal_bodies": True},          # never FAILs; row E
         "basis": []}
    if kind == "articulated":
        h = None if hole is None else round(hole * f, 1)
        pin = bool(vertical and h is not None and h >= PIN_NEED_UM)
        p.update(designs_named=["Jointed", "Solid body"],              # B: exactly Jointed and Solid body
                 all_loose_named="Loose parts",                         # row P: an all-loose Jointed is named so
                 jointed_bodies=parts,                                  # B-7: parts made = parts found
                 hole_um=h, pin=pin,
                 slotted_gap_at_least_wire_plus_fit=True)               # row B (lower bound: the wire as modelled)
        p["basis"] += ["rules card B (Jointed + Solid body), B-7 (parts made = parts found)",
                       "row P (process rule): a Jointed design whose links are all loose is named for what "
                       "it is ('Loose parts · N, no joint'); it stands in for the Jointed one",
                       "FOLLOWUPS row A (bodies counted wherever the planes fall: a design at native size)",
                       "row E (one STL shell per body)"]
        if pin:
            p["basis"].append(f"B-8 + row C: the hole takes a pin as designed ({h:g} ≥ {PIN_NEED_UM:g} µm): a pin, "
                              "or each link without one says why (and points to no design that is not offered)")
        elif vertical is False:
            p["basis"].append("the hole is a horizontal bore: no round pin; the link says what it is instead")
        if model == "held_hooked":
            p["basis"].append("the cup is only hooked (lifts off): a separate part in the Jointed design")
    elif kind == "separate":
        p.update(designs_named=["Separate parts"], jointed_bodies=None, design_bodies=parts)
        p["basis"].append("held by nothing (or only hooked): one design, Separate parts, no Solid body")
    else:
        p.update(designs_named=[], jointed_bodies=None)
        p["basis"].append("a static pattern / one body: never split, no Separate parts / Jointed / Solid body design")
    return p


def runs() -> list:
    out = []
    for model in KINDS:
        for st in SETTINGS:
            for size in ("n", "s2"):
                miss = MISSED.get((model, st, size))
                out.append({"id": f"{model}__{st}__{size}", "model": f"SYNTH_qa4_{model}", "setting": st,
                            "flags": SETTINGS[st], "size": size, "predicted": predicted(model, size),
                            "wave4": {"missed": miss is not None, "seen": miss or "agreed"}})
    return out


def main(out):
    import hashlib
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    man = {"is_synthetic": True, "note": "SYNTHETIC TEST FIXTURES for ajslice tests — not prints, not measurements",
           "generator": "fixtures/make_qa4_v17a.py", "source": "blind QA wave 4 (docs/qa/QA_v1.7_wave4.md)",
           "units": "mm (drawn at µm scale)", "pin_need_um": PIN_NEED_UM, "missed_runs": MISSED_RUNS, "files": {}}
    for name, fn in MODELS.items():
        bodies = fn()
        info = {"bodies": len(bodies), "gaps_um": {}, "volumes_um3": [], "split_counts": []}
        for i, b in enumerate(bodies):
            info["volumes_um3"].append(round(b.volume() / U ** 3))
            info["split_counts"].append(len(b.decompose()))
            for j in range(i + 1, len(bodies)):
                g = gap_um(b, bodies[j])
                info["gaps_um"][f"{i}-{j}"] = round(g, 1)

        mesh = tm(M.Manifold.compose(bodies)) if len(bodies) > 1 else tm(bodies[0])
        bb = mesh.bounds / U
        info["bounds_um"] = [[round(v, 1) for v in bb[0]], [round(v, 1) for v in bb[1]]]
        info["height_um"] = round(bb[1][2] - bb[0][2], 1)
        info["shells"] = len(mesh.split(only_watertight=False))
        info["watertight"] = bool(mesh.is_watertight)
        data = HEADER.ljust(80, b" ")[:80] + trimesh.exchange.stl.export_stl(mesh)[80:]
        (out / f"{name}.stl").write_bytes(data)
        info["sha256"] = hashlib.sha256(data).hexdigest()
        man["files"][f"{name}.stl"] = {"is_synthetic": True, **info}
        print(name, json.dumps(info))
    man["runs"] = runs()
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / "synthetic_qa4")
