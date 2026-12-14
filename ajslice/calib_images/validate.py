"""
ajslice.calib_images.validate — run the automatic measures on a set of reference images and compare them with a
hand-filled measurement sheet (python -m ajslice.calib_images.validate --help).

Everything is passed in: the image folder, the coupon .lsp, the specs JSON (the user inputs: scale-bar lengths,
anchors, which feature an image shows, colour-bar ranges), the reference sheet, optional extra reference values, and
the output folder.  Nothing about any real dataset is stored in the repository; the report goes to --out.

Acceptance (the v1.1 brief, [ASSUMED] limits): widths, diameters, openings, lengths ±5 µm or ±10 % (the larger);
angles ±2°; heights ±15 %; yes / no must agree.  Reported per measure: n, bias (mean auto − reference), max |error|,
how many within the limit, and every reference value the automatic pass could not see.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Optional

#: acceptance class per (group, measure) of the sheet — and for the extra measures
KIND = {("line", "width"): "width", ("wall", "width"): "width", ("gap", "width"): "width",
        ("pillar", "diameter"): "width", ("wall", "height"): "height", ("pillar", "height"): "height",
        ("pad", "thickness"): "height", ("gap", "open"): "yesno", ("angle", "stands"): "yesno",
        ("angle", "lean"): "angle", ("pitch", "dense"): "yesno", ("pitch", "gap"): "width"}
EXTRA_KIND = {"length": "width", "footprint": "width", "pad_diameter": "width", "opening": "width", "fwhm": "width",
              "turn_gap": "width", "total_width": "width", "height": "height", "line_width": "width"}


def _num(v) -> Optional[float]:
    try:
        s = str(v).strip()
        return float(s) if s else None
    except (TypeError, ValueError):
        return None


def _yes(v) -> Optional[bool]:
    s = str(v or "").strip().lower()
    return True if s in ("yes", "y", "true", "1") else (False if s in ("no", "n", "false", "0") else None)


def within(kind: str, auto, ref) -> tuple:
    """(error, ok) for one comparison; ref may be a [lo, hi] range (error 0 inside)."""
    if kind == "yesno":
        return (0.0 if auto == ref else 1.0), auto == ref
    if isinstance(ref, (list, tuple)):
        lo, hi = float(ref[0]), float(ref[1])
        err = 0.0 if lo <= auto <= hi else (auto - hi if auto > hi else auto - lo)
        mid = 0.5 * (lo + hi)
    else:
        err, mid = float(auto) - float(ref), float(ref)
    if kind == "angle":
        return err, abs(err) <= 2.0
    if kind == "height":
        return err, abs(err) <= 0.15 * abs(mid)
    return err, abs(err) <= max(5.0, 0.10 * abs(mid))


def compare(auto_rows: list, ref_rows: list, extras: Optional[list] = None, results=None) -> dict:
    """Comparisons per measure → {"rows": [...], "table": {measure: {n, bias, max_abs, within, n_ref, not_seen}}}."""
    auto = {(r["feature_id"], r["measure"]): r for r in auto_rows}
    out = []
    for r in ref_rows:
        key = (r["feature_id"].strip(), r["measure"].strip())
        g = r.get("group", "").strip()
        kind = KIND.get((g, key[1]))
        if kind is None:
            continue
        refv = _yes(r["measured"]) if kind == "yesno" else _num(r["measured"])
        if refv is None:
            continue
        a = auto.get(key)
        av = None
        if a is not None:
            av = _yes(a["measured"]) if kind == "yesno" else _num(a["measured"])
        rec = {"feature_id": key[0], "group": g, "measure": key[1], "kind": kind, "reference": refv,
               "auto": av, "source": "reference sheet",
               "auto_note": (a or {}).get("notes", "")[:300] if a else "no automatic row",
               "auto_confidence": (a or {}).get("confidence", ""), "accepted": (a or {}).get("accepted", "")}
        if av is None and a is not None and a.get("auto_value"):
            rec["auto_not_accepted"] = a.get("auto_value")
        if av is not None:
            rec["error"], rec["ok"] = within(kind, av, refv)
        out.append(rec)
    for e in extras or []:
        kind = e.get("kind") or EXTRA_KIND.get(e["measure"], "width")
        a = None if e.get("image") else auto.get((e["feature_id"], e["measure"]))
        av = _num(a["measured"]) if a else None
        alt_key = e.get("from_alternate")
        if av is None and alt_key and results is not None:
            av = _alternate(results, e["feature_id"], alt_key[0], alt_key[1], e.get("image"))
        if av is None and e.get("image") and results is not None:
            av = _alternate(results, e["feature_id"], e["measure"], None, e["image"])
        rec = {"feature_id": e["feature_id"], "group": e.get("group", ""), "measure": e["measure"], "kind": kind,
               "reference": e["value"], "auto": av, "source": e.get("source", "extra"),
               "auto_note": (a or {}).get("notes", "")[:300] if a else ""}
        if av is not None:
            rec["error"], rec["ok"] = within(kind, av, e["value"])
        out.append(rec)
    table: dict = {}
    for r in out:
        k = f"{r['group']} {r['measure']}" + ("" if r["source"] == "reference sheet" else " [review / CSV notes]")
        t = table.setdefault(k, {"kind": r["kind"], "n_ref": 0, "n": 0, "errors": [], "within": 0, "not_seen": []})
        t["n_ref"] += 1
        if r.get("auto") is None:
            t["not_seen"].append(r["feature_id"])
            continue
        t["n"] += 1
        t["errors"].append(r["error"])
        t["within"] += 1 if r["ok"] else 0
    for k, t in table.items():
        es = t.pop("errors")
        if t["kind"] == "yesno":
            t["bias"], t["max_abs"] = None, None
            t["agree"] = t["within"]
        else:
            t["bias"] = round(sum(es) / len(es), 2) if es else None
            t["max_abs"] = round(max(abs(x) for x in es), 2) if es else None
        t["met"] = (t["n"] > 0 and t["within"] == t["n"])
    return {"rows": out, "table": table}


def _alternate(results, fid, measure, key, image=None):
    for res in results or []:
        if image and not (res.image.name == image or res.image.name.startswith(str(image))):
            continue
        for m in res.measurements:
            if m.feature_id == fid and m.measure == measure:
                v = m.alternates.get(key) if key else m.value
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    return float(v)
    return None


def _fit_lines(path) -> dict:
    from ..calibration import fit
    res = fit(Path(path))
    return {"line_width_um": res.line_width_um, "wall_width_um": res.wall_width_um,
            "width_by_layers": res.width_by_layers, "pillar_um_per_drop": res.pillar_rate.per_layer_um,
            "wall_um_per_layer": res.wall_rate.per_layer_um, "pad_um_per_layer": res.pad_rate.per_layer_um,
            "pillar_diameter_um": res.pillar_diameter_um, "clearance_um": res.clearance_um,
            "critical_angle_deg": res.critical_angle_deg, "critical_angle_basis": res.critical_angle_basis,
            "max_lean_step_um": res.max_lean_step_um, "notes": res.notes}


def report_md(cmp: dict, fit_auto: dict, fit_ref: dict, meta: dict) -> str:
    L = ["# calibrate-images validation (ours)", "",
         f"- images: {meta['n_images']} measured of {meta['n_folder']} in the folder; feature map: {meta['feature_map']}",
         f"- reference: {meta['reference']}", f"- specs (user inputs): {meta['specs']}",
         "- acceptance [ASSUMED]: widths / diameters / openings / lengths ±5 µm or ±10 %; angles ±2°; heights ±15 %; "
         "yes/no agree", "", "## Per measure", "",
         "| measure | kind | n auto / n ref | bias | max abs err | within | met | not seen by the automatic pass |",
         "|---|---|---|---|---|---|---|---|"]
    for k, t in sorted(cmp["table"].items()):
        L.append(f"| {k} | {t['kind']} | {t['n']} / {t['n_ref']} | {'' if t['bias'] is None else t['bias']} | "
                 f"{'' if t['max_abs'] is None else t['max_abs']} | {t['within']}/{t['n']} | "
                 f"{'yes' if t['met'] else ('—' if not t['n'] else 'NO')} | {', '.join(t['not_seen'])} |")
    L += ["", "## Every comparison", "", "| feature | measure | reference | auto (ours) | error | ok | source | note |",
          "|---|---|---|---|---|---|---|---|"]
    for r in cmp["rows"]:
        note = r.get("auto_note", "").replace("|", "/")[:160]
        if r.get("auto") is None and r.get("auto_not_accepted"):
            note = f"auto {r['auto_not_accepted']} NOT ACCEPTED; " + note
        L.append(f"| {r['feature_id']} | {r['measure']} | {r['reference']} | {'' if r.get('auto') is None else r['auto']} | "
                 f"{'' if r.get('error') is None else round(r['error'], 2)} | "
                 f"{'' if r.get('ok') is None else ('yes' if r['ok'] else 'NO')} | {r['source']} | {note} |")
    L += ["", "## calibrate-fit on both sheets", "", "| fitted value | from the automatic sheet | from the reference sheet |",
          "|---|---|---|"]
    for k in fit_ref:
        if k == "notes":
            continue
        L.append(f"| {k} | {fit_auto.get(k)} | {fit_ref.get(k)} |")
    L += ["", f"notes (automatic sheet): {'; '.join(fit_auto.get('notes', [])) or '—'}"]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ajslice.calib_images.validate", description=__doc__.split("\n\n")[0])
    ap.add_argument("--images", required=True, help="folder with the reference images (read only)")
    ap.add_argument("--lsp", required=True, help="the coupon .lsp (or 'auto')")
    ap.add_argument("--specs", required=True, help="specs JSON: one entry per image file name / stem")
    ap.add_argument("--reference", required=True, help="the hand-filled measurement sheet (CSV)")
    ap.add_argument("--extras", help="optional JSON list of extra reference values {feature_id, measure, value, ...}")
    ap.add_argument("--out", required=True, help="output folder (never the raw folder)")
    ap.add_argument("--classify", action="store_true", help="also write the proposed image → feature mapping")
    ap.add_argument("--visual", help="optional JSON {file stem: {view, features, note}} — a human reading to compare")
    ap.add_argument("--meta-arrays", help="comma-separated file stems a dataset note lists as angle-array images")
    a = ap.parse_args(argv)
    from . import calibrate_images, classify_images, load_feature_map
    imgdir, out = Path(a.images), Path(a.out)
    if out.resolve() == imgdir.resolve() or imgdir.resolve() in out.resolve().parents:
        print("error: --out must not be inside the image folder (raw data is read only)", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    fm = load_feature_map(a.lsp)
    specs = json.loads(Path(a.specs).read_text(encoding="utf-8"))
    files = []
    for name in list(specs):
        if name.startswith("_"):
            continue
        hits = [p for p in imgdir.iterdir() if p.name == name or p.stem == name or p.stem.startswith(name)]
        if hits:
            files.append(hits[0])
            if hits[0].name != name:
                specs[hits[0].name] = specs[name]
    res = calibrate_images(files, fm, specs, out / "run", scale_mode="auto", overwrite=True)
    with open(res["csv"], encoding="utf-8") as fh:
        auto_rows = list(csv.DictReader(fh))
    with open(a.reference, encoding="utf-8-sig") as fh:
        ref_rows = list(csv.DictReader(fh))
    extras = json.loads(Path(a.extras).read_text(encoding="utf-8")) if a.extras else []
    cmp = compare(auto_rows, ref_rows, extras, res["results"])
    fit_auto, fit_ref = _fit_lines(res["csv"]), _fit_lines(a.reference)
    n_folder = sum(1 for p in imgdir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff"))
    meta = {"n_images": len(files), "n_folder": n_folder, "feature_map": fm.source, "reference": Path(a.reference).name,
            "specs": Path(a.specs).name}
    (out / "validation_report.md").write_text(report_md(cmp, fit_auto, fit_ref, meta), encoding="utf-8")
    (out / "validation.json").write_text(json.dumps({"meta": meta, "table": cmp["table"], "rows": cmp["rows"],
                                                     "fit_auto": fit_auto, "fit_reference": fit_ref}, indent=1,
                                                    default=str, ensure_ascii=False), encoding="utf-8")
    if a.classify:
        cls = classify_images(imgdir, fm)
        visual = json.loads(Path(a.visual).read_text(encoding="utf-8")) if a.visual else {}
        arrays = set((a.meta_arrays or "").split(",")) - {""}
        rows = []
        for c in cls:
            stem = Path(c.file).stem
            d = c.as_dict()
            key = next((k for k in visual if stem.startswith(k)), None)
            v = visual.get(key, {}) if key else {}
            d["meta_note"] = "dataset note: angle-array image" if any(stem.startswith(x) for x in arrays) else ""
            d["visual_view"], d["visual_features"], d["visual_note"] = v.get("view", ""), v.get("features", []), v.get("note", "")
            used = specs.get(c.file) or {}
            d["used_in_validation_as"] = used.get("features") or ("auto" if used else "")
            agree = None
            if v:                                         # strict: the same view and exactly the same features
                agree = v.get("view") == c.view and set(v.get("features") or []) == set(c.features)
                d["classifier_view_agrees"] = v.get("view") == c.view
            d["classifier_agrees_with_visual"] = agree
            rows.append(d)
        (out / "proposed_image_mapping.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
        with open(out / "proposed_image_mapping.csv", "w", newline="", encoding="utf-8") as fh:
            cols = ["file", "view", "rows", "features", "confidence", "visual_view", "visual_features",
                    "classifier_agrees_with_visual", "classifier_view_agrees", "meta_note", "used_in_validation_as", "reason", "visual_note",
                    "alternatives", "scale_bar_px", "sha256"]
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for d in rows:
                w.writerow({k: (";".join(map(str, d[k])) if isinstance(d.get(k), list) else d.get(k, "")) for k in cols})
    print(f"wrote {out / 'validation_report.md'}, {res['csv']}, {len(res['overlays'])} overlays")
    for k, t in sorted(cmp["table"].items()):
        print(f"  {k:40s} n {t['n']}/{t['n_ref']}  bias {t['bias']}  max {t['max_abs']}  within {t['within']}/{t['n']}"
              f"  {'MET' if t['met'] else ('-' if not t['n'] else 'NOT MET')}  not seen: {','.join(t['not_seen'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
