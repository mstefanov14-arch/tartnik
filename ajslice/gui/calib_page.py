"""
ajslice.gui.calib_page — *Calibrate from images…*: the measurement sheet filled from photos of a printed coupon
(v1.1 Phase 2, `ajslice.calib_images`, docs/CALIBRATION_IMAGES.md; docs/GUI.md).

Calibration from photos. The flow:

1. pick the images and the coupon design (today's coupon, the joint coupon, or the printed `.lsp` / a feature map);
2. per image, say which image it is — its view, coupon rows and features. The classifier's reading
   (`classify_image`) is only a PROPOSAL until the user confirms or changes it (the user says which image
   shows which feature); every change is kept in the provenance;
3. set the scale: auto, two clicks on the scale bar + the label the user types (no OCR), the pitch of known features, or the
   file's metadata;
4. place 2–3 anchors (click a design point, then the image), or none on a top view with a scale (auto registration);
5. Measure (`analyze_image`, in the background): the overlays on the image and a review table — value, confidence,
   method. Below confidence 0.5 a value is shown but unticked;
6. tick / untick or type a value (`Measurement.accepted` / `edited_value`);
7. Write the sheet… → `measurements.csv`, `overlays/*.png`, `provenance.json` (`write_outputs`) in a folder the user picks —
   never the image folder or one inside it (refused, as the CLI refuses it); then *Fit this sheet* runs the existing
   `calibration.fit` (what `ajslice calibrate-fit` runs) on that CSV.

Heights from a Keyence screenshot are read against the substrate ring right around each feature, levelled by a local
plane (measuring from the substrate with the colour map is more accurate: the spacer printed on is not perfectly
flat, and the Keyence often maps the height wrongly): the ring is drawn
on the overlay and each height is labelled "from the local substrate (colour map)". There is no absolute-z option.

v1.2: the page opens on ONE simple flow for ONE whole-coupon Keyence colour-map image —
*Load coupon image* → type the colour bar's two labels → *Measure* → a table (value, confidence, a thumbnail of
where it was read) → *Use these values* (the sheet is written and the existing fit runs → the measured preset).
`ajslice.calib_images.calibrate_one_image` does the work (docs/CALIBRATION_IMAGES.md §8): one image at ≤ 5 µm per
pixel is enough; an exported CSV / Excel height grid, when there is one, replaces the colour reading. The multi-image
page of v1.1 is unchanged and one click away: *Advanced: several images* (adding images from the list switches to it).

1.9: an image of the several-images flow can be a TILT VIEW (seen from above at a tilt): its points come from a picks
file or from three base anchors placed on the image (the bases and tips are then found and left unticked), and every
column's rise and lean is measured with its spread, the projection solved from the design's grid (`calib_extra`,
`calib_images.tilt`).  A HEIGHT EXPORT can be measured on its own, in both flows, with the file's own sample pitch (or
the pitch typed when the file has none — nothing is measured until then).  A print against its design is compared on
its own page (`compare_page`).

Raw images are read in place and never modified or re-saved (their SHA-256 is in the provenance). Every value is (ours).
"""
from __future__ import annotations

import datetime as _dt
import html
import importlib
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QFrame, QHBoxLayout, QHeaderView, QLineEdit,
                               QListWidget, QListWidgetItem, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from . import calib_extra as CX
from . import tokens as T
from .calib_more import TILT_COLS, CalibMoreMixin, export_preview, probe_only
from .sheets import Sheet
from .widgets import (Banner, Button, CollapsibleSection, NumberField, ParamRow, SegmentedControl, StatusLine,
                      TagLabel, clear_layout, label, overline, set_line, set_prop)

log = logging.getLogger("ajslice.gui")
SP = T.SPACE

#: the label every height read from a Keyence colour map carries
HEIGHT_BASIS = "from the local substrate (colour map)"
#: measures that are heights (a pad's thickness is one too)
HEIGHT_KINDS = ("height", "thickness")
#: the ring's colour on the overlay (not a status colour; teal reads on the Keyence blue → orange map)
RING_COLOUR = "#00E5C0"
#: the user's marks (scale-bar clicks, anchors) on the canvas
MARK_COLOUR = "#FF4F7B"
VIEW_ITEMS = [("top", "Top view (optical / SEM)"), ("side", "Side view"),
              ("height_map", "Height map (Keyence)"), ("tilt", "Tilt view"), ("overview", "Overview — not measured"),
              ("unknown", "Unknown — not measured")]
#: v1.3 fix round (2026-11-07): the combo's items are short (the box's width); their whole names are the tooltips
VIEW_TIPS = {"height_map": "Height map (Keyence colour map)",
             "tilt": "Tilt view: seen from above at a tilt; heights and leans from the design's grid"}
#: a view kind in words (the classifier's suggestion line)
VIEW_WORDS = {"top": "top view", "side": "side view", "height_map": "height map", "overview": "overview",
              "unknown": "unknown view", "tilt": "tilt view", CX.EXPORT_VIEW: "height data"}
#: the views Measure works on (an image's, and a height export's)
MEASURED_VIEWS = ("top", "side", "height_map", "tilt", CX.EXPORT_VIEW)
DESIGN_ITEMS = [("auto", "Today's coupon (calibration.coupon)"), ("auto2", "Today's coupon, revision 2"),
                ("joint", "Joint coupon"), ("file", "The printed coupon file (.lsp / .json)…")]
SCALE_ITEMS = [("auto", "Auto", None, "Metadata, else the pitch you give, else the registration's fit to ≥ 3 "
                                      "features, else the scale bar (docs/CALIBRATION_IMAGES.md §3)"),
               ("bar", "Scale bar", None, "Two clicks on the bar's ends and the label you type (no OCR). When ≥ 3 "
                                          "features register, their design pitch is used and the bar is the "
                                          "cross-check"),
               ("pitch", "Pitch", None, "The known centre-to-centre spacing of features in the image"),
               ("meta", "Metadata", None, "The pixel size stored in the file (SEM TIFF)")]


#: the file dialog's filter (the formats calib_images.load_image reads)
IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)"
#: the simple flow's intro: one caption line (at most 100 characters), the whole of it in the tooltip
ONE_INTRO = "One image of the whole coupon is enough: the Keyence colour map, 5 µm per pixel or finer."
ONE_INTRO_TIP = ("One image of the whole printed coupon is enough: the Keyence colour map, at 5 µm per pixel or finer "
                 "(a stitched image is fine). Heights come from its colour bar, widths, gaps and pads from the picture.")


def calib_module():
    """`ajslice.calib_images`, or None in a build without it (the page then says so)."""
    try:
        return importlib.import_module("ajslice.calib_images")
    except ModuleNotFoundError:
        return None


# --------------------------------------------------------------------------- #
# Qt-free: one image and what the user said about it
# --------------------------------------------------------------------------- #
@dataclass
class ImageEntry:
    """One image on the page: the file (read-only), the classifier's proposal, the user's assignment and inputs, the
    result, the review edits and every correction (for the provenance)."""
    path: Path
    image: Any                                   # calib_images.Image (pixels read-only)
    proposal: Any = None                         # calib_images.ImageClass, or None
    view: str = "unknown"
    rows: list = field(default_factory=list)
    features: list = field(default_factory=list)
    confirmed: dict = field(default_factory=lambda: {"view": False, "rows": False, "features": False})
    corrections: list = field(default_factory=list)
    scale_mode: str = "auto"
    bar: dict = field(default_factory=dict)      # {"p0": [x, y], "p1": [x, y], "length_um": 250, "how": …}
    pitch: dict = field(default_factory=dict)    # {"features": [ids], "pitch_um": 250}
    anchors: list = field(default_factory=list)  # [{"img": [x, y] | "auto", "design": "L1:start", "label": …}]
    z_range: Optional[tuple] = None              # the colour bar's typed bottom / top labels (µm)
    tilt_deg: Optional[float] = None
    result: Any = None                           # calib_images.ImageResult
    rings: list = field(default_factory=list)    # [calib_images.Overlay] — the substrate rings of a height map
    edits: dict = field(default_factory=dict)    # {(feature, measure): {"accepted": …, "edited_value": …}}
    error: Optional[str] = None
    tilt: dict = field(default_factory=dict)     # a tilt view: {"picks": path, "rows_for": image name, "detect": bool}
    export: Optional[dict] = None                # a height export (not an image): what it holds, the pitch typed

    @property
    def name(self) -> str:
        return self.path.name

    def state(self) -> str:
        """"confirmed" when the view and the features (or rows) are the user's; else "proposed"."""
        c = self.confirmed
        return "confirmed" if c.get("view") and (c.get("features") or c.get("rows")) else "proposed"

    def set_assignment(self, what: str, value: Any, *, by: str = "user") -> None:
        """Set the view / rows / features; a change from the proposal is recorded (provenance), and marks it the
        user's."""
        old = getattr(self, what)
        if value == old and by != "user":
            return
        setattr(self, what, value)
        prop = None
        if self.proposal is not None:
            prop = {"view": self.proposal.view, "rows": list(self.proposal.rows),
                    "features": list(self.proposal.features)}.get(what)
        self.confirmed[what] = True
        self.corrections.append({"field": what, "proposed": prop, "was": old, "set": value, "by": by,
                                 "at": _dt.datetime.now().isoformat(timespec="seconds")})

    def confirm(self) -> None:
        """The user confirms the proposal as it stands."""
        for k in ("view", "rows", "features"):
            if not self.confirmed.get(k):
                self.confirmed[k] = True
                self.corrections.append({"field": k, "proposed": getattr(self, k), "set": getattr(self, k),
                                         "by": "user (confirmed the proposal)",
                                         "at": _dt.datetime.now().isoformat(timespec="seconds")})

    def assignment_record(self) -> dict:
        p = self.proposal
        return {"view": self.view, "rows": list(self.rows), "features": list(self.features),
                "state": self.state(), "confirmed": dict(self.confirmed),
                "proposal": p.as_dict() if p is not None and hasattr(p, "as_dict") else None,
                "corrections": list(self.corrections)}


def new_entry(path, fm) -> ImageEntry:
    """Load an image (read-only) and take the classifier's reading as the PROPOSAL."""
    ci = calib_module()
    img = ci.load_image(path)
    prop = None
    try:
        prop = ci.classify_image(img, fm)
    except Exception:                               # a proposal only: never blocks the image
        log.info("classify_image failed", exc_info=True)
    e = ImageEntry(path=Path(path), image=img, proposal=prop)
    if prop is not None:
        e.view = prop.view if prop.view in [k for k, _ in VIEW_ITEMS] else "unknown"
        e.rows = [r for r in prop.rows if r]
        ids = set(fm.ids()) if fm is not None else set()
        e.features = [f for f in prop.features if f in ids]
    return e


def features_for(e: ImageEntry, fm) -> Optional[list]:
    """The features this image is measured on: the assigned ids, else every feature of the assigned rows (an id's
    first letter is its coupon row: L1, W50, P100, D8, G75, A60, Q40x4), else None (every feature in the frame)."""
    ids = fm.ids() if fm is not None else []
    if e.features:
        return [f for f in e.features if f in ids]
    if e.rows:
        rows = {str(r)[:1].upper() for r in e.rows}
        return [f for f in ids if f[:1].upper() in rows] or None
    return None


def spec_for(e: ImageEntry, fm) -> dict:
    """The image's spec in the format (docs/CALIBRATION_IMAGES.md §3 — what the CLI's --anchors holds)."""
    spec: dict = {"view": e.view}
    sc: dict = {}
    if e.bar.get("length_um"):
        b = {"length_um": float(e.bar["length_um"])}
        if e.bar.get("p0") is not None and e.bar.get("p1") is not None:
            b.update(p0=[float(v) for v in e.bar["p0"]], p1=[float(v) for v in e.bar["p1"]])
        sc["bar"] = b
    if e.pitch.get("features") and e.pitch.get("pitch_um"):
        sc["pitch"] = {"features": list(e.pitch["features"]), "pitch_um": float(e.pitch["pitch_um"])}
    if e.scale_mode == "meta":
        sc["meta"] = True
    if sc:
        spec["scale"] = sc
    if e.anchors:
        spec["anchors"] = [{"img": a["img"] if a["img"] == "auto" else [float(v) for v in a["img"]],
                            "design": a["design"]} for a in e.anchors]
    feats = features_for(e, fm)
    if feats:
        spec["features"] = feats
    if e.view == "height_map":
        spec["height_map"] = {"z_range_um": list(e.z_range) if e.z_range else None, "colorbar_box": None}
    if e.tilt_deg is not None and e.view == "side":
        spec["tilt_deg"] = float(e.tilt_deg)
    if e.view == "tilt":
        if e.tilt.get("picks"):
            spec["picks"] = str(e.tilt["picks"])
        if e.tilt.get("rows_for"):
            spec["picks_rows_for"] = str(e.tilt["rows_for"])
        if e.tilt.get("detect"):
            spec["detect"] = True
    if e.view == CX.EXPORT_VIEW and e.export:
        spec["height_data"] = {"file": e.export.get("file"), "pitch_um": e.export.get("pitch_um"),
                               "pitch_typed_um": e.export.get("pitch_typed_um")}
    return spec


def load_design(ci, source: Any, profile: Any = None):
    """The page's design: `load_feature_map` (today's coupon, the joint coupon, a coupon's .lsp, a feature map); any
    other .lsp the program wrote gives its drop columns (`calib_images.tilt.pillar_columns_map`: measured on tilt
    views)."""
    try:
        return ci.load_feature_map(source, profile)
    except ValueError as exc:
        q = Path(str(source))
        if q.suffix.lower() != ".lsp" or not q.is_file():
            raise
        from ..calib_images.tilt import pillar_columns_map
        try:
            return pillar_columns_map(q)
        except ValueError:
            raise exc from None


def anchor_points(fm, feature_ids: Optional[Sequence[str]], view: str) -> list[tuple[str, str]]:
    """[(spec design point, plain label)] the user can anchor on: each feature's reference point, a trace's start /
    end, a disc's centre; on a side view the bases (z = 0)."""
    out = []
    if fm is None:
        return out
    want = set(feature_ids) if feature_ids else None
    for f in fm.features:
        if want is not None and f.id not in want:
            continue
        if view in ("side", "tilt"):
            out.append((f"{f.id}:base", f"{f.id} — its base (on the substrate)"))
            continue
        if f.paths_mm:
            out.append((f"{f.id}:start", f"{f.id} — start of the trace"))
            out.append((f"{f.id}:end", f"{f.id} — end of the trace"))
        out.append((f"{f.id}:centre" if f.paths_mm else f.id, f"{f.id} — centre"))
    return out


def apply_edits(e: ImageEntry) -> None:
    """Re-apply the user's review edits after a (re-)measure."""
    if e.result is None:
        return
    for m in e.result.measurements:
        ed = e.edits.get((m.feature_id, m.measure))
        if ed:
            m.accepted = ed.get("accepted", m.accepted)
            m.edited_value = ed.get("edited_value", m.edited_value)


def substrate_ring(img, reg, f, hm) -> Optional[Any]:
    """The substrate ring a height-map measure levels against, as an Overlay (its two outlines): the same footprint
    and ring masks `calib_images.measure_more.measure_height_map` builds (the dark deposit at the registered position;
    ring = dilate(fp, max(6, 0.6 r)) − dilate(fp, max(3, 0.25 r))). V's measure draws only the footprint box, so the
    page recomputes the ring with V's own helpers; None when they are not there (the overlay then says so)."""
    ci = calib_module()
    try:
        from scipy import ndimage as ndi
        from skimage import measure as skm
        from ajslice.calib_images._img import otsu
        from ajslice.calib_images.register import _local_norm, _locate, _smoothed
    except Exception:
        return None
    try:
        feat = f if hasattr(f, "id") else reg.feature_map.get(f)
        loc = _locate(img, reg, feat, 120.0, local_norm=True)
        if loc is None:
            return None
        x0, y0, x1, y1 = [int(v) for v in hm.map_box_px]
        g = _smoothed(img)
        bx0, by0, bx1, by1 = [int(round(v)) for v in loc["bbox"]]
        pad = int(max(10, 0.6 * max(bx1 - bx0, by1 - by0)))
        r0, r1, c0, c1 = max(y0, by0 - pad), min(y1 + 1, by1 + pad + 1), max(x0, bx0 - pad), min(x1 + 1, bx1 + pad + 1)
        sub = _local_norm(g[r0:r1, c0:c1])
        fp = sub < otsu(sub)
        lab, _n = ndi.label(fp)
        cyx = (int(round(loc["centre"][1])) - r0, int(round(loc["centre"][0])) - c0)
        if not (0 <= cyx[0] < fp.shape[0] and 0 <= cyx[1] < fp.shape[1]) or lab[cyx] == 0:
            ids = np.bincount(lab.ravel())
            ids[0] = 0
            k = int(np.argmax(ids))
        else:
            k = int(lab[cyx])
        fp = ndi.binary_fill_holes(lab == k)
        if fp.sum() < 20:
            return None
        eq = math.sqrt(fp.sum() / math.pi)
        ring = ndi.binary_dilation(fp, iterations=int(max(6, 0.6 * eq))) & \
            ~ndi.binary_dilation(fp, iterations=int(max(3, 0.25 * eq)))
        ov = ci.Overlay()
        for c in skm.find_contours(np.pad(ring, 1).astype(float), 0.5):
            if len(c) < 8:
                continue
            step = max(1, len(c) // 240)
            pts = [(float(x - 1 + c0), float(y - 1 + r0)) for y, x in c[::step]]
            pts.append(pts[0])
            ov.polylines.append((pts, RING_COLOUR, ""))
        ys, xs = np.nonzero(ring)
        if len(xs):
            ov.text.append(((float(xs.max() + c0) + 6, float(ys.min() + r0)), f"{feat.id}: substrate ring (z = 0)",
                            RING_COLOUR))
        return ov
    except Exception:
        log.info("substrate ring", exc_info=True)
        return None


def measure_entry(e: ImageEntry, fm) -> ImageEntry:
    """`analyze_image` of one image with its spec (worker thread); the review edits re-applied; the substrate rings of a
    height map computed."""
    ci = calib_module()
    e.error = None
    e.rings = []
    if e.view in ("tilt", CX.EXPORT_VIEW):
        return measure_more(e, fm)
    try:
        res = ci.analyze_image(e.image, fm, spec_for(e, fm), scale_mode=e.scale_mode)
    except (ValueError, KeyError) as exc:
        e.result = None
        e.error = f"{exc.__class__.__name__}: {exc}"
        return e
    e.result = res
    apply_edits(e)
    if res.height_map is not None and res.registration is not None:
        done = set()
        for m in res.measurements:
            if m.measure in HEIGHT_KINDS + ("fwhm",) and m.feature_id not in done:
                done.add(m.feature_id)
                ov = substrate_ring(e.image, res.registration, m.feature_id, res.height_map)
                if ov is not None:
                    e.rings.append(ov)
    return e


def measure_more(e: ImageEntry, fm) -> ImageEntry:
    """A tilt view (its picks of this image, the base anchors, the detection) or a height export on its own (its own
    pitch, or the one typed) — worker thread; the review edits re-applied."""
    ci = calib_module()
    try:
        if e.view == "tilt":
            res = ci.analyze_image(e.image, fm, CX.tilt_spec(e.tilt, e.image.name, e.anchors))
        else:
            ex = e.export or {}
            res = CX.measure_export(e.path, fm, probe=ex, typed_um=ex.get("pitch_typed_um"))
            e.image = res.image                      # the export drawn as an image (its mirror copy when mirrored)
    except (ValueError, KeyError, OSError) as exc:
        e.result = None
        e.error = f"{exc.__class__.__name__}: {exc}"
        return e
    e.result = res
    if e.view == "tilt" and res.tilt is None:
        e.error = "; ".join(res.notes) or "the tilt view was not solved"
    apply_edits(e)
    return e


def is_height(m) -> bool:
    return m.measure in HEIGHT_KINDS and m.view == "height_map"


def height_basis(m) -> str:
    """What a height is read against: the local substrate, from a colour map or from a height export."""
    return CX.HEIGHT_BASIS_NATIVE if getattr(m, "source", "") == "native" else HEIGHT_BASIS


def measure_text(m) -> str:
    """The review table's Measure cell: "thickness — from the local substrate (colour map)" for a colour-map height."""
    return f"{m.measure} — {height_basis(m)}" if is_height(m) else m.measure


def value_text(m) -> str:
    v = m.final_value
    if v is None:
        return "—"
    if isinstance(v, bool) or m.unit == "yes/no":
        return "yes" if v in (True, "yes") else "no"
    try:
        return f"{float(v):,.4g}"
    except (TypeError, ValueError):
        return str(v)


def parse_value(text: str, unit: str) -> Any:
    """A typed review value → the measurement's type (ValueError with a plain reason)."""
    t = (text or "").strip()
    if unit == "yes/no":
        if t.lower() in ("yes", "y", "true", "1"):
            return True
        if t.lower() in ("no", "n", "false", "0"):
            return False
        raise ValueError("type yes or no")
    try:
        v = float(t.replace(",", ""))
    except ValueError:
        raise ValueError(f"a number in {unit}") from None
    if not math.isfinite(v):
        raise ValueError(f"a number in {unit}")
    return v


def all_measurements(entries: Sequence[ImageEntry]) -> list:
    return [m for e in entries if e.result is not None for m in e.result.measurements]


def out_dir_problem(out, entries: Sequence[ImageEntry]) -> Optional[str]:
    """The output folder must not be an image folder or lie inside one (raw data is read only) — the CLI's rule."""
    o = Path(out).resolve()
    for e in entries:
        q = e.path.resolve().parent
        if o == q or q in o.parents:
            return (f"{o} is the image folder {q} or inside it — the images are raw data; choose a processed folder "
                    "beside it.")
    return None


def rows_for(entries: Sequence[ImageEntry], fm, sheet: str) -> list:
    """`review_table` of every image's measurements (+ the colour-map heights labelled in their notes)."""
    ci = calib_module()
    ms = all_measurements(entries)
    rows = ci.review_table(ms, feature_map=fm, sheet=sheet)
    hm_keys = {(m.feature_id, m.measure): height_basis(m) for m in ms if is_height(m)}
    for r in rows:
        if (r.get("feature_id"), r.get("measure")) in hm_keys:
            r["notes"] = f"{hm_keys[(r.get('feature_id'), r.get('measure'))]} | " + str(r.get("notes") or "")
    return rows


def assigned_registration(reg, fm, feature_ids: Optional[Sequence[str]]):
    """The registration with its feature map cut to the image's assigned features — the design overlay then draws
    only what the user said the image shows (V's `design_overlay` draws every feature in the frame)."""
    if reg is None or not feature_ids or getattr(reg, "feature_map", None) is None:
        return reg
    import copy
    import dataclasses
    want = set(feature_ids)
    sub = copy.copy(reg.feature_map)
    sub.features = [f for f in reg.feature_map.features if f.id in want]
    try:
        return dataclasses.replace(reg, feature_map=sub)
    except TypeError:
        r2 = copy.copy(reg)
        r2.feature_map = sub
        return r2


def overlays_of(e: ImageEntry, fm=None) -> list:
    """The Overlays drawn for an image: the design (its assigned features) through the registration, each measure's,
    the substrate rings."""
    ci = calib_module()
    res = e.result
    if res is None:
        return []
    out = []
    if res.registration is not None:
        try:
            feats = features_for(e, fm if fm is not None else res.registration.feature_map)
            out.append(ci.design_overlay(assigned_registration(res.registration, fm, feats), e.image))
        except Exception:
            log.info("design overlay", exc_info=True)
    if getattr(res, "tilt", None) is not None and fm is not None:
        from ..calib_images.tilt import tilt_overlay
        out.append(tilt_overlay(res.tilt, fm, e.image))
    out += [m.overlay for m in res.measurements]
    out += list(e.rings)
    return out


def overlay_png(e: ImageEntry, fm=None) -> bytes:
    ci = calib_module()
    res = e.result
    title = (f"{e.name} — {res.view}; {len(res.measurements)} measures; "
             + (f"{res.scale.um_per_px:.3f} µm/px ({res.scale.source})" if res.scale else "no scale")
             + (f"; heights {CX.HEIGHT_BASIS_NATIVE if res.height_map.source == 'native' else HEIGHT_BASIS}"
                if res.height_map is not None else "") + " (est.)")
    return ci.render_overlay(e.image, overlays_of(e, fm), title=title)


def provenance(entries: Sequence[ImageEntry], fm, design_label: str) -> dict:
    """V's provenance (calibrate_images) + what the page adds: each image's assignment (proposed / confirmed, every
    correction), the user's clicks (scale bar, anchors), the review edits."""
    ci = calib_module()
    try:
        from ajslice.calib_images.pipeline import _versions
        versions = _versions()
    except Exception:
        versions = {}
    imgs = []
    for e in entries:
        res = e.result
        imgs.append({"file": e.name, "path": str(e.path.resolve()), "sha256": e.image.sha256,
                     "view": res.view if res is not None else e.view,
                     "assignment": e.assignment_record(),
                     "spec": spec_for(e, fm), "scale_mode": e.scale_mode,
                     "scale": res.scale.as_dict() if res is not None and res.scale else None,
                     "registration": res.registration.as_dict() if res is not None and res.registration else None,
                     "height_map_notes": res.height_map.notes if res is not None and res.height_map else None,
                     "heights": (CX.HEIGHT_BASIS_NATIVE if res.height_map.source == "native" else HEIGHT_BASIS)
                     + " — every height is read against the substrate ring around its feature, "
                       "levelled by a local plane; never the Keyence's absolute z"
                     if res is not None and res.height_map is not None else None,
                     "tilt": res.tilt.as_dict() if res is not None and getattr(res, "tilt", None) is not None else None,
                     "height_data": dict(e.export) if e.export else None,
                     "substrate_rings_drawn": len(e.rings),
                     "notes": (res.notes if res is not None else []) + ([e.error] if e.error else []),
                     "review_edits": [{"feature_id": k[0], "measure": k[1], **v} for k, v in e.edits.items()],
                     "measurements": [{"feature_id": m.feature_id, "measure": m.measure, "value": m.value,
                                       "edited_value": m.edited_value, "unit": m.unit, "confidence": m.confidence,
                                       "accepted": m.is_accepted, "accepted_by": "review" if m.accepted is not None
                                       else "auto (confidence ≥ 0.5)", "method": m.method, "alternates": m.alternates,
                                       "notes": m.notes, "source": getattr(m, "source", ""),
                                       "flags": list(getattr(m, "flags", []))}
                                      for m in (res.measurements if res is not None else [])],
                     "scale_check": getattr(res, "scale_check", None) if res is not None else None})
    proposed = [e.name for e in entries if e.state() != "confirmed"]
    return {"what": "ajslice desktop app — Calibrate from images: automatic measurements "
                    "from images (ours), reviewed in the app",
            "created": _dt.datetime.now().isoformat(timespec="seconds"), "feature_map": fm.source,
            "design": design_label, "feature_map_notes": list(fm.notes), "accept_confidence": ci.ACCEPT_CONFIDENCE,
            "image_assignments": "the classifier's reading is a proposal until confirmed; "
                                 + (f"still proposed (not confirmed): {', '.join(proposed)}" if proposed else
                                    "every image's assignment was confirmed or set by the user"),
            "images": imgs, "versions": versions,
            "raw_data": "images were read in place and never modified (sha256 of the files as stored)"}


def write_sheet(entries: Sequence[ImageEntry], fm, out, *, design_label: str = "", overwrite: bool = False) -> dict:
    """measurements.csv + overlays/<image>_overlay.png + provenance.json in `out` (`write_outputs`). Raises
    ValueError for an image folder (or inside one), FileExistsError when the sheet exists and not overwrite."""
    ci = calib_module()
    why = out_dir_problem(out, entries)
    if why:
        raise ValueError(why)
    sheet = "joint" if fm.kind == "joint" else "coupon"
    rows = rows_for(entries, fm, sheet)
    ovs = {e.path.stem + "_overlay": overlay_png(e, fm) for e in entries if e.result is not None}
    paths = ci.write_outputs(rows, ovs, out, provenance=provenance(entries, fm, design_label), sheet=sheet,
                             overwrite=overwrite)
    tilts = [e.result for e in entries if e.result is not None and getattr(e.result, "tilt", None) is not None]
    if tilts:                                  # tilt views: the projection per image and every column's table
        from ..calib_images.tilt import write_tilt_tables
        t = write_tilt_tables(tilts, out)
        paths.update(tilt_projection=t["projection"], tilt_features=t["features"])
    paths["rows"] = rows
    return paths


def fit_csv(csv_path, kind: str = "coupon") -> tuple[list[str], Optional[str]]:
    """The existing fit on the written sheet: `calibration.fit` (what `ajslice calibrate-fit` runs), or the joint
    coupon's `fit_joint` (`gen joint-coupon --fit`). (lines, error)."""
    p = Path(csv_path)
    try:
        if kind == "joint":
            jc = importlib.import_module("ajslice.joint_coupon")
            res = jc.fit_joint(p.read_text(encoding="utf-8-sig"))
            d = dict(res if isinstance(res, dict) else vars(res))
            return [f"{k.replace('_um', '').replace('_', ' ')}: {d[k]:g} µm (measured)" if d.get(k) is not None else
                    f"{k}: not found on the sheet" for k in ("joint_min_gap_um", "joint_max_span_um",
                                                             "joint_fit_um")], None
        from ..calibration import fit
        return list(fit(p).lines()), None
    except Exception as exc:
        return [], f"{exc.__class__.__name__}: {exc}"


# --------------------------------------------------------------------------- #
# the image canvas (zoom, pan, clicks, overlays)
# --------------------------------------------------------------------------- #
class ImageCanvas(QWidget):
    """The image at its own pixels (fit, wheel zoom around the cursor, right / middle drag to pan) with the overlays;
    in a click mode (scale bar / anchor) a left click gives the image pixel."""

    clicked = Signal(float, float)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(420)
        self.setMouseTracking(True)
        self._qimg: Optional[QImage] = None
        self._size = (1, 1)
        self.overlays: list = []
        self.marks: list = []            # [("point" | "line", data, label)]
        self.mode: Optional[str] = None
        self._zoom = 1.0
        self._centre: Optional[tuple] = None
        self._drag = None
        self.theme = T.DEFAULT_THEME
        self.hint = ""
        self.empty_text = "Add images to begin"      # what an empty canvas says (each page its own)

    def set_image(self, pixels: Optional[np.ndarray]) -> None:
        if pixels is None:
            self._qimg = None
            self.update()
            return
        a = np.ascontiguousarray(np.asarray(pixels)[..., :3], dtype=np.uint8)
        h, w = a.shape[:2]
        self._qimg = QImage(a.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()   # a copy: the file stays untouched
        self._size = (w, h)
        self._zoom, self._centre = 1.0, None
        self.update()

    def set_mode(self, mode: Optional[str], hint: str = "") -> None:
        self.mode = mode
        self.hint = hint if mode else ""
        self.setCursor(Qt.CursorShape.CrossCursor if mode else Qt.CursorShape.ArrowCursor)
        self.update()

    # ---- geometry
    def _base_scale(self) -> float:
        w, h = self._size
        return min(self.width() / max(w, 1), self.height() / max(h, 1))

    def _xf(self) -> tuple[float, float, float]:
        s = self._base_scale() * self._zoom
        w, h = self._size
        cx, cy = self._centre if self._centre is not None else (w / 2.0, h / 2.0)
        return s, self.width() / 2.0 - cx * s, self.height() / 2.0 - cy * s

    def to_image(self, x: float, y: float) -> tuple[float, float]:
        s, ox, oy = self._xf()
        return (x - ox) / s, (y - oy) / s

    def to_widget(self, x: float, y: float) -> QPointF:
        s, ox, oy = self._xf()
        return QPointF(ox + x * s, oy + y * s)

    # ---- events
    def wheelEvent(self, ev) -> None:
        if self._qimg is None:
            return
        d = ev.angleDelta().y()
        if not d:
            return
        p = ev.position()
        ix, iy = self.to_image(p.x(), p.y())
        self._zoom = float(min(40.0, max(1.0, self._zoom * (1.25 if d > 0 else 0.8))))
        s, _ox, _oy = self._xf()
        self._centre = (ix - (p.x() - self.width() / 2.0) / s, iy - (p.y() - self.height() / 2.0) / s)
        self.update()
        ev.accept()

    def mousePressEvent(self, ev) -> None:
        if ev.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton) or \
                (ev.button() == Qt.MouseButton.LeftButton and not self.mode):
            self._drag = (ev.position(), self._centre or (self._size[0] / 2.0, self._size[1] / 2.0))
            return
        if ev.button() == Qt.MouseButton.LeftButton and self.mode and self._qimg is not None:
            x, y = self.to_image(ev.position().x(), ev.position().y())
            if 0 <= x < self._size[0] and 0 <= y < self._size[1]:
                self.clicked.emit(float(x), float(y))

    def mouseMoveEvent(self, ev) -> None:
        if self._drag is not None:
            p0, c0 = self._drag
            s, _ox, _oy = self._xf()
            d = ev.position() - p0
            self._centre = (c0[0] - d.x() / s, c0[1] - d.y() / s)
            self.update()

    def mouseReleaseEvent(self, ev) -> None:
        self._drag = None

    def mouseDoubleClickEvent(self, ev) -> None:
        self._zoom, self._centre = 1.0, None
        self.update()

    def set_theme(self, theme: str) -> None:
        self.theme = theme
        self.update()

    # ---- paint
    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pal = T.palette(self.theme)
        p.fillRect(self.rect(), QColor(pal["viewport_bottom"][:7]))
        if self._qimg is None:
            p.setPen(QColor(pal["text_2"][:7]))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.empty_text)
            p.end()
            return
        s, ox, oy = self._xf()
        w, h = self._size
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, s < 1.0)
        p.drawImage(QRectF(ox, oy, w * s, h * s), self._qimg)
        f = QFont(p.font())
        f.setPixelSize(12)
        p.setFont(f)
        for ov in self.overlays:
            self._draw_overlay(p, ov)
        for kind, data, lab in self.marks:
            self._draw_mark(p, kind, data, lab)
        if self.hint:
            r = QRectF(8, 8, min(self.width() - 16, 520), 24)
            p.fillRect(r, QColor(0, 0, 0, 170))
            p.setPen(QColor("#FFFFFF"))
            p.drawText(r.adjusted(8, 0, -8, 0), Qt.AlignmentFlag.AlignVCenter, self.hint)
        p.end()

    def _pen(self, colour: str, width: float = 1.6, dash: bool = False) -> QPen:
        pen = QPen(QColor(colour or "#FFEB3B"), width)
        if dash:
            pen.setStyle(Qt.PenStyle.DashLine)
        return pen

    def _draw_overlay(self, p: QPainter, ov) -> None:
        tw = self.to_widget
        for (a, b, col, lab) in getattr(ov, "lines", []):
            p.setPen(self._pen(col))
            p.drawLine(tw(*a), tw(*b))
        for (pts, col, lab) in getattr(ov, "polylines", []):
            if len(pts) < 2:
                continue
            path = QPainterPath(tw(*pts[0]))
            for q in pts[1:]:
                path.lineTo(tw(*q))
            p.setPen(self._pen(col, 2.0 if col == RING_COLOUR else 1.4, dash=col == RING_COLOUR))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
        s, _ox, _oy = self._xf()
        for (c, r, col, lab) in getattr(ov, "circles", []):
            p.setPen(self._pen(col))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(tw(*c), r * s, r * s)
        for (c, col, lab) in getattr(ov, "points", []):
            p.setPen(self._pen(col))
            p.setBrush(QBrush(QColor(col or "#FFEB3B")))
            p.drawEllipse(tw(*c), 3.0, 3.0)
        for (bx, col, lab) in getattr(ov, "boxes", []):
            a, b = tw(bx[0], bx[1]), tw(bx[2], bx[3])
            p.setPen(self._pen(col))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(a, b))
        for (xy, text, col) in getattr(ov, "text", []):
            q = tw(*xy)
            p.setPen(QColor(0, 0, 0, 200))
            p.drawText(q + QPointF(1, 1), str(text))
            p.setPen(QColor(col or "#FFEB3B"))
            p.drawText(q, str(text))

    def _draw_mark(self, p: QPainter, kind: str, data, lab: str) -> None:
        tw = self.to_widget
        p.setPen(self._pen(MARK_COLOUR, 2.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        if kind == "line":
            a, b = data
            p.drawLine(tw(*a), tw(*b))
            for q in (a, b):
                c = tw(*q)
                p.drawLine(c + QPointF(0, -7), c + QPointF(0, 7))
            q = tw((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
        else:
            q = tw(*data)
            p.drawEllipse(q, 7.0, 7.0)
            p.drawLine(q + QPointF(-11, 0), q + QPointF(11, 0))
            p.drawLine(q + QPointF(0, -11), q + QPointF(0, 11))
        if lab:
            p.setPen(QColor(0, 0, 0, 220))
            p.drawText(q + QPointF(11, -9), lab)
            p.setPen(QColor(MARK_COLOUR))
            p.drawText(q + QPointF(10, -10), lab)


# --------------------------------------------------------------------------- #
# the sheet
# --------------------------------------------------------------------------- #
COLS = ("Use", "Feature", "Measure", "Value", "Unit", "Confidence", "Method", "Image", "Source")
#: v1.2: the one-image table and its thumbnail size (px)
ONE_COLS = ("Use", "Look", "Feature", "Measure", "Value", "Confidence", "Source")
#: what a value was read from (the sheet's `source`), in words for the tables' Source column
SOURCE_WORDS = {"native": "height data", "tilt": "tilt view", "side": "side view", "screenshot": "screenshot",
                "optical": "optical", "sem": "SEM"}


def source_text(m) -> str:
    """The Source cell: where the value was read from, in words ("—" when not recorded)."""
    src = getattr(m, "source", "") or ""
    return SOURCE_WORDS.get(src, src or "—")


def is_tip_under_read(m) -> bool:
    """A height read low at a pointed tip on a screenshot: shown, unticked, left out of the fit unless ticked."""
    return "tip under-read" in (getattr(m, "flags", None) or [])
ONE_THUMB = 64
#: the height of the image list, the canvas and the per-image panel (px)
PANE_H = 470


class CalibImagesSheet(CalibMoreMixin, Sheet):
    """Calibrate from images…: images → the coupon's measurement sheet, reviewed, then the existing fit."""

    fitRequested = Signal(str, str)          # (csv path, "coupon" | "joint"): hand the sheet to Parametric › Fit
    fitDone = Signal(str, str)               # v1.1 G4: Fit this sheet succeeded (csv, kind) → a new preset version

    def __init__(self, host: QWidget, *, bg: Any = None, toast: Optional[Callable] = None,
                 pick_images: Optional[Callable[[], list]] = None, pick_folder: Optional[Callable[[], Any]] = None,
                 pick_file: Optional[Callable[[], Any]] = None, ask: Optional[Callable] = None,
                 profile: Optional[Callable[[], Any]] = None, reveal: Optional[Callable] = None,
                 theme: str = T.DEFAULT_THEME) -> None:
        super().__init__(host, "Calibrate from images", width=1520, tall=True,
                         subtitle="Photos of the printed coupon → its measurement sheet.")
        self.subtitle.setToolTip("Each value with a confidence and an overlay to review. The images are read in "
                                 "place and never changed.")
        self.bg, self.toast, self.theme = bg, toast, theme
        self._pick_images, self._pick_folder, self._pick_file = pick_images, pick_folder, pick_file
        self._ask, self._profile, self._reveal = ask, profile, reveal
        self.fm = None
        self.design_label = ""
        self.entries: list[ImageEntry] = []
        self.current: Optional[ImageEntry] = None
        self.written: Optional[dict] = None
        self._busy: set = set()
        self._filling = False
        self.ci = calib_module()
        b = self.body
        if self.ci is None:
            b.addWidget(Banner("info", "Calibration from images is not in this build — ajslice.calib_images is "
                                       "missing."))
            return
        # ---------------- design + images
        top = QHBoxLayout()
        top.setSpacing(10)
        self.design = QComboBox()
        for k, t in DESIGN_ITEMS:
            self.design.addItem(t, k)
        self.design.activated.connect(self._design_picked)
        top.addWidget(ParamRow("ci_design", "Coupon design", self.design, field_w=300,
                               help_text="Which coupon the images show: today's coupon layout, the joint coupon, or "
                                         "the .lsp you printed (an older coupon's layout differs — give its .lsp)."), 0)
        self.design_src = label("", "caption", wrap=True)
        top.addWidget(self.design_src, 1)
        self.b_add = Button("Add images…", "secondary", icon_name="image",
                            tooltip="Optical top / side views, Keyence height-map screenshots, SEM TIFFs")
        self.b_add.clicked.connect(self._add_clicked)
        top.addWidget(self.b_add, 0, Qt.AlignmentFlag.AlignTop)
        b.addLayout(top)
        # v1.2: the simple one-image flow first; the v1.1 multi-image page is the Advanced box below it
        self.mode = SegmentedControl([("one", "One coupon image", None, "One whole-coupon Keyence colour-map image: "
                                       "widths, gaps and pad sizes from the image, heights from the colour bar"),
                                      ("advanced", "Advanced: several images", None, "Any number of "
                                       "images, views, anchors, scales (also what 'Add images…' opens)")],
                                     current="one")
        self.mode.changed.connect(self.set_mode)
        b.addWidget(self.mode)
        self.one_box = self._build_one()
        b.addWidget(self.one_box)
        self.adv_box = QWidget()
        adv = QVBoxLayout(self.adv_box)
        adv.setContentsMargins(0, 0, 0, 0)
        adv.setSpacing(b.spacing())
        b.addWidget(self.adv_box)
        b = adv                                          # the rest of the build fills the Advanced box
        # ---------------- list · canvas · panel
        main = QHBoxLayout()
        main.setSpacing(12)
        left = QVBoxLayout()
        left.addWidget(overline("Images"))
        self.list = QListWidget()
        self.list.setFixedWidth(230)
        self.list.setFixedHeight(PANE_H - 24)
        self.list.currentRowChanged.connect(self._select)
        self.list.setWordWrap(True)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left.addWidget(self.list, 1)
        self._build_export_button(left)
        main.addLayout(left)
        cv = QVBoxLayout()
        self.canvas = ImageCanvas()
        self.canvas.setFixedHeight(PANE_H - 24)
        self.canvas.set_theme(theme)
        self.canvas.clicked.connect(self._canvas_clicked)
        cv.addWidget(self.canvas, 1)
        self.canvas_cap = label("Wheel to zoom, drag to pan, double-click to fit.", "caption", wrap=True)
        cv.addWidget(self.canvas_cap)
        main.addLayout(cv, 1)
        self.panel = QWidget()
        self.pl = QVBoxLayout(self.panel)
        self.pl.setContentsMargins(0, 0, 8, 0)
        self.pl.setSpacing(6)
        self._build_panel()
        self._build_more_panel()
        self.pl.addStretch(1)
        from PySide6.QtWidgets import QScrollArea
        self.panel_scroll = QScrollArea()                # its own scroll: the review stays on screen below
        self.panel_scroll.setWidgetResizable(True)
        self.panel_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.panel_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.panel_scroll.setWidget(self.panel)
        self.panel_scroll.setFixedSize(372, PANE_H)
        main.addWidget(self.panel_scroll, 0, Qt.AlignmentFlag.AlignTop)
        b.addLayout(main)
        self._build_tilt_box(b)
        # ---------------- review
        rh = QHBoxLayout()
        rh.addWidget(overline("Review"))
        self.only_this = SegmentedControl([("all", "All images", None, "Every image's measures"),
                                           ("this", "This image", None, "The selected image's measures")],
                                          current="all")
        self.only_this.changed.connect(lambda _k: self.refresh_table())
        rh.addStretch(1)
        rh.addWidget(self.only_this)
        b.addLayout(rh)
        self.review_cap = label("Ticked values go into the sheet; type a value to replace one.", "caption",
                                wrap=True)              # v1.3: one line; the rest is its tooltip
        self.review_cap.setToolTip("Ticked values go into the sheet's measured column; below confidence 0.5 a value is "
                                   "shown but unticked. Type a value to replace one (it is ticked and noted as "
                                   "edited).")
        b.addWidget(self.review_cap)
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        hh = self.table.horizontalHeader()
        for i, mode in enumerate((QHeaderView.ResizeMode.ResizeToContents,) * 6 +
                                 (QHeaderView.ResizeMode.Stretch, QHeaderView.ResizeMode.ResizeToContents,
                                  QHeaderView.ResizeMode.ResizeToContents)):
            hh.setSectionResizeMode(i, mode)
        self.table.setMinimumHeight(250)
        self.table.itemChanged.connect(self._item_changed)
        b.addWidget(self.table)
        self._row_m: list = []
        # ---------------- the outputs + the fit
        self.out_banner = Banner("info", "")
        self.out_banner.hide()
        b.addWidget(self.out_banner)
        self.fit_box = QWidget()
        fl = QVBoxLayout(self.fit_box)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.setSpacing(2)
        self.fit_head = overline("Fit (calibrate-fit)")
        fl.addWidget(self.fit_head)
        self.fit_lines = QVBoxLayout()
        fl.addLayout(self.fit_lines)
        self.fit_box.hide()
        b.addWidget(self.fit_box)
        f = self.use_footer()
        self.status = label("", "caption", wrap=True)
        f.addWidget(self.status, 1)
        self.b_measure_all = Button("Measure all", "secondary", icon_name="scan",
                                    tooltip="Measure every image with its scale, anchors and assignment")
        self.b_measure_all.clicked.connect(self.measure_all)
        f.addWidget(self.b_measure_all)
        self.b_write = Button("Write the sheet…", "primary", icon_name="save",
                              tooltip="measurements.csv + overlays + provenance.json into a folder you pick — never "
                                      "the image folder")
        self.b_write.clicked.connect(self.write_clicked)
        f.addWidget(self.b_write)
        self.b_fit = Button("Fit this sheet", "secondary", icon_name="flask-conical",
                            tooltip="Runs the existing calibrate-fit on the sheet just written")
        self.b_fit.clicked.connect(self.fit_written)
        f.addWidget(self.b_fit)
        self.b_use_fit = Button("Use in Fit a measured preset", "link",
                                tooltip="Parametric › Coupon › Fit a measured preset, with this sheet loaded — the "
                                        "preset id, ink and the preset table are there")
        self.b_use_fit.clicked.connect(self._use_fit)
        f.addWidget(self.b_use_fit)
        self.set_design("auto")
        self._refresh_panel()
        self._update_footer()
        self.set_mode("one")
        self._poll = QTimer(self)
        self._poll.setInterval(120)
        self._poll.timeout.connect(self._poll_busy)

    # ------------------------------------------------------------------ v1.2: one whole-coupon colour-map image
    def _build_one(self) -> QWidget:
        """The simple flow: Load coupon image → the colour bar's range → Measure → table → Use these values."""
        self.one_path: Optional[Path] = None
        self.one_data: Optional[Path] = None
        self.one_result: Optional[dict] = None
        self.one_error = ""
        self.one_written: Optional[dict] = None
        self._one_rows: list = []
        self._one_busy = False
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)
        intro = label(ONE_INTRO, "caption", wrap=True)          # one line (the caption rule); the rest: tooltip
        intro.setToolTip(ONE_INTRO_TIP)
        v.addWidget(intro)
        r1 = QHBoxLayout()
        r1.setSpacing(10)
        self.one_load = Button("Load coupon image…", "secondary", icon_name="image",
                               tooltip="The Keyence colour-map image of the whole coupon (read in place, never "
                                       "changed). Its scale comes from the coupon's own layout unless the file has one.")
        self.one_load.clicked.connect(self._one_load_clicked)
        r1.addWidget(self.one_load, 0)
        self.one_name = label("No image loaded.", "caption", wrap=True)
        r1.addWidget(self.one_name, 1)
        v.addLayout(r1)
        r2 = QHBoxLayout()
        r2.setSpacing(10)
        self.one_lo = NumberField(minimum=-1e4, maximum=1e5, step=1.0, decimals=2, unit="µm", optional=True,
                                  placeholder="bottom label")
        self.one_hi = NumberField(minimum=-1e4, maximum=1e5, step=1.0, decimals=2, unit="µm", optional=True,
                                  placeholder="top label")
        r2.addWidget(ParamRow("ci_one_lo", "Colour bar bottom", self.one_lo, field_w=130,
                              help_text="The colour bar's bottom label (Keyence bars start at 0.00). Typed: the "
                                        "labels are not read from the picture."), 0)
        r2.addWidget(ParamRow("ci_one_hi", "Colour bar top", self.one_hi, field_w=130,
                              help_text="The colour bar's top label, its maximum."), 0)
        self.one_data_btn = Button("Load height data…", "link",
                                   tooltip="A height export (a grid of z values, CSV or Excel). With the coupon image "
                                           "it replaces the colour reading (the colour bar's range is then not "
                                           "needed); with no image it is measured on its own, with the file's own "
                                           "scale.")
        self.one_data_btn.clicked.connect(self._one_data_clicked)
        r2.addWidget(self.one_data_btn, 0)
        self.one_data_name = label("", "caption")
        r2.addWidget(self.one_data_name, 1)
        v.addLayout(r2)
        self._build_one_export(v)
        r3 = QHBoxLayout()
        self.one_measure = Button("Measure", "primary", icon_name="scan",
                                  tooltip="Finds the coupon, its scale and rotation, then measures every feature")
        self.one_measure.clicked.connect(lambda: self.one_measure_now())
        r3.addWidget(self.one_measure, 0)
        self.one_status = label("", "caption", wrap=True)
        r3.addWidget(self.one_status, 1)
        v.addLayout(r3)
        self.one_banner = Banner("info", "")
        self.one_banner.hide()
        v.addWidget(self.one_banner)
        self.one_table = QTableWidget(0, len(ONE_COLS))
        self.one_table.setHorizontalHeaderLabels(ONE_COLS)
        self.one_table.verticalHeader().setVisible(False)
        self.one_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        from PySide6.QtCore import QSize
        self.one_table.setIconSize(QSize(ONE_THUMB, ONE_THUMB))
        self.one_table.verticalHeader().setDefaultSectionSize(ONE_THUMB + 6)
        hh = self.one_table.horizontalHeader()
        for i, mode in enumerate((QHeaderView.ResizeMode.ResizeToContents,) * 3 + (QHeaderView.ResizeMode.Stretch,) +
                                 (QHeaderView.ResizeMode.ResizeToContents,) * 3):
            hh.setSectionResizeMode(i, mode)
        self.one_table.setMinimumHeight(330)
        self.one_table.itemChanged.connect(self._one_item_changed)
        v.addWidget(self.one_table)
        self.one_low = label("", "caption", wrap=True)
        v.addWidget(self.one_low)
        r4 = QHBoxLayout()
        self.one_fit_lines = QVBoxLayout()
        r4.addLayout(self.one_fit_lines, 1)
        self.one_use = Button("Use these values", "primary", icon_name="save",
                              tooltip="Writes measurements.csv + overlay + provenance.json into a folder you pick "
                                      "(never the image's folder), then runs the existing fit: the measured preset")
        self.one_use.clicked.connect(self._one_use_clicked)
        r4.addWidget(self.one_use, 0, Qt.AlignmentFlag.AlignBottom)
        self.one_open_fit = Button("Open in Fit a measured preset", "link",
                                   tooltip="Parametric › Coupon › Fit a measured preset, with this sheet loaded")
        self.one_open_fit.clicked.connect(self._use_fit)
        r4.addWidget(self.one_open_fit, 0, Qt.AlignmentFlag.AlignBottom)
        v.addLayout(r4)
        self.one_open_fit.hide()
        self.one_use.setEnabled(False)
        return w

    def set_mode(self, mode: str) -> None:
        """"one" (the simple flow) or "advanced" (the v1.1 multi-image page)."""
        if self.ci is None:
            return
        adv = mode == "advanced"
        if self.mode.current() != mode:
            self.mode.set_current(mode)
        self.one_box.setVisible(not adv)
        self.adv_box.setVisible(adv)
        self.status.setVisible(adv)
        for bt in (self.b_measure_all, self.b_write, self.b_fit, self.b_use_fit):
            bt.setVisible(adv and (bt is not self.b_use_fit or self.written is not None))

    def one_features(self):
        """The coupon layout the one-image flow registers to: the design picked above (today's coupon by default)."""
        if self.fm is not None and self.fm.kind == "coupon":
            return self.fm
        return None

    def _one_load_clicked(self) -> None:
        paths = self._pick_images() if callable(self._pick_images) else None
        if paths is None:
            from PySide6.QtWidgets import QFileDialog
            f, _ = QFileDialog.getOpenFileName(self, "Load the coupon image", "",
                                               "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp);;All files (*)")
            paths = [f] if f else []
        if paths:
            self.one_load_image(paths[0])

    def one_load_image(self, path) -> bool:
        """Take the image (read in place) and clear the previous result."""
        p = Path(path)
        try:
            img = self.ci.load_image(p)
        except Exception as exc:
            self.one_name.setText(f"{p.name}: cannot read it ({exc.__class__.__name__}: {exc})")
            if self.toast:
                self.toast("fail", f"{p.name}: cannot read it")
            return False
        self.one_path = p
        self.one_result, self.one_error, self.one_written = None, "", None
        self.one_name.setText(f"{p.name} — {img.width} × {img.height} px")
        self.one_status.setText("Type the colour bar's two labels, then Measure.")
        self.one_banner.hide()
        self._one_fill()
        self._one_export_refresh(status=False)
        return True

    def _one_data_clicked(self) -> None:
        from PySide6.QtWidgets import QFileDialog
        f, _ = QFileDialog.getOpenFileName(self, "Keyence height data", "",
                                           "Height data (*.csv *.tsv *.txt *.xlsx);;All files (*)")
        if f:
            self.one_set_data(f)

    def one_set_data(self, path, *, wait: bool = False) -> None:
        self.one_data = Path(path) if path else None
        self.one_data_name.setText(f"{Path(path).name} (replaces the colour reading)" if path else "")
        self.one_probe_data(wait=wait)                      # what the export holds: its own scale, or the pitch needed

    def one_set_range(self, lo, hi) -> None:
        self.one_lo.setValue(lo)
        self.one_hi.setValue(hi)

    def one_measure_now(self, *, wait: bool = False) -> None:
        """Measure the loaded image in the background (`wait`: synchronously — tests, demos)."""
        if self.one_path is None and self.one_data is not None and not self._one_busy:
            self.one_measure_export(wait=wait)               # a height export on its own, with its own scale
            return
        if self.one_path is None or self._one_busy:
            self.one_status.setText("Load the coupon image first." if self.one_path is None else "Measuring…")
            return
        fm = self.one_features()
        if fm is None:
            self.one_error = "The one-image flow needs today's coupon or a coupon .lsp (not the joint coupon)."
            self.one_status.setText(self.one_error)
            return
        lo, hi = self.one_lo.value(), self.one_hi.value()
        z = (float(lo), float(hi)) if lo is not None and hi is not None and hi > lo else None
        if z is None and self.one_data is None:
            self.one_error = "Type the colour bar's bottom and top labels first (no OCR), or add height data."
            self.one_status.setText(self.one_error)
            return
        self.one_error = ""
        kw = dict(z_range_um=z, height_data=self.one_data, feature_map=fm)
        if wait or self.bg is None:
            try:
                res = self.ci.calibrate_one_image(self.one_path, None, **kw)
            except Exception as exc:
                self._one_failed(exc)
                return
            self._one_done(res)
            return
        self._one_busy = True
        self.one_measure.setEnabled(False)
        self.one_status.setText("Measuring… (the coupon is located first, then every feature)")
        path = self.one_path
        self.bg.submit("calib_one", lambda: self.ci.calibrate_one_image(path, None, **kw),
                       on_done=self._one_done, on_error=self._one_failed)

    def _one_failed(self, exc: BaseException) -> None:
        self._one_busy = False
        self.one_measure.setEnabled(True)
        self.one_result = None
        self.one_error = f"{exc.__class__.__name__}: {exc}"
        self.one_status.setText(self.one_error)
        self._one_fill()

    def _one_done(self, res: dict) -> None:
        self._one_busy = False
        self.one_measure.setEnabled(True)
        self.one_result = res
        self.one_written = None
        self._one_fill()

    def _one_tag(self, m) -> str:
        if m.value is None:
            return "needs the colour bar's range" if "colour bar" in " ".join(m.notes) else "not measured"
        if not m.is_accepted and is_tip_under_read(m) and m.accepted is None:
            return "tip under-read: left out"
        return "use" if m.is_accepted else "low confidence"

    def _one_thumb(self, res: dict, box):
        """A small QIcon of where the value was read: the feature's box cropped from the overlay picture."""
        from PySide6.QtGui import QIcon, QPixmap
        img = res.get("_qimage")
        if img is None:
            img = QImage.fromData(res["overlay_png"], "PNG")
            res["_qimage"] = img
        if img.isNull() or box is None:
            return None
        k = float(res.get("overlay_k", 1.0))
        x0, y0, x1, y1 = [float(c) * k for c in box]
        side = max(60.0, 1.3 * max(x1 - x0, y1 - y0))             # a square around the feature (its box inside)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        r = QRectF(cx - side / 2, cy - side / 2, side, side).toAlignedRect().intersected(img.rect())
        if r.width() < 4 or r.height() < 4:
            return None
        pm = QPixmap.fromImage(img.copy(r)).scaled(ONE_THUMB, ONE_THUMB, Qt.AspectRatioMode.KeepAspectRatio,
                                                   Qt.TransformationMode.SmoothTransformation)
        kk = pm.width() / max(1.0, float(r.width()))
        pt = QPainter(pm)                                          # the feature's own box on the crop
        pt.setPen(QPen(QColor(MARK_COLOUR), 1.5))
        pt.drawRect(QRectF((x0 - r.x()) * kk, (y0 - r.y()) * kk, (x1 - x0) * kk, (y1 - y0) * kk))
        pt.end()
        return QIcon(pm)

    def _one_fill(self) -> None:
        res = self.one_result
        self._filling = True
        self.one_table.setRowCount(0)
        self._one_rows = []
        low_txt = ""
        if res is None or not res.get("measurements"):
            self._filling = False
            self.one_use.setEnabled(False)
            if res is not None and res.get("registration") is None:
                self.one_status.setText("The coupon was not found in the image — check that the whole coupon is in "
                                        "view (Advanced lets you place anchors).")
                self.one_banner.set("warn", html.escape("; ".join(res.get("notes") or [])), title="Not found")
                self.one_banner.show()
            self.one_low.setText("")
            return
        ms = res["measurements"]
        det_box = {r["feature_id"]: r.get("box") for r in res["table"]}
        self.one_table.setRowCount(len(ms))
        pal = T.palette(self.theme)
        for r, m in enumerate(ms):
            self._one_rows.append(m)
            use = QTableWidgetItem("")
            use.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable)
            use.setCheckState(Qt.CheckState.Checked if m.is_accepted else Qt.CheckState.Unchecked)
            use.setToolTip("Ticked: into the sheet's measured column (auto: confidence ≥ 0.5)")
            look = QTableWidgetItem("")
            ic = self._one_thumb(res, det_box.get(m.feature_id))
            if ic is not None:
                look.setIcon(ic)
            look.setToolTip("Where it was read: the feature's box on the overlay")
            vals = [use, look, QTableWidgetItem(m.feature_id), QTableWidgetItem(measure_text(m)),
                    QTableWidgetItem(value_text(m) + (f" {m.unit}" if m.value is not None and m.unit not in
                                                      ("yes/no",) else "")),
                    QTableWidgetItem(f"{m.confidence:.2f} — {self._one_tag(m)}"), QTableWidgetItem(source_text(m))]
            for c, it in enumerate(vals):
                if c != 0:
                    it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.one_table.setItem(r, c, it)
            vals[5].setToolTip(m.method + ("\n\nNotes: " + "; ".join(m.notes) if m.notes else ""))
            if not m.is_accepted:
                for it in vals[2:]:
                    it.setForeground(QColor(pal["warn_text"][:7]))
        self._filling = False
        sc, reg = res["scale"], res["registration"]
        n_ok = sum(1 for m in ms if m.is_accepted)
        self.one_status.setText(
            f"{len(ms)} values (est.), {n_ok} ticked. Scale {sc.um_per_px:.3g} µm/px ({res['scale_source']}); rotation "
            f"{res['rotation_deg']:+.1f}°" + ("; the image is a left-right mirror" if res["mirrored"] else "")
            + (f"; heights from {res['heights_from']}" if res["heights_from"] else "; no heights yet"))
        notes = [n for n in res["notes"] if "needs the colour bar" in n or "not decisive" in n or "cross-check" in n]
        if notes:
            self.one_banner.set("info", html.escape("; ".join(notes)), title="Note")
            self.one_banner.show()
        else:
            self.one_banner.hide()
        low = res.get("low_confidence") or []
        if low:
            ids = ", ".join(f"{r['feature_id']} {r['measure']}" for r in low[:8]) + (" …" if len(low) > 8 else "")
            low_txt = (f"Low confidence (listed, not used): {ids}. An optional zoomed image of those features would "
                       "firm them up — the whole-coupon image does not need one for the rest.")
        self.one_low.setText(low_txt)
        self.one_use.setEnabled(any(m.is_accepted for m in ms))

    def _one_item_changed(self, it: QTableWidgetItem) -> None:
        if self._filling or it.column() != 0 or it.row() >= len(self._one_rows):
            return
        m = self._one_rows[it.row()]
        m.accepted = it.checkState() == Qt.CheckState.Checked
        self._filling = True
        self.one_table.item(it.row(), 5).setText(f"{m.confidence:.2f} — {self._one_tag(m)}")
        self._filling = False
        self.one_use.setEnabled(any(x.is_accepted for x in self._one_rows))

    def _one_use_clicked(self) -> None:
        out = self._pick_folder() if callable(self._pick_folder) else None
        if out is None and not callable(self._pick_folder):
            from PySide6.QtWidgets import QFileDialog
            out = QFileDialog.getExistingDirectory(self, "Folder for the sheet (not the image's folder)") or None
        if out:
            self.one_use_values(out)

    def one_use_values(self, out, *, overwrite: Optional[bool] = None) -> Optional[dict]:
        """Write the sheet (the ticked values) + overlay + provenance into `out`, then run the existing fit."""
        res = self.one_result
        if res is None or res.get("registration") is None:
            return None
        exists = (Path(out) / "measurements.csv").exists()
        if exists and overwrite is None:
            ans = self._ask("Replace the sheet?", f"{Path(out) / 'measurements.csv'} exists. Replace it?",
                            [("replace", "Replace"), ("cancel", "Cancel")]) if callable(self._ask) else "cancel"
            if ans != "replace":
                return None
            overwrite = True
        try:
            self.ci.write_one_image(res, out, overwrite=bool(overwrite))
        except (ValueError, FileExistsError, OSError) as exc:
            self.one_banner.set("fail", html.escape(str(exc)), title="Not written")
            self.one_banner.show()
            return None
        self.one_written = {"csv": res["csv"]}
        self.written = self.one_written                 # the same hand-off as the Advanced page (Fit › measured preset)
        lines, err = fit_csv(res["csv"], "coupon")
        clear_layout(self.one_fit_lines)
        if err:
            self.one_fit_lines.addWidget(StatusLine("fail", html.escape(err), small=True))
        for ln in lines:
            self.one_fit_lines.addWidget(StatusLine("info", html.escape(ln), small=True))
        self.one_open_fit.setVisible(not err)
        self.one_banner.set("ok", html.escape(f"{res['csv']}, {len(res['overlays'])} overlay, {res['provenance']}"),
                            title="Written")
        self.one_banner.show()
        if not err:
            self.fitDone.emit(str(res["csv"]), "coupon")
        if self.toast:
            self.toast("ok", f"Wrote {Path(res['csv']).name}" + ("" if err else " and ran the fit"))
        self._update_footer()
        return res

    # ------------------------------------------------------------------ the per-image panel
    def _build_panel(self) -> None:
        pl = self.pl
        self.p_title = label("", "title", wrap=True)
        pl.addWidget(self.p_title)
        self.p_file = label("", "caption", wrap=True)
        pl.addWidget(self.p_file)
        # which image is this
        self.sec_what = CollapsibleSection("Which image is this", expanded=True, key="ci_what")
        w = self.sec_what.body
        hv = QHBoxLayout()
        self.view = QComboBox()
        for k, t in VIEW_ITEMS:
            self.view.addItem(t, k)
            self.view.setItemData(self.view.count() - 1, VIEW_TIPS.get(k, t), Qt.ItemDataRole.ToolTipRole)
        self.view.activated.connect(lambda _i: self._assign("view", self.view.currentData()))
        hv.addWidget(ParamRow("ci_view", "View", self.view, field_w=210,
                              help_text="What the image shows — the classifier proposes it; you decide."), 1)
        w.addLayout(hv)
        self.rows_e = QLineEdit()
        self.rows_e.setPlaceholderText("e.g. L, W")
        self.rows_e.editingFinished.connect(lambda: self._assign("rows", self._split(self.rows_e.text(), upper=True)))
        w.addWidget(ParamRow("ci_rows", "Coupon rows", self.rows_e, field_w=210,
                             help_text="The coupon rows in the image (L lines, W walls, P pillars, D pads, G gap comb, "
                                       "A angle sweep, Q pitch row, M mark)."))
        self.feat_e = QLineEdit()
        self.feat_e.setPlaceholderText("e.g. L1, L2, L3")
        self.feat_e.editingFinished.connect(lambda: self._assign("features", self._split(self.feat_e.text())))
        w.addWidget(ParamRow("ci_feats", "Features", self.feat_e, field_w=210,
                             help_text="The features to measure (feature ids of the coupon's sheet). Empty: every "
                                       "feature of the rows, or every feature in the frame."))
        self.what_state = QHBoxLayout()
        self.what_tag = TagLabel("proposed", "assumed", "The classifier's reading — confirm it or change it")
        self.what_state.addWidget(self.what_tag)
        self.what_why = label("", "caption", wrap=True)
        self.what_state.addWidget(self.what_why, 1)
        w.addLayout(self.what_state)
        self.what_err = label("", "caption", wrap=True)
        self.what_err.setProperty("status", "fail")
        self.what_err.hide()
        w.addWidget(self.what_err)
        self.b_confirm = Button("Confirm", "secondary", icon_name="circle-check",
                                tooltip="These are right — the view, rows and features become yours")
        self.b_confirm.clicked.connect(self._confirm)
        w.addWidget(self.b_confirm, 0, Qt.AlignmentFlag.AlignLeft)
        self.pl.addWidget(self.sec_what)
        # height map
        self.sec_hm = CollapsibleSection("Height map", expanded=True, key="ci_hm")
        h = self.sec_hm.body
        self.z_lo = NumberField(minimum=-1e4, maximum=1e5, step=1.0, decimals=2, unit="µm", optional=True,
                                placeholder="bottom label")
        self.z_hi = NumberField(minimum=-1e4, maximum=1e5, step=1.0, decimals=2, unit="µm", optional=True,
                                placeholder="top label")
        for fld in (self.z_lo, self.z_hi):
            fld.valueEdited.connect(lambda _v: self._set_z())
        h.addWidget(ParamRow("ci_z_lo", "Colour bar bottom", self.z_lo, field_w=130,
                             help_text="The colour bar's bottom label (Keyence bars start at 0.00)."))
        h.addWidget(ParamRow("ci_z_hi", "Colour bar top", self.z_hi, field_w=130,
                             help_text="The colour bar's top label (its maximum) — typed (no OCR)."))
        hb = label("Heights are read against the substrate ring around each feature.", "caption", wrap=True)
        hb.setToolTip(f"Heights are read {HEIGHT_BASIS}: against the substrate ring right around each feature, "
                      "levelled by a local plane — the spacer is not flat and the Keyence's own z is often wrong. "
                      "The ring is drawn on the overlay.")             # v1.3: one line + its tooltip
        h.addWidget(hb)
        self.pl.addWidget(self.sec_hm)
        # scale
        self.sec_scale = CollapsibleSection("Scale", expanded=True, key="ci_scale")
        s = self.sec_scale.body
        self.scale_mode = SegmentedControl(SCALE_ITEMS, current="auto", stretch=True, shrink=True)
        self.scale_mode.changed.connect(self._scale_mode)
        s.addWidget(self.scale_mode)
        self.bar_w = QWidget()
        bwl = QVBoxLayout(self.bar_w)
        bwl.setContentsMargins(0, 0, 0, 0)
        bwl.setSpacing(4)
        bar = QHBoxLayout()
        self.b_bar = Button("Click bar ends", "secondary", tooltip="Then click the scale bar's left and right "
                                                                         "ends on the image")
        self.b_bar.setCheckable(True)
        self.b_bar.toggled.connect(self._bar_mode)
        bar.addWidget(self.b_bar)
        self.b_find_bar = Button("Find it", "ghost", tooltip="Find the bar in the lower-right corner (its ends only — "
                                                             "the label is not read)")
        self.b_find_bar.clicked.connect(self._find_bar)
        bar.addWidget(self.b_find_bar)
        bar.addStretch(1)
        bwl.addLayout(bar)
        self.bar_len = NumberField(minimum=0.01, maximum=1e5, step=10.0, decimals=2, unit="µm", optional=True,
                                   placeholder="type it")
        self.bar_len.valueEdited.connect(lambda v: self._set_bar(length_um=v))
        bwl.addWidget(ParamRow("ci_bar_len", "Bar label", self.bar_len, field_w=130,
                               help_text="The length printed on the scale bar — typed by you (no OCR)."))
        s.addWidget(self.bar_w)
        self.hm_scale_note = label("A screenshot has no scale bar: two anchors give the scale.", "caption", wrap=True)
        self.hm_scale_note.setToolTip("A screenshot has no scale bar: two anchors give the scale (one anchor: a rough "
                                      "scale from the feature's expected size [ASSUMED], no widths).")
        s.addWidget(self.hm_scale_note)
        self.pitch_f = QLineEdit()
        self.pitch_f.setPlaceholderText("e.g. L1, L2, L3")
        self.pitch_f.editingFinished.connect(self._set_pitch)
        s.addWidget(ParamRow("ci_pitch_f", "Pitch features", self.pitch_f, field_w=170,
                             help_text="Features in the image a known spacing apart (in order)."))
        self.pitch_um = NumberField(minimum=0.01, maximum=1e5, step=10.0, decimals=2, unit="µm", optional=True,
                                    placeholder="as designed")     # v1.3 fix round: fits the field
        self.pitch_um.valueEdited.connect(lambda _v: self._set_pitch())
        s.addWidget(ParamRow("ci_pitch_um", "Pitch", self.pitch_um, field_w=130,
                             help_text="Their centre-to-centre spacing as designed."))
        srow = QHBoxLayout()                           # v1.3: one line + its ASSUMED badge; all: tooltip
        srow.setSpacing(6)
        self.scale_line = label("", "caption", wrap=True)
        srow.addWidget(self.scale_line, 1)
        self.scale_tag = TagLabel("", "assumed")
        self.scale_tag.hide()
        srow.addWidget(self.scale_tag, 0, Qt.AlignmentFlag.AlignTop)
        s.addLayout(srow)
        self.pl.addWidget(self.sec_scale)
        # side view
        self.tilt = NumberField(minimum=-60.0, maximum=60.0, step=1.0, decimals=1, unit="°", optional=True,
                                placeholder="not known")
        self.tilt.valueEdited.connect(self._set_tilt)
        self.tilt_row = ParamRow("ci_tilt", "Camera tilt", self.tilt, field_w=130,
                                 help_text="The side camera's tilt from horizontal, if you know it (heights ÷ cos) "
                                           "[VERIFY]. Unknown: +3–20 % is possible.")
        self.pl.addWidget(self.tilt_row)
        # anchors
        self.sec_anchor = CollapsibleSection("Anchors", expanded=True, key="ci_anchor")
        a = self.sec_anchor.body
        self.anchor_pt = QComboBox()
        a.addWidget(ParamRow("ci_anchor_pt", "Design point", self.anchor_pt, field_w=0,
                             help_text="Pick the design point, then click where it is on the image."))
        ar = QHBoxLayout()
        self.b_anchor = Button("Place on image", "secondary", tooltip="Then click the design point on the image")
        self.b_anchor.setCheckable(True)
        self.b_anchor.toggled.connect(self._anchor_mode)
        ar.addWidget(self.b_anchor)
        self.b_auto_anchor = Button("Dark centroid", "ghost", tooltip="For a one-feature image (one gap pair, one "
                                                                      "pad): the centroid of the dark deposit")
        self.b_auto_anchor.clicked.connect(self._auto_anchor)
        ar.addWidget(self.b_auto_anchor)
        ar.addStretch(1)
        a.addLayout(ar)
        self.anchor_list = QVBoxLayout()
        self.anchor_list.setSpacing(2)
        a.addLayout(self.anchor_list)
        self.anchor_note = label("2–3 anchors; a top view with a scale may have none (it registers itself when ≥ 3 "
                                 "features match).", "caption", wrap=True)
        a.addWidget(self.anchor_note)
        self.pl.addWidget(self.sec_anchor)
        mr = QHBoxLayout()
        self.b_measure = Button("Measure this image", "primary", icon_name="scan")
        self.b_measure.clicked.connect(lambda: self.measure(self.current))
        mr.addWidget(self.b_measure)
        self.b_cancel_measure = Button("Cancel", "secondary", tooltip="Stop measuring this image (nothing is kept)")
        self.b_cancel_measure.clicked.connect(lambda: self.cancel_measure(self.current))
        self.b_cancel_measure.hide()
        mr.addWidget(self.b_cancel_measure)
        mr.addStretch(1)
        self.pl.addLayout(mr)
        self.result_line = StatusLine("info", "", small=True)
        self.result_line.hide()
        self.pl.addWidget(self.result_line)
        nrow = QHBoxLayout()
        nrow.setSpacing(6)
        self.result_notes = label("", "caption", wrap=True)
        nrow.addWidget(self.result_notes, 1)
        self.result_tag = TagLabel("", "assumed")
        self.result_tag.hide()
        nrow.addWidget(self.result_tag, 0, Qt.AlignmentFlag.AlignTop)
        self.pl.addLayout(nrow)

    @staticmethod
    def _split(text: str, upper: bool = False) -> list:
        out = [t.strip() for t in str(text or "").replace(";", ",").split(",") if t.strip()]
        return [t.upper() for t in out] if upper else out

    # ------------------------------------------------------------------ design and images
    def set_design(self, source: Any, fm: Any = None, label_text: Optional[str] = None) -> None:
        """"auto" | "joint" | a path | a FeatureMap given (`fm`, tests and demos)."""
        if self.ci is None:
            return
        try:
            if fm is None:
                prof = self._profile() if callable(self._profile) else None
                fm = load_design(self.ci, source, prof)
        except Exception as exc:
            self.design_src.setText(f"Cannot read the design: {exc.__class__.__name__}: {exc}")
            set_prop(self.design_src, "status", "fail")
            return
        self.fm = fm
        key = source if source in ("auto", "auto2", "joint") else "file"
        i = self.design.findData(key)
        if i >= 0:
            self.design.setCurrentIndex(i)
        self.design_label = label_text or (dict(DESIGN_ITEMS).get(key, "") if key != "file" else str(source))
        set_prop(self.design_src, "status", "")
        self.design_src.setText(f"{fm.name}: {len(fm.features)} features · {fm.source}")
        self.design_src.setToolTip("\n".join(fm.notes))
        for e in self.entries:
            e.result = None
            e.rings = []
        self._refresh_list()
        self._refresh_panel()
        self.refresh_table()

    def _design_picked(self, _i: int) -> None:
        k = self.design.currentData()
        if k == "file":
            p = self._pick_file() if callable(self._pick_file) else None
            if not p:
                return
            self.set_design(str(p))
        else:
            self.set_design(k)

    def _add_clicked(self) -> None:
        paths = self._pick_images() if callable(self._pick_images) else []
        if paths:
            self.add_images(paths)

    def add_images(self, paths: Sequence) -> list:
        """Load each image (read-only) and take the classifier's proposal; an image already on the page is skipped."""
        added = []
        have = {e.path.resolve() for e in self.entries}
        for p in paths:
            p = Path(p)
            if p.resolve() in have:
                continue
            try:
                e = new_entry(p, self.fm)
            except Exception as exc:
                if self.toast:
                    self.toast("fail", f"{p.name}: cannot read it ({exc.__class__.__name__}: {exc})")
                continue
            self.entries.append(e)
            added.append(e)
        self._refresh_list()
        if added and self.current is None:
            self.list.setCurrentRow(self.entries.index(added[0]))
        self._update_footer()
        if added:
            self.set_mode("advanced")                    # several images are the Advanced page's job
        return added

    def entry(self, name: str) -> ImageEntry:
        return next(e for e in self.entries if e.name == name or e.path.stem == name)

    def select(self, e: ImageEntry) -> None:
        self.list.setCurrentRow(self.entries.index(e))

    def _refresh_list(self) -> None:
        cur = self.list.currentRow()
        self.list.blockSignals(True)
        self.list.clear()
        for e in self.entries:
            st = ("measuring…" if id(e) in self._busy else
                  (f"{len(e.result.measurements)} measures" if e.result is not None else
                   ("failed" if e.error else "not measured")))
            feats = ", ".join(e.features) if e.features else (", ".join(e.rows) + " rows" if e.rows else "")
            it = QListWidgetItem(f"{e.name}\n{e.view.replace('_', ' ')} · {feats or 'all features'} · "
                                 f"{e.state()} · {st}")
            it.setToolTip(f"{e.path}\nsha256 {e.image.sha256[:16]}…")
            self.list.addItem(it)
        self.list.blockSignals(False)
        if 0 <= cur < self.list.count():
            self.list.setCurrentRow(cur)

    def _select(self, i: int) -> None:
        self.current = self.entries[i] if 0 <= i < len(self.entries) else None
        self.b_bar.setChecked(False)
        self.b_anchor.setChecked(False)
        self.canvas.set_image(self.current.image.pixels if self.current is not None else None)
        self._refresh_panel()
        if self.only_this.current() == "this":
            self.refresh_table()

    # ------------------------------------------------------------------ the panel's state
    def _refresh_panel(self) -> None:
        e = self.current
        self.panel.setEnabled(e is not None and self.fm is not None)
        self._filling = True
        try:
            if e is None:
                self.p_title.setText("No image selected")
                self.p_file.setText("Add images: optical top or side views, Keyence height-map screenshots, SEM TIFFs.")
                self.canvas.overlays, self.canvas.marks = [], []
                self.canvas.update()
                return
            self.p_title.setText(e.name)
            self.p_file.setText(f"{e.image.width:,} × {e.image.height:,} px · sha256 {e.image.sha256[:12]}… · "
                                "read only")
            self.view.setCurrentIndex(max(0, self.view.findData(e.view)))
            self.rows_e.setText(", ".join(e.rows))
            self.feat_e.setText(", ".join(e.features))
            proposed = e.state() != "confirmed"
            self.what_tag.set_tag("proposed" if proposed else "yours", "assumed" if proposed else "user",
                                  "The classifier's reading — confirm it or change it" if proposed else
                                  "You confirmed or set the view and features (kept in the provenance)")
            p = e.proposal
            # v1.3 fix round (2026-11-07): the suggestion in words, one line; the confidence and the raw kind are the
            # tooltip
            self.what_why.setText((f"Suggested: {VIEW_WORDS.get(p.view, p.view)}, rows {', '.join(p.rows) or '—'}"
                                   + (f" · {', '.join(p.features)}" if p.features else "")
                                   if p is not None else "No suggestion (the classifier could not read it)"))
            self.what_why.setToolTip(f"{p.reason}\n\nProposed: {p.view}, rows {', '.join(p.rows) or '—'}, "
                                     f"{', '.join(p.features) or 'no features named'} (confidence {p.confidence:.2f})"
                                     if p is not None else "")
            bad = [f for f in e.features if self.fm is not None and f not in self.fm.ids()]
            self.what_err.setText(f"Not in this coupon: {', '.join(bad)}" if bad else "")
            self.what_err.setVisible(bool(bad))
            self.b_confirm.setEnabled(proposed)
            self.scale_mode.set_current(e.scale_mode)
            self.bar_len.setValue(e.bar.get("length_um"))
            self.pitch_f.setText(", ".join(e.pitch.get("features") or []))
            self.pitch_um.setValue(e.pitch.get("pitch_um"))
            measurable = e.view in ("top", "side", "height_map")
            self.sec_scale.setVisible(measurable)
            self.sec_hm.setVisible(e.view == "height_map")
            self.bar_w.setVisible(e.view != "height_map")
            self.hm_scale_note.setVisible(e.view == "height_map")
            self.tilt_row.setVisible(e.view == "side")
            self.sec_anchor.setVisible(measurable)
            self.z_lo.setValue(e.z_range[0] if e.z_range else None)
            self.z_hi.setValue(e.z_range[1] if e.z_range else None)
            self.tilt.setValue(e.tilt_deg)
            self.anchor_pt.clear()
            for k, t in anchor_points(self.fm, features_for(e, self.fm), e.view):
                self.anchor_pt.addItem(t, k)
            self.b_measure.setEnabled(measurable and id(e) not in self._busy)
            self.b_measure.setToolTip("" if measurable else "Overview / unknown images are not measured — set the "
                                                            "view first")
            self._scale_text()
            self._anchor_rows()
            self._result_text()
        finally:
            self._refresh_more(e)
            self._filling = False
        self._canvas_overlays()

    def _scale_text(self) -> None:
        e = self.current
        if e is None:
            return
        bits = []
        if e.bar.get("p0") is not None and e.bar.get("p1") is not None:
            px = math.dist(e.bar["p0"], e.bar["p1"])
            bits.append(f"bar {px:,.1f} px" + (f" = {e.bar['length_um']:g} µm → {e.bar['length_um'] / px:.4g} µm/px"
                                                if e.bar.get("length_um") and px > 0 else " — type its label"))
        elif e.bar.get("length_um"):
            bits.append(f"bar {e.bar['length_um']:g} µm — its ends found when measuring (or click them)")
        if e.scale_mode == "meta":
            s = self.ci.scale_from_metadata(e.image)
            bits.append(f"metadata: {s.um_per_px:.4g} µm/px ({s.detail})" if s is not None else
                        "metadata: this file stores no pixel size")
        res = e.result
        chk = getattr(res, "scale_check", None) if res is not None else None
        if chk:                                          # the design pitch is used; the bar is the cross-check
            bits.insert(0, f"design pitch {chk['used_um_per_px']:.4g} µm/px over {chk['n_features']} features; "
                           f"{'bar' if chk['check'] == 'bar' else chk['check']} {chk['check_um_per_px']:.4g} µm/px "
                           f"({chk['diff_pct']:+.1f} %)"
                           + ((" — check the bar" if chk["check"] == "bar" else " — check it")
                              if chk["warn"] else ""))
        if res is not None and res.scale is not None:
            bits.append(f"used: {res.scale.um_per_px:.4g} µm/px ({res.scale.source}: {res.scale.detail})")
        set_line(self.scale_line, " · ".join(bits) if bits else "No scale yet.", self.scale_tag)

    def _anchor_rows(self) -> None:
        clear_layout(self.anchor_list)
        e = self.current
        if e is None:
            return
        for i, a in enumerate(e.anchors):
            row = QHBoxLayout()
            xy = "dark centroid" if a["img"] == "auto" else f"({a['img'][0]:,.0f}, {a['img'][1]:,.0f}) px"
            row.addWidget(label(f"{a['design']} at {xy}", "value"), 1)
            rm = Button("Remove", "link")
            rm.clicked.connect(lambda _=False, i=i: self.remove_anchor(i))
            row.addWidget(rm)
            w = QWidget()
            w.setLayout(row)
            self.anchor_list.addWidget(w)

    def _result_text(self) -> None:
        e = self.current
        if e is None:
            return
        res = e.result
        if id(e) in self._busy:
            self.result_line.set("info", "Measuring…")
            self.result_line.show()
            set_line(self.result_notes, "", self.result_tag)
            return
        if e.error:
            self.result_line.set("fail", html.escape(e.error))
            self.result_line.show()
            set_line(self.result_notes, "", self.result_tag)
            return
        if res is None:
            self.result_line.hide()
            set_line(self.result_notes, "", self.result_tag)
            return
        ms = res.measurements
        acc = sum(1 for m in ms if m.is_accepted)
        low = sum(1 for m in ms if m.final_value is not None and not m.is_accepted)
        sev = "ok" if ms and res.registration is not None else "warn"
        reg = res.registration.method if res.registration is not None else "not registered"
        full = f"{len(ms)} measures: {acc} ticked, {low} below 0.5 or unticked · {reg}"
        set_line(self.result_line._text, full, rich=True)          # v1.3: one line; all: its tooltip
        self.result_line.set(sev, self.result_line._text.text())
        self.result_line.show()
        notes = list(res.notes)
        if res.height_map is not None:
            notes.insert(0, f"heights {CX.HEIGHT_BASIS_NATIVE}" if res.height_map.source == "native" else
                         f"heights {HEIGHT_BASIS}; {len(e.rings)} substrate ring(s) drawn")
        set_line(self.result_notes, " · ".join(notes), self.result_tag)

    def _canvas_overlays(self) -> None:
        e = self.current
        if e is None:
            return
        self.canvas.overlays = overlays_of(e, self.fm)
        marks = []
        if e.bar.get("p0") is not None:
            if e.bar.get("p1") is not None:
                marks.append(("line", (tuple(e.bar["p0"]), tuple(e.bar["p1"])),
                              f"scale bar {e.bar['length_um']:g} µm" if e.bar.get("length_um") else "scale bar"))
            else:
                marks.append(("point", tuple(e.bar["p0"]), "bar start"))
        for a in e.anchors:
            if a["img"] != "auto":
                marks.append(("point", tuple(a["img"]), a["design"]))
        self.canvas.marks = marks
        self.canvas.update()

    # ------------------------------------------------------------------ edits on the panel
    def _assign(self, what: str, value: Any) -> None:
        e = self.current
        if e is None or self._filling:
            return
        if value == getattr(e, what) and e.confirmed.get(what):
            return
        e.set_assignment(what, value)
        e.result, e.rings = None, []
        self._refresh_list()
        self._refresh_panel()
        self.refresh_table()

    def assign(self, e: ImageEntry, *, view: Optional[str] = None, rows: Optional[list] = None,
               features: Optional[list] = None) -> None:
        """Tests / demos: the user's corrections, as the panel makes them."""
        for k, v in (("view", view), ("rows", rows), ("features", features)):
            if v is not None:
                e.set_assignment(k, v)
        e.result, e.rings = None, []
        self._refresh_list()
        if e is self.current:
            self._refresh_panel()

    def _confirm(self) -> None:
        if self.current is not None:
            self.current.confirm()
            self._refresh_list()
            self._refresh_panel()

    def _scale_mode(self, mode: str) -> None:
        if self.current is not None and not self._filling:
            self.current.scale_mode = mode
            self._scale_text()

    def _bar_mode(self, on: bool) -> None:
        if on:
            self.b_anchor.setChecked(False)
            if self.current is not None:
                self.current.bar.pop("p0", None)
                self.current.bar.pop("p1", None)
        self.canvas.set_mode("bar" if on else None, "Click the scale bar's left end, then its right end" if on else "")
        self._canvas_overlays()

    def _anchor_mode(self, on: bool) -> None:
        if on:
            self.b_bar.setChecked(False)
        pt = self.anchor_pt.currentData()
        self.canvas.set_mode("anchor" if on else None, f"Click {pt} on the image" if on and pt else "")

    def _canvas_clicked(self, x: float, y: float) -> None:
        e = self.current
        if e is None:
            return
        if self.canvas.mode == "bar":
            if e.bar.get("p0") is None or e.bar.get("p1") is not None:
                e.bar["p0"], e.bar["p1"] = [x, y], None
            else:
                self.set_bar_clicks(e, e.bar["p0"], [x, y])
                self.b_bar.setChecked(False)
        elif self.canvas.mode == "anchor":
            pt = self.anchor_pt.currentData()
            if pt:
                self.add_anchor(e, pt, [x, y])
            self.b_anchor.setChecked(False)
        self._scale_text()
        self._canvas_overlays()

    def set_bar_clicks(self, e: ImageEntry, p0, p1, length_um: Optional[float] = None) -> None:
        """Two clicks on the scale bar (and the typed label): snapped to the bar's ends by V's `scale_from_bar`."""
        p0, p1 = [float(v) for v in p0], [float(v) for v in p1]
        if p0[0] > p1[0]:
            p0, p1 = p1, p0
        e.bar.update(p0=p0, p1=p1, how="two clicks")
        if length_um is not None:
            e.bar["length_um"] = float(length_um)
        if e.scale_mode == "auto":
            e.scale_mode = "bar"                    # the user clicked the bar: use it
        e.result, e.rings = None, []
        if e is self.current:
            self._refresh_panel()

    def _set_bar(self, length_um=None) -> None:
        e = self.current
        if e is None or self._filling:
            return
        if length_um is None:
            e.bar.pop("length_um", None)
        else:
            e.bar["length_um"] = float(length_um)
        self._scale_text()
        self._canvas_overlays()

    def _find_bar(self) -> None:
        e = self.current
        if e is None:
            return
        found = self.ci.find_scale_bar(e.image)
        if found is None:
            self.scale_line.setText("No scale bar found in the lower-right corner — click its two ends.")
            return
        e.bar.update(p0=[float(v) for v in found[0]], p1=[float(v) for v in found[1]], how="found (ends only)")
        self._scale_text()
        self._canvas_overlays()

    def _set_pitch(self) -> None:
        e = self.current
        if e is None or self._filling:
            return
        e.pitch = {"features": self._split(self.pitch_f.text()), "pitch_um": self.pitch_um.value()}
        self._scale_text()

    def _set_z(self) -> None:
        e = self.current
        if e is None or self._filling:
            return
        lo, hi = self.z_lo.value(), self.z_hi.value()
        e.z_range = (float(lo), float(hi)) if lo is not None and hi is not None else None

    def _set_tilt(self, v) -> None:
        if self.current is not None and not self._filling:
            self.current.tilt_deg = None if v is None else float(v)

    def add_anchor(self, e: ImageEntry, design: str, img_xy) -> None:
        e.anchors.append({"img": "auto" if img_xy == "auto" else [float(v) for v in img_xy], "design": str(design),
                          "label": str(design)})
        e.result, e.rings = None, []
        if e is self.current:
            self._refresh_panel()

    def remove_anchor(self, i: int) -> None:
        e = self.current
        if e is not None and 0 <= i < len(e.anchors):
            e.anchors.pop(i)
            e.result, e.rings = None, []
            self._refresh_panel()

    def _auto_anchor(self) -> None:
        e = self.current
        pt = self.anchor_pt.currentData()
        if e is not None and pt:
            self.add_anchor(e, pt.split(":")[0], "auto")

    # ------------------------------------------------------------------ measure
    def measure(self, e: Optional[ImageEntry], *, wait: bool = False) -> None:
        """Measure one image in the background (`wait`: synchronously — tests, demos)."""
        if e is None or self.fm is None or id(e) in self._busy:
            return
        if e.view == "height_map" and not e.z_range:
            e.error = "Type the colour bar's bottom and top labels first (no OCR)."
            e.result = None
            self._refresh_panel()
            return
        why = self.not_measurable(e)
        if why:
            e.error, e.result = why, None
            self._refresh_list()
            self._refresh_panel()
            return
        if wait or self.bg is None:
            measure_entry(e, self.fm)
            self._measured(e)
            return
        self._busy.add(id(e))
        self._refresh_list()
        self._refresh_panel()
        self._measure_in_background(e, self.fm)

    def _measure_failed(self, e: ImageEntry, exc: BaseException) -> None:
        self._busy.discard(id(e))
        e.error = f"{exc.__class__.__name__}: {exc}"
        self._measured(e)

    def _measured(self, e: ImageEntry) -> None:
        self._busy.discard(id(e))
        self._refresh_list()
        if e is self.current:
            self._refresh_panel()
        self.refresh_table()
        self._update_footer()

    def measure_all(self, *, wait: bool = False) -> None:
        for e in self.entries:
            if e.view in MEASURED_VIEWS:
                self.measure(e, wait=wait)

    def _poll_busy(self) -> None:
        if not self._busy:
            self._poll.stop()

    # ------------------------------------------------------------------ review
    def refresh_table(self) -> None:
        if self.ci is None:
            return
        ents = [self.current] if self.only_this.current() == "this" and self.current is not None else self.entries
        rows = [(e, m) for e in ents if e.result is not None for m in e.result.measurements]
        self._filling = True
        self.table.setRowCount(len(rows))
        self._row_m = []
        pal = T.palette(self.theme)
        for r, (e, m) in enumerate(rows):
            self._row_m.append((e, m))
            use = QTableWidgetItem("")
            use.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable)
            use.setCheckState(Qt.CheckState.Checked if m.is_accepted else Qt.CheckState.Unchecked)
            use.setToolTip("Ticked: into the sheet's measured column" + (" (auto: confidence ≥ 0.5)"
                                                                        if m.accepted is None else " (your choice)"))
            vals = [use, QTableWidgetItem(m.feature_id), QTableWidgetItem(measure_text(m)),
                    QTableWidgetItem(value_text(m)), QTableWidgetItem(m.unit), QTableWidgetItem(f"{m.confidence:.2f}"),
                    QTableWidgetItem(m.method), QTableWidgetItem(m.image), QTableWidgetItem(source_text(m))]
            for c, it in enumerate(vals):
                if c not in (0, 3):
                    it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.table.setItem(r, c, it)
            tip = m.method + ("\n\nNotes: " + "; ".join(m.notes) if m.notes else "") + \
                ("\n\nAlternates: " + ", ".join(f"{k} {v}" for k, v in m.alternates.items()) if m.alternates else "")
            vals[6].setToolTip(tip)
            vals[3].setToolTip("Type a value to replace it" + (f" (auto {value_text_auto(m)})"
                                                               if m.edited_value is not None else ""))
            if m.confidence < self.ci.ACCEPT_CONFIDENCE or (is_tip_under_read(m) and not m.is_accepted):
                for it in vals[1:6]:
                    it.setForeground(QColor(pal["warn_text"][:7]))
            if m.edited_value is not None:
                f = vals[3].font()
                f.setItalic(True)
                vals[3].setFont(f)
        self._filling = False

    def _item_changed(self, it: QTableWidgetItem) -> None:
        if self._filling or it.row() >= len(self._row_m):
            return
        e, m = self._row_m[it.row()]
        key = (m.feature_id, m.measure)
        if it.column() == 0:
            self.set_accepted(e, m, it.checkState() == Qt.CheckState.Checked)
        elif it.column() == 3:
            try:
                v = parse_value(it.text(), m.unit)
            except ValueError as exc:
                if self.toast:
                    self.toast("warn", f"{m.feature_id} {m.measure}: {exc}")
                self.refresh_table()
                return
            self.set_value(e, m, v)
        _ = key

    def set_accepted(self, e: ImageEntry, m, on: bool) -> None:
        m.accepted = bool(on)
        e.edits.setdefault((m.feature_id, m.measure), {})["accepted"] = bool(on)
        self.refresh_table()
        self._refresh_panel()

    def set_value(self, e: ImageEntry, m, v) -> None:
        """A value typed in the review: it replaces the automatic one in the sheet and is ticked (the user's value)."""
        m.edited_value = v
        m.accepted = True
        ed = e.edits.setdefault((m.feature_id, m.measure), {})
        ed.update(edited_value=v, accepted=True, auto_value=m.value)
        self.refresh_table()
        self._refresh_panel()

    # ------------------------------------------------------------------ write + fit
    def _update_footer(self) -> None:
        if self.ci is None:
            return
        ms = all_measurements(self.entries)
        self.b_write.setEnabled(bool(ms))
        self.b_write.setToolTip("Measure an image first." if not ms else self.b_write.toolTip())
        self.b_fit.setEnabled(self.written is not None)
        self.b_use_fit.setVisible(self.written is not None)
        if self.mode.current() == "one":                  # v1.2: the simple flow has its own buttons
            for bt in (self.b_measure_all, self.b_write, self.b_fit, self.b_use_fit):
                bt.setVisible(False)
        prop = [e.name for e in self.entries if e.state() != "confirmed"]
        bits = [f"{len(self.entries)} image(s), {len(ms)} measures"]
        if prop:
            bits.append(f"{len(prop)} image assignment(s) still proposed")
        self.status.setText(" · ".join(bits))

    def write_clicked(self) -> None:
        out = self._pick_folder() if callable(self._pick_folder) else None
        if out:
            self.write_to(out)

    def write_to(self, out, *, overwrite: Optional[bool] = None) -> Optional[dict]:
        """Write the sheet, the overlays and the provenance to `out` — refused for an image folder (or inside one);
        an existing sheet is replaced only after asking."""
        why = out_dir_problem(out, self.entries)
        if why:
            self.out_banner.set("fail", html.escape(why), title="Not written")
            self.out_banner.show()
            return None
        exists = (Path(out) / "measurements.csv").exists()
        if exists and overwrite is None:
            ans = self._ask("Replace the sheet?", f"{Path(out) / 'measurements.csv'} exists. Replace it, its overlays "
                                                  "and provenance?", [("replace", "Replace"), ("cancel", "Cancel")]) \
                if callable(self._ask) else "cancel"
            if ans != "replace":
                return None
            overwrite = True
        try:
            res = write_sheet(self.entries, self.fm, out, design_label=self.design_label, overwrite=bool(overwrite))
        except (ValueError, FileExistsError, OSError) as exc:
            self.out_banner.set("fail", html.escape(str(exc)), title="Not written")
            self.out_banner.show()
            return None
        self.written = res
        n_acc = sum(1 for r in res["rows"] if r.get("accepted") == "yes")
        prop = [e.name for e in self.entries if e.state() != "confirmed"]
        self.out_banner.set("ok", html.escape(f"{res['csv']} ({n_acc} measured rows), {len(res.get('overlays') or [])} "
                                              f"overlay(s), {res['provenance']}" +
                                              (f". Still proposed: {', '.join(prop)} — the provenance says so." if prop
                                               else "")),
                            title="Written")
        self.out_banner.show()
        self._update_footer()
        if self.toast:
            self.toast("ok", f"Wrote {Path(res['csv']).name} — review it, then Fit this sheet.")
        return res

    def fit_written(self) -> tuple[list, Optional[str]]:
        if self.written is None:
            return [], "write the sheet first"
        kind = "joint" if self.fm is not None and self.fm.kind == "joint" else "coupon"
        lines, err = fit_csv(self.written["csv"], kind)
        clear_layout(self.fit_lines)
        self.fit_head.setText(("Joint coupon fit" if kind == "joint" else "Coupon fit").upper())
        if err:
            self.fit_lines.addWidget(StatusLine("fail", html.escape(err), small=True))
        for ln in lines:
            self.fit_lines.addWidget(StatusLine("info", html.escape(ln), small=True))
        self.fit_box.show()
        if not err:
            self.fitDone.emit(str(self.written["csv"]), kind)      # v1.1 G4
        return lines, err

    def _use_fit(self) -> None:
        if self.written is not None:
            kind = "joint" if self.fm is not None and self.fm.kind == "joint" else "coupon"
            self.fitRequested.emit(str(self.written["csv"]), kind)

    def retheme(self, theme: str) -> None:
        self.theme = theme
        if self.ci is not None:
            self.canvas.set_theme(theme)
            self.refresh_table()
        super().retheme(theme)


def value_text_auto(m) -> str:
    v = m.value
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "yes" if v else "no"
    try:
        return f"{float(v):,.4g}"
    except (TypeError, ValueError):
        return str(v)


__all__ = ["CalibImagesSheet", "ImageCanvas", "ImageEntry", "new_entry", "spec_for", "features_for", "anchor_points",
           "measure_entry", "measure_more", "substrate_ring", "out_dir_problem", "rows_for", "provenance",
           "write_sheet", "fit_csv", "parse_value", "measure_text", "height_basis", "load_design", "probe_only",
           "export_preview", "HEIGHT_BASIS", "MEASURED_VIEWS", "TILT_COLS", "calib_module"]
