"""
ajslice.calib_images.types — the data the photo-calibration pipeline passes around (v1.1 Phase 2).

FROZEN API (2026-11-02): the GUI page builds on these dataclasses and the functions re-exported by
`ajslice.calib_images`.  Fields may be ADDED later (always with a default); none is renamed or removed.

Units: pixel coordinates are (x, y) floats with the origin at the image's top-left corner, x to the right, y DOWN
(numpy row = y).  Design coordinates are mm as in the `.lsp` / BuildPlan (x right, y UP on a top view; on a side view
the second design coordinate is z, mm above the substrate).  Every number a user reads is µm or °.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

#: a measurement below this confidence is shown but NOT auto-accepted (the brief: "shown but not auto-accepted")
ACCEPT_CONFIDENCE = 0.5

#: where a measured value comes from (the sheet's `source` column): `native` = height data exported by the instrument
#: (CSV / Excel grid), `tilt` = a side view with a known camera tilt, `side` = a side view whose tilt is not known,
#: `screenshot` = a height-map image read back through its colour bar, `optical` / `sem` = a top view (widths,
#: footprints).  Heights from two sources: the better rank is used (`calibration.HEIGHT_SOURCE_RANK`).
SOURCES = ("native", "tilt", "side", "screenshot", "optical", "sem")
#: the flag on a height read from a screenshot whose top is pointed (`calibration.TIP_UNDER_READ`, one definition): the
#: colour map under-reads a narrow tip, so the value is reported (with the feature's maximum and 99th percentile) but
#: not auto-accepted, and stays out of the fit
from ..calibration import TIP_UNDER_READ  # noqa: E402

#: views an image can be (classify_images / the --anchors JSON "view"; "tilt" = seen from above at a tilt, solved from
#: the design's grid by `tilt.analyze_tilt`, given in the spec — classify_images does not propose it)
VIEWS = ("top", "side", "height_map", "overview", "unknown", "tilt")

#: measure kinds `measure()` knows, and what each one is:
MEASURE_KINDS = {
    "width":        "trace / wall width at half depth (incl. overspray on optical images), median along the trace (µm)",
    "edge_width":   "trace / wall width between the steepest edges (max gradient), median along the trace (µm)",
    "length":       "trace / wall length end to end at half depth (µm)",
    "diameter":     "pillar diameter: circle fit on a top view, or the shaft width at mid-height on a side view (µm)",
    "pad_diameter": "pad outline diameter: circle fit to the pad's half-depth edge (µm)",
    "turn_gap":     "open band between two spiral turns of a pad, radial profiles, median (µm; 0 = dense)",
    "dense":        "pad / pitch-row pad dense: no open band between turns (yes / no)",
    "open":         "gap comb: a clear gap between the two lines along the length (yes / no)",
    "opening":      "gap comb: width of the clear opening where open, median along the length (µm)",
    "stands":       "angle column stood: one strand reaching full height (yes / no)",
    "lean":         "angle column lean from the substrate, centre-line fit on a side view (°)",
    "height":       "feature height: a height map (colour → z) or a side view (base → top, viewing-angle caveat) (µm)",
    "thickness":    "pad thickness: height map, mean over the pad's footprint minus a substrate ring (µm)",
    # added 2026-11-02 (frozen-API rule: additions only)
    "footprint":    "pillar base footprint on a top view: circle fit to the dark disc's half-depth edge (µm) — NOT the "
                    "shaft (the sheet's diameter is measured on a side view)",
    "fwhm":         "trace / wall width at half height on a height map, median along it (µm)",
}

#: which sheet row (calibration.sheet_rows: group, measure) a measure kind fills, per feature group.  Measures not in
#: the sheet (edge_width, length, pad_diameter, turn_gap, opening) are written as EXTRA rows that calibrate-fit ignores.
SHEET_MEASURE = {
    ("line", "width"): "width",
    ("wall", "width"): "width", ("wall", "height"): "height",
    ("pillar", "height"): "height", ("pillar", "diameter"): "diameter",
    ("pad", "thickness"): "thickness",
    ("pitch", "dense"): "dense", ("pitch", "turn_gap"): "gap",
    ("gap", "open"): "open", ("gap", "width"): "width",
    ("angle", "stands"): "stands", ("angle", "lean"): "lean",
    # the joint coupon's sheet (joint_coupon.MEASURES): only the yes / no gap reading is automatic
    ("joint", "open"): "gap_open", ("control", "open"): "gap_open",
}


@dataclass
class Image:
    """An image as read from disk.  The file is NEVER altered or re-saved; `pixels` is a read-only array."""
    path: Optional[Path]
    pixels: np.ndarray                  # H × W × 3 uint8 RGB (grey images are expanded); flags.writeable = False
    sha256: str                         # of the file's bytes as stored ("" for an in-memory image)
    metadata: dict = field(default_factory=dict)   # format, size, EXIF / TIFF tags, "pixel_size_m" (SEM) if present
    name: str = ""                      # file name (for notes and provenance)

    @property
    def width(self) -> int:
        return int(self.pixels.shape[1])

    @property
    def height(self) -> int:
        return int(self.pixels.shape[0])

    def gray(self) -> np.ndarray:
        """Luminance 0–1 (float32), Rec. 601 weights."""
        p = self.pixels.astype(np.float32) / 255.0
        return (0.299 * p[..., 0] + 0.587 * p[..., 1] + 0.114 * p[..., 2]).astype(np.float32)


@dataclass
class Scale:
    """µm per pixel and where it came from."""
    um_per_px: float
    source: str                         # "meta" | "bar" | "pitch" | "registration" | "given"
    detail: str = ""                    # e.g. "scale bar 250 µm = 312.4 px (two clicks)", "TESCAN PixelSizeX"
    uncertainty_pct: Optional[float] = None    # 1-sigma estimate where one exists ([ASSUMED] otherwise None)

    def to_um(self, px: float) -> float:
        return float(px) * self.um_per_px

    def to_px(self, um: float) -> float:
        return float(um) / self.um_per_px

    def as_dict(self) -> dict:
        return {"um_per_px": self.um_per_px, "source": self.source, "detail": self.detail,
                "uncertainty_pct": self.uncertainty_pct}


@dataclass
class DesignFeature:
    """One coupon feature as designed (from the .lsp or `calibration.coupon` / `joint_coupon.joint_coupon`)."""
    id: str                             # the measurement sheet's feature_id (L1, W50, P100, D8, G75, A60, Q40x4, J…)
    group: str                          # calibration.CouponFeature.group ("line", "wall", "pillar", "pad", …)
    n_layers: int
    xy_mm: tuple                        # reference point (centre of a line / wall / pad / pair; base of a column)
    paths_mm: list = field(default_factory=list)     # centre lines [[(x, y), …], …] of layer 0 (mm)
    radius_mm: Optional[float] = None   # pads: outline radius; pillars / columns: ArcR
    lean_dx_mm: float = 0.0             # columns: lateral step per layer in +x (mm) as designed
    design: str = ""                    # the sheet's design text
    value: Optional[float] = None       # the designed number (gap µm, angle °, pitch µm)

    def bbox_mm(self, pad_mm: float = 0.0) -> tuple:
        pts = [p for path in self.paths_mm for p in path] or [tuple(self.xy_mm)]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        r = (self.radius_mm or 0.0) + pad_mm
        return (min(xs) - r, min(ys) - r, max(xs) + r, max(ys) + r)


@dataclass
class FeatureMap:
    """Which coupon feature is where (design mm)."""
    name: str
    source: str                         # "lsp:<file> (sha256 …)" | "calibration.coupon v1.0 defaults" | …
    features: list                      # [DesignFeature]
    kind: str = "coupon"                # "coupon" | "joint"
    layer_height_um: Optional[float] = None    # the layer height the design assumed (lean steps)
    line_width_um: Optional[float] = None      # the design line width (gap comb centre spacing = gap + this)
    notes: list = field(default_factory=list)
    sheet_rows: list = field(default_factory=list)   # the measurement sheet's blank rows for this coupon (added 11-02)

    def get(self, feature_id: str) -> DesignFeature:
        for f in self.features:
            if f.id == feature_id:
                return f
        raise KeyError(f"feature {feature_id!r} is not on {self.name}")

    def ids(self, group: Optional[str] = None) -> list:
        return [f.id for f in self.features if group is None or f.group == group]


@dataclass
class Anchor:
    """One registration anchor: an image point and the design point it shows (mm; side view: (x, z))."""
    img_xy: tuple
    design_xy: tuple
    label: str = ""                     # e.g. "L1 left end", "P100 centre"


@dataclass
class Registration:
    """A similarity transform design (mm) → image (px): img = s · R(θ) · F · d + t, F = diag(1, −1) when flip_y
    (design y up, image y down).  `view` "top" maps (x, y) mm; "side" maps (x, z) mm (z above the substrate)."""
    view: str
    scale_px_per_mm: float
    rotation_deg: float
    translation_px: tuple
    flip_y: bool = True
    anchors: list = field(default_factory=list)     # [Anchor]
    rms_px: Optional[float] = None      # anchor residual after the fit (None with 2 anchors: exact)
    feature_map: Optional[FeatureMap] = None
    scale: Optional[Scale] = None       # the image scale this registration agrees with (or was given)
    method: str = ""                    # "anchors (3)", "auto: blob match (5 features)", …
    tilt_deg: Optional[float] = None    # side views: the camera's tilt from horizontal if known (heights / cos) [VERIFY]
    # side views (added 2026-11-02): the substrate line of the row (through the anchored bases) may slope in the image
    # while "up" stays image-vertical (a row receding in depth, camera roll 0 [ASSUMED]): image dy per image dx
    base_slope: float = 0.0

    def matrix(self) -> np.ndarray:
        """2 × 3 affine matrix design mm → image px (a side view: x → image x, z → image up, plus the base slope)."""
        c, s = math.cos(math.radians(self.rotation_deg)), math.sin(math.radians(self.rotation_deg))
        R = np.array([[c, -s], [s, c]]) * self.scale_px_per_mm
        if self.flip_y:
            R = R @ np.diag([1.0, -1.0])
        if self.view == "side" and self.base_slope:
            R = R @ np.array([[1.0, 0.0], [-self.base_slope if self.flip_y else self.base_slope, 1.0]])
        return np.hstack([R, np.asarray(self.translation_px, float).reshape(2, 1)])

    def to_image(self, xy_mm) -> np.ndarray:
        a = np.atleast_2d(np.asarray(xy_mm, float))
        M = self.matrix()
        out = a @ M[:, :2].T + M[:, 2]
        return out[0] if np.ndim(xy_mm) == 1 else out

    def to_design(self, xy_px) -> np.ndarray:
        a = np.atleast_2d(np.asarray(xy_px, float))
        M = self.matrix()
        out = (a - M[:, 2]) @ np.linalg.inv(M[:, :2]).T
        return out[0] if np.ndim(xy_px) == 1 else out

    @property
    def um_per_px(self) -> float:
        return 1000.0 / self.scale_px_per_mm

    def as_dict(self) -> dict:
        return {"view": self.view, "scale_px_per_mm": self.scale_px_per_mm, "um_per_px": self.um_per_px,
                "rotation_deg": self.rotation_deg, "translation_px": list(map(float, self.translation_px)),
                "flip_y": self.flip_y, "rms_px": self.rms_px, "method": self.method, "tilt_deg": self.tilt_deg,
                "base_slope": self.base_slope,
                "anchors": [{"img_xy": list(map(float, a.img_xy)), "design_xy": list(map(float, a.design_xy)),
                             "label": a.label} for a in self.anchors],
                "scale": self.scale.as_dict() if self.scale else None,
                "feature_map": self.feature_map.source if self.feature_map else None}


@dataclass
class Detected:
    """A coupon feature found in an image (detect_features)."""
    feature_id: str
    group: str
    centre_px: tuple
    bbox_px: tuple                      # (x0, y0, x1, y1), clipped to the image
    confidence: float                   # 0–1: found where the registration predicts, with the expected shape
    shape: str = ""                     # "trace" | "disc" | "pair" | "column" | "mark"
    offset_um: Optional[float] = None   # distance from the predicted position (µm)
    in_frame: bool = True               # False: predicted outside the image (listed so the GUI can say so)
    note: str = ""


@dataclass
class Overlay:
    """What a measurement drew, in image px — the review page and the overlay PNGs draw these on the image."""
    lines: list = field(default_factory=list)       # [((x0, y0), (x1, y1), colour, label)]
    circles: list = field(default_factory=list)     # [((cx, cy), r, colour, label)]
    polylines: list = field(default_factory=list)   # [([(x, y), …], colour, label)]
    points: list = field(default_factory=list)      # [((x, y), colour, label)]
    boxes: list = field(default_factory=list)       # [((x0, y0, x1, y1), colour, label)]
    text: list = field(default_factory=list)        # [((x, y), text, colour)]

    def extend(self, other: "Overlay") -> "Overlay":
        for k in ("lines", "circles", "polylines", "points", "boxes", "text"):
            getattr(self, k).extend(getattr(other, k))
        return self


@dataclass
class Measurement:
    """One automatic measurement.  value: µm / ° (float), yes / no (bool), or None when not measurable."""
    feature_id: str
    measure: str                        # a MEASURE_KINDS key
    value: Any
    unit: str                           # "µm" | "°" | "yes/no"
    confidence: float                   # 0–1; < ACCEPT_CONFIDENCE: shown, not auto-accepted
    method: str                         # one line: what was done ("half-depth width across 40 profiles, median …")
    image: str = ""                     # file name
    image_sha256: str = ""
    view: str = ""
    overlay: Overlay = field(default_factory=Overlay)
    alternates: dict = field(default_factory=dict)  # other readings, e.g. {"edge_width_um": 51.2, "iqr_um": 3.1}
    notes: list = field(default_factory=list)       # caveats ("viewing-angle caveat", "[VERIFY] …")
    accepted: Optional[bool] = None     # None = auto (confidence ≥ ACCEPT_CONFIDENCE); the review sets True / False
    edited_value: Any = None            # a value the user typed in the review (replaces `value` in the sheet)
    source: str = ""                    # a SOURCES value: what the value was read from ("" = not recorded)
    flags: list = field(default_factory=list)       # e.g. [TIP_UNDER_READ]: a flagged value is not auto-accepted

    @property
    def auto_accepted(self) -> bool:
        return self.value is not None and self.confidence >= ACCEPT_CONFIDENCE and TIP_UNDER_READ not in self.flags

    @property
    def is_accepted(self) -> bool:
        return self.auto_accepted if self.accepted is None else bool(self.accepted)

    @property
    def final_value(self) -> Any:
        return self.value if self.edited_value is None else self.edited_value


@dataclass
class HeightMap:
    """A Keyence height-map SCREENSHOT read back to heights: colour → z via its colour scale bar."""
    z_um: np.ndarray                    # H × W float32 over the map area (NaN where no colour matched)
    valid: np.ndarray                   # H × W bool (colour within tolerance of the bar, not black / green overlay)
    map_box_px: tuple                   # (x0, y0, x1, y1) of the map area in the screenshot
    colorbar_box_px: tuple              # (x0, y0, x1, y1) of the colour bar in the screenshot
    z_range_um: tuple                   # (z at the bar's bottom, z at the bar's top) as labelled
    lut_rgb: np.ndarray                 # N × 3 float, bar colours bottom → top
    lut_z_um: np.ndarray                # N
    residual: np.ndarray                # H × W float32: colour distance to the nearest bar colour (0–441)
    notes: list = field(default_factory=list)
    source: str = "screenshot"          # "screenshot" (colours read through the bar) | "native" (exported height data)
    # a height export read with its own scale (`heightdata.read_height_export`): the sample pitch (x, y) in µm; the
    # map's pixels are then its samples.  None when the pitch comes from a screenshot's scale
    pitch_um: Optional[tuple] = None

    def at(self, x_px: float, y_px: float) -> float:
        """z (µm) at a screenshot pixel (NaN outside the map or where no colour matched)."""
        x0, y0, _, _ = self.map_box_px
        i, j = int(round(y_px - y0)), int(round(x_px - x0))
        if 0 <= i < self.z_um.shape[0] and 0 <= j < self.z_um.shape[1]:
            return float(self.z_um[i, j])
        return float("nan")


@dataclass
class ImageClass:
    """classify_images: what one image shows (a PROPOSAL for the user to confirm, never written into raw)."""
    file: str
    sha256: str
    view: str                           # a VIEWS value, or "angle_array"
    rows: list = field(default_factory=list)        # coupon rows seen: "L", "W", "P", "D", "G", "A", "M" (or "array")
    features: list = field(default_factory=list)    # proposed feature ids (e.g. ["G75"]) — may be empty
    confidence: float = 0.0
    reason: str = ""                    # one line: the evidence (blob counts, shapes, colour bar, …)
    alternatives: list = field(default_factory=list)  # other plausible feature ids when ambiguous
    scale_bar_px: Optional[float] = None            # the scale bar's length in px if found (label not read: no OCR)

    def as_dict(self) -> dict:
        return {"file": self.file, "sha256": self.sha256, "view": self.view, "rows": list(self.rows),
                "features": list(self.features), "confidence": round(float(self.confidence), 2),
                "reason": self.reason, "alternatives": list(self.alternatives), "scale_bar_px": self.scale_bar_px}


@dataclass
class ImageResult:
    """Everything `analyze_image` found on one image (the CLI and the GUI page show this)."""
    image: Image
    view: str
    scale: Optional[Scale]
    registration: Optional[Registration]
    detected: list = field(default_factory=list)        # [Detected]
    measurements: list = field(default_factory=list)    # [Measurement]
    height_map: Optional[HeightMap] = None
    notes: list = field(default_factory=list)
    # the scale used and the one it was checked against: {"used", "used_um_per_px", "check", "check_um_per_px",
    # "diff_pct", "n_features", "warn"} when the design pitch replaced a scale bar (or another given scale); else None
    scale_check: Optional[dict] = None
    # a tilt view solved from the design's grid (`tilt.TiltResult`: the projection, every column's rise and lean with
    # their spread); None for other views
    tilt: Any = None


def as_points(seq: Sequence) -> np.ndarray:
    """N × 2 float array from [(x, y)] / [Detected] / an array."""
    out = []
    for p in seq:
        if isinstance(p, Detected):
            out.append(tuple(p.centre_px))
        elif isinstance(p, Anchor):
            out.append(tuple(p.img_xy))
        else:
            out.append((float(p[0]), float(p[1])))
    return np.asarray(out, float).reshape(-1, 2)
