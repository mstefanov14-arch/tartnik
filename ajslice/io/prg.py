"""
ajslice.io.prg — parse an Optomec/VMTools .prg file and report what it will print.

The PRG is the ground truth for "1 AutoCAD entity == 1 feature". Each feature
is the block::

    PTP/ev (X,Y),x,y,gDblRapidSpeed        rapid to the start
    Start gIntSubBuffer,ShutterOpen;...    shutter open
    WAIT 0.01
    MSEG (X,Y),x,y                         start of the motion segment
    ARC2 (X,Y),cx,cy,angle_rad  |  LIN (X,Y),x,y   ...geometry...
    ENDS (X,Y)
    Start gIntSubBuffer,ShutterClose;...
    WAIT 0.01
    !Feature n                             TRAILING marker

``ARC2 (X,Y),cx,cy,a`` sweeps ``a`` radians (sign = direction) about centre
``(cx, cy)`` starting from the current position — so the radius is
``|MSEG start - first ARC2 centre|`` and the end point is the start rotated by ``a``.
Verified on fixtures/reference_prg (R15 pillars: r = 0.015; wavy wall: r = 0.05).
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Optional, Union

log = logging.getLogger(__name__)

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_R_PTP = re.compile(rf"^PTP\S*\s*\([^)]*\)\s*,\s*({_NUM})\s*,\s*({_NUM})")
_R_MSEG = re.compile(rf"^MSEG\s*\([^)]*\)\s*,\s*({_NUM})\s*,\s*({_NUM})")
_R_LIN = re.compile(rf"^LIN\S*\s*\([^)]*\)\s*,\s*({_NUM})\s*,\s*({_NUM})")
_R_ARC2 = re.compile(rf"^ARC2\s*\([^)]*\)\s*,\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})")
_R_FEAT = re.compile(r"^!Feature\s+(\d+)")
_R_HDR = re.compile(r"^!\s*([A-Za-z][A-Za-z ]*?)\s*:\s*(.*)$")
_EPS = 1e-5     # 5-dp print precision of the file


@dataclass
class PrgStats:
    """What a .prg file will do on the AJ300.  Distances in mm, angles in rad."""
    path: str = ""
    n_features: int = 0           # `!Feature n` markers
    n_arcs: int = 0               # ARC2 lines
    n_lin: int = 0                # LIN lines
    n_mseg: int = 0
    n_ptp: int = 0
    shutter_open: int = 0
    shutter_close: int = 0
    balanced: bool = True         # open == close == features
    has_stop: bool = False
    extents_mm: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)   # xmin,xmax,ymin,ymax
    dup_arc_endpoints: int = 0    # consecutive ARC2 whose END point repeats the previous end (zero-sweep)
    dup_arc_centres: int = 0      # consecutive ARC2 lines with identical centre x,y
    arc_radii_mm: Counter = field(default_factory=Counter)   # per feature: |MSEG − first ARC2 centre|
    pillars: dict = field(default_factory=dict)              # centre (x,y) → arc count (single-centre features)
    angles_rad: Counter = field(default_factory=Counter)     # ARC2 sweep values, 5 dp
    arcs_per_feature: Counter = field(default_factory=Counter)
    header: dict = field(default_factory=dict)               # 'Pitch', 'Length', 'Source File', ...
    problems: list[str] = field(default_factory=list)

    @property
    def dominant_radius_mm(self) -> Optional[float]:
        return self.arc_radii_mm.most_common(1)[0][0] if self.arc_radii_mm else None

    @property
    def n_pillars(self) -> int:
        return len(self.pillars)

    def to_dict(self) -> dict:
        """JSON-safe dict.  Not `dataclasses.asdict`: it rebuilds a Counter as
        `Counter(pairs)`, which counts the (key, value) tuples and garbles every count."""
        out: dict = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "pillars":
                v = {f"{k[0]},{k[1]}": n for k, n in v.items()}
            elif isinstance(v, dict):
                v = {(f"{k:g}" if isinstance(k, float) else str(k)): n for k, n in v.items()}
            elif isinstance(v, tuple):
                v = list(v)
            out[f.name] = v
        out["dominant_radius_mm"] = self.dominant_radius_mm
        out["n_pillars"] = self.n_pillars
        return out

    def summary(self) -> str:
        x0, x1, y0, y1 = self.extents_mm
        r = self.dominant_radius_mm
        return (f"{Path(self.path).name}: {self.n_features} features | {self.n_arcs} ARC2, {self.n_lin} LIN | "
                f"shutter {self.shutter_open}/{self.shutter_close} {'balanced' if self.balanced else 'UNBALANCED'} | "
                f"extents x {x0:.3f}..{x1:.3f} y {y0:.3f}..{y1:.3f} mm | "
                f"dominant arc r {r if r is None else f'{r:.4f} mm'} | "
                f"{self.n_pillars} single-centre pillar(s) | dup endpoints {self.dup_arc_endpoints}")


def _num(s: str):
    try:
        return float(s)
    except ValueError:
        return s


def parse_prg(path: Union[Path, str]) -> PrgStats:
    """Stream-parse a VMTools .prg (tolerant: unknown lines are ignored,
    decoding errors replaced)."""
    path = Path(path)
    st = PrgStats(path=str(path))
    xs: list[float] = []
    ys: list[float] = []
    pos: Optional[tuple[float, float]] = None       # current nozzle XY
    feat_start: Optional[tuple[float, float]] = None
    feat_centres: list[tuple[float, float]] = []
    prev_end: Optional[tuple[float, float]] = None
    prev_centre: Optional[tuple[float, float]] = None
    last_feat_no = 0
    in_header = True

    def track(x: float, y: float) -> None:
        xs.append(x)
        ys.append(y)

    def flush_feature() -> None:
        nonlocal feat_centres, prev_end, prev_centre
        if feat_centres:
            st.arcs_per_feature[len(feat_centres)] += 1
            if len(set(feat_centres)) == 1:
                key = (round(feat_centres[0][0], 4), round(feat_centres[0][1], 4))
                st.pillars[key] = st.pillars.get(key, 0) + len(feat_centres)
        feat_centres = []
        prev_end = prev_centre = None

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            s = raw.strip()
            if not s:
                continue
            if in_header and s.startswith("!"):
                m = _R_HDR.match(s)
                if m and not s.startswith("!Feature"):
                    st.header[m.group(1).strip()] = _num(m.group(2).strip())
                continue
            if m := _R_PTP.match(s):
                in_header = False
                st.n_ptp += 1
                pos = (float(m[1]), float(m[2]))
                track(*pos)
            elif m := _R_MSEG.match(s):
                st.n_mseg += 1
                pos = (float(m[1]), float(m[2]))
                feat_start = pos
                track(*pos)
            elif m := _R_ARC2.match(s):
                st.n_arcs += 1
                cx, cy, a = float(m[1]), float(m[2]), float(m[3])
                st.angles_rad[round(a, 5)] += 1
                if not feat_centres and feat_start is not None:
                    st.arc_radii_mm[round(math.hypot(feat_start[0] - cx, feat_start[1] - cy), 4)] += 1
                if prev_centre is not None and abs(prev_centre[0] - cx) < _EPS and abs(prev_centre[1] - cy) < _EPS:
                    st.dup_arc_centres += 1
                feat_centres.append((cx, cy))
                prev_centre = (cx, cy)
                if pos is not None:
                    dx, dy = pos[0] - cx, pos[1] - cy
                    end = (cx + dx * math.cos(a) - dy * math.sin(a), cy + dx * math.sin(a) + dy * math.cos(a))
                    if prev_end is not None and abs(end[0] - prev_end[0]) < _EPS and abs(end[1] - prev_end[1]) < _EPS:
                        st.dup_arc_endpoints += 1
                    prev_end = end
                    pos = end
                    track(*end)
            elif m := _R_LIN.match(s):
                st.n_lin += 1
                pos = (float(m[1]), float(m[2]))
                prev_end = pos
                track(*pos)
            elif m := _R_FEAT.match(s):
                st.n_features += 1
                n = int(m[1])
                if n != last_feat_no + 1:
                    st.problems.append(f"feature numbering jump {last_feat_no} → {n}")
                last_feat_no = n
                flush_feature()
            elif "ShutterOpen" in s:
                st.shutter_open += 1
            elif "ShutterClose" in s:
                st.shutter_close += 1
            elif s.upper() == "STOP":
                st.has_stop = True
    flush_feature()

    if xs:
        st.extents_mm = (min(xs), max(xs), min(ys), max(ys))
    st.balanced = (st.shutter_open == st.shutter_close == st.n_features)
    if st.shutter_open != st.shutter_close:
        st.problems.append(f"shutter open {st.shutter_open} != close {st.shutter_close}")
    if st.n_ptp != st.n_features:
        st.problems.append(f"{st.n_ptp} PTP rapids but {st.n_features} feature markers")
    if not st.has_stop:
        st.problems.append("no STOP at end of file")
    if st.dup_arc_endpoints:
        st.problems.append(f"{st.dup_arc_endpoints} duplicated consecutive ARC2 end points (CAD-export defect)")
    log.info("parse_prg: %s", st.summary())
    return st


def expected_features(predicted: int, cal_box_kept: bool = False) -> int:
    """PRG features to expect from a .lsp header's predicted count (geometry only).

    v1.6 (M7, process rule): the calibration box prints — VMTools converts its closed polyline into exactly one
    more feature; its text does not print.  (Before 1.6 the CALIB_BOX layer was frozen before the VMTools run.)
    """
    if predicted < 0:
        raise ValueError(f"predicted feature count must be >= 0, got {predicted}")
    return int(predicted) + (1 if cal_box_kept else 0)


def compare_prediction(predicted: int, stats: PrgStats, cal_box_kept: bool = False) -> str:
    """One-line verdict for 'predicted == actual' after the VMTools extension (in AutoCAD) wrote the .prg.

    `predicted` is the geometry-only count printed in the .lsp header; `cal_box_kept`
    adds the one CALIB_BOX feature.  The verdict starts with "OK" or "MISMATCH".
    """
    expected = expected_features(predicted, cal_box_kept)
    label = f"predicted {predicted}" + (" + 1 CALIB_BOX (the box prints)" if cal_box_kept else "")
    actual = stats.n_features
    if actual == expected:
        return f"OK: PRG has {actual} features == {label}" + (f" = {expected}" if cal_box_kept else "")
    diff = actual - expected
    msg = f"MISMATCH: expected {expected} ({label}), PRG has {actual} ({diff:+d})"
    if expected > 0 and actual % expected == 0 and actual:
        msg += f" — exactly {actual // expected}x: passes/copies counted differently?"
    elif expected > 0 and actual and expected % actual == 0:
        msg += f" — exactly 1/{expected // actual}: copies missing (ssget layer filter?)"
    elif diff == 1 and not cal_box_kept:
        msg += " — exactly +1: does the design have the calibration box? It prints one feature (then pass --cal-box-kept)"
    elif diff == -1 and cal_box_kept:
        msg += " — exactly −1: the calibration box did not print, or the design has none (drop --cal-box-kept)"
    elif abs(diff) <= 2:
        msg += " — off by the calibration box / label furniture?"
    return msg
