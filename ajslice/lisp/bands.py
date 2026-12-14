"""
ajslice.lisp.bands — split a BuildPlan into sequential print bands.

Why bands exist (see the CriticalAngle_Sweep_B1..B4 fixtures): a tall pillar
print is run as several .lsp/.prg files so the operator can, between files,
(1) change the VMTools scan speed (global per PRG, fact 5), (2) taper the
droplet (ArcR) and (3) RAISE the nozzle Z to hold the standoff as the
structure grows.  A band may also be cut purely to give the nozzle a declog
break (`split_by_feature_budget`).

Every band keeps the GLOBAL layer index k and ABSOLUTE XY — band files never
re-centre, and per-column dx is constant across bands (fact 6; only the arc
radius tapers).  `emit_lisp(band=...)` enforces that; this module only decides
where the cuts go and writes the operator's run sheet.

Z-raise = k_start × layer height, read as an ABSOLUTE offset from the band-1
datum (checkpoint 1 — stays [VERIFY] on the machine).  The run-sheet checklist
wording is the `BAND_CHECKLIST` constant (checkpoint 1, confirmed as used
2026-10-23 19:57) — reuse it, do not retype it.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence, Union

from ..model import BandSpec, BuildPlan, deposit_reads_bead_width, record_names
from .emit import (ARC_R_RULE, ARC_R_RULE_NAMED, BAND_CHECKLIST, BAND_CHECKLIST_MARKER, CAL_BOX_LINE, CAL_BOX_MARKERS,
                   CHECKPOINT1_SRC, LAB_ROUTE, NO_CAL_BOX_LINE, Z_RAISE_DATUM, EmitResult, bead_width_text, check_lines,
                   drawn_arc_radii, emit_lisp, format_arc_r, format_band_checklist, new_drawing_line,
                   slice_report_lines)

log = logging.getLogger(__name__)

ScalarOrList = Union[None, float, str, Sequence]

#: v1.6 (M7: the calibration box prints, but the text does not): the run sheet's count line for
#: a file with the calibration box — it replaces the 2026-10-23 convention of freezing CALIB_BOX before VMTools
#: (Tartnik 1.7a A10) the sentence's first clause; one band adds ONE_BAND_CAL_BOX_TAIL (the 1.6 line, unchanged), several
#: bands add MARK_ONCE_TAIL
CAL_BOX_PRINTS_LINE = "the calibration box prints as one more feature and its text does not"
ONE_BAND_CAL_BOX_TAIL = ", so each band's .prg holds the predicted count + 1."
#: Tartnik 1.7a A10 (the calibration mark is printed once, on the first layer of the whole print): with several files (bands, multi-material segments or runs) only file 1 draws the mark
MARK_ONCE_TAIL = ("; it is drawn only in file 1 (printed once, on the first layer "
                  "of the print), so file 1's .prg holds the predicted count + 1 and every later file's .prg holds the "
                  "predicted count; XY of every later file is found on the mark file 1 printed.")
#: The words of a later file: its header (`later_file_plan`) and the step before it on the run sheet
MARK_FIND_XY = "find XY on the calibration mark printed by file 1"
MARK_LATER_HEADER = ("CALIBRATION MARK: not drawn in this file - it was printed once, by file 1 ({first}), and XY is "
                     "found on it: " + MARK_FIND_XY)

__all__ = ["BAND_CHECKLIST", "BandEmit", "emit_bands", "format_band_checklist", "later_file_plan", "make_bands",
           "run_sheet", "split_by_feature_budget", "validate_bands"]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _expand(label: str, value: ScalarOrList, n: int, default) -> list:
    """None → n defaults; scalar → repeated; sequence → must have length n."""
    if value is None:
        return [default] * n
    if isinstance(value, (int, float, str)):
        return [value] * n
    vals = list(value)
    if len(vals) != n:
        raise ValueError(f"{label}: expected {n} values (one per band), got {len(vals)}")
    return vals


def later_file_plan(plan: BuildPlan, first_file: str) -> BuildPlan:
    """The plan a LATER file of a print (band 2…, multi-material file 2…) is written from: the same plan without the
    calibration mark (printed once, on the first layer of the print) and with a header line that
    names file 1 as where XY is found.  A plan with no mark is returned as it is (there is nothing to find XY on)."""
    import copy
    if not plan.cal_box_mm:
        return plan
    q = copy.copy(plan)
    q.cal_box_mm = None
    line = MARK_LATER_HEADER.format(first=first_file)
    # the header prints `scale_note` right after the feature-count lines; the mark's line goes first, on its own line
    q.scale_note = line + ("\n;   " + plan.scale_note if plan.scale_note else "")
    return q


def mark_find_step(n: int, first_file: str) -> str:
    """The run-sheet step before a later file: where XY is found."""
    return f"{n}) {MARK_FIND_XY} (`{first_file}`); it is not drawn again"


def _specs_from_bounds(plan: BuildPlan, bounds: list[tuple[int, int]], speeds: ScalarOrList,
                       droplets_um: ScalarOrList, z_raise: bool, notes: ScalarOrList) -> list[BandSpec]:
    p = plan.profile
    n = len(bounds)
    speeds_l = [float(s) for s in _expand("speeds", speeds, n, p.scan_speed_mm_s)]
    drops_l = [float(d) for d in _expand("droplets_um", droplets_um, n, p.arc_diameter_um)]
    notes_l = [str(x) for x in _expand("notes", notes, n, "")]
    for i, (s, d) in enumerate(zip(speeds_l, drops_l)):
        if s <= 0 or d <= 0:
            raise ValueError(f"band {i + 1}: speed and droplet must be > 0 (got {s}, {d})")
    out: list[BandSpec] = []
    for i, (k0, k1) in enumerate(bounds):
        out.append(BandSpec(index=i + 1, k_start=k0, k_end=k1, arc_diameter_um=drops_l[i],
                            scan_speed_mm_s=speeds_l[i],
                            z_raise_um=(k0 * p.layer_height_um) if z_raise else 0.0,
                            note=notes_l[i]))
    return out


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def make_bands(plan: BuildPlan, *, n_bands: Optional[int] = None, layers_per_band: Optional[int] = None,
               speeds: ScalarOrList = None, droplets_um: ScalarOrList = None, z_raise: bool = True,
               notes: ScalarOrList = None) -> list[BandSpec]:
    """Equal layer splits.  Give exactly one of `n_bands` / `layers_per_band`.

    With `n_bands` the last band takes the remainder (203 layers / 4 → 50,50,50,53).
    `speeds` (mm/s) and `droplets_um` are per-band lists of length n, or a scalar,
    or None (= profile value).  `z_raise_um = k_start × layer_height_um` when
    `z_raise` (holds the standoff as the structure grows); 0 otherwise.
    """
    n_layers = plan.n_layers
    if n_layers <= 0:
        raise ValueError("plan has no layers to band")
    if (n_bands is None) == (layers_per_band is None):
        raise ValueError("give exactly one of n_bands or layers_per_band")
    if n_bands is not None:
        if not 1 <= n_bands <= n_layers:
            raise ValueError(f"n_bands must be in 1..{n_layers}, got {n_bands}")
        base = n_layers // n_bands
        bounds = [(i * base, (i + 1) * base) for i in range(n_bands)]
        bounds[-1] = (bounds[-1][0], n_layers)
    else:
        if layers_per_band < 1:
            raise ValueError("layers_per_band must be ≥ 1")
        bounds = [(k, min(k + layers_per_band, n_layers)) for k in range(0, n_layers, layers_per_band)]
    bands = _specs_from_bounds(plan, bounds, speeds, droplets_um, z_raise, notes)
    log.info("make_bands: %d layers → %d bands %s", n_layers, len(bands),
             [(b.k_start, b.k_end) for b in bands])
    return bands


def split_by_feature_budget(plan: BuildPlan, max_features: int, *, speeds: ScalarOrList = None,
                            droplets_um: ScalarOrList = None, z_raise: bool = True) -> list[BandSpec]:
    """Cut at layer boundaries so each band's predicted features ≤ `max_features`
    (declog breaks).  Greedy from k=0; for each band the largest k_end with
    `plan.predicted_features(k0, k_end) ≤ budget` is found by bisection (the
    count is monotone in k_end).  A single layer that alone exceeds the budget
    still becomes a one-layer band (logged as a warning) — a layer cannot be split.
    """
    if max_features < 1:
        raise ValueError("max_features must be ≥ 1")
    n_layers = plan.n_layers
    if n_layers <= 0:
        raise ValueError("plan has no layers to band")
    bounds: list[tuple[int, int]] = []
    k0 = 0
    while k0 < n_layers:
        lo, hi = k0 + 1, n_layers          # feasible k_end in [lo, hi]
        while lo < hi:                      # largest k_end with count ≤ budget
            mid = (lo + hi + 1) // 2
            if plan.predicted_features(k0, mid) <= max_features:
                lo = mid
            else:
                hi = mid - 1
        k1 = lo
        n = plan.predicted_features(k0, k1)
        if n > max_features:
            log.warning("layer k=%d alone predicts %d features > budget %d; kept as a one-layer band",
                        k0, n, max_features)
        bounds.append((k0, k1))
        k0 = k1
    log.info("split_by_feature_budget(%d): %d bands", max_features, len(bounds))
    return _specs_from_bounds(plan, bounds, speeds, droplets_um, z_raise, None)


def validate_bands(plan: BuildPlan, bands: Sequence[BandSpec]) -> list[str]:
    """Contiguity / coverage / Z-raise sanity checks. Returns problem strings.

    Z-raise must be either 0 for every band (`z_raise=False`) or exactly
    k_start × layer height for every band (absolute from the band-1 datum).
    """
    probs: list[str] = []
    if not bands:
        return ["no bands"]
    if bands[0].k_start != 0:
        probs.append(f"first band starts at k={bands[0].k_start}, not 0")
    if bands[-1].k_end != plan.n_layers:
        probs.append(f"last band ends at k={bands[-1].k_end}, plan has {plan.n_layers} layers")
    for a, b in zip(bands, bands[1:]):
        if a.k_end != b.k_start:
            probs.append(f"gap/overlap between band {a.index} (ends {a.k_end}) and {b.index} (starts {b.k_start})")
        if b.z_raise_um < a.z_raise_um:
            probs.append(f"band {b.index} Z raise {b.z_raise_um} < band {a.index} {a.z_raise_um}")
    for b in bands:
        if b.k_end <= b.k_start:
            probs.append(f"band {b.index} is empty ({b.k_start}..{b.k_end})")
    lh = plan.profile.layer_height_um
    if any(b.z_raise_um for b in bands):
        for b in bands:
            want = b.k_start * lh
            if abs(b.z_raise_um - want) > 1e-6:
                probs.append(f"band {b.index} Z raise {b.z_raise_um:g} µm != k_start {b.k_start} × "
                             f"layer height {lh:g} µm = {want:g} µm")
    return probs


@dataclass
class BandEmit:
    """Return type of `emit_bands`.

    Behaves like `list[EmitResult]` (iteration, `len`, indexing) so callers that
    expect a list keep working, and additionally carries the run sheet
    (`runsheet_path`, `runsheet` text).
    """
    results: list[EmitResult]
    runsheet_path: Path
    runsheet: str

    def __iter__(self) -> Iterator[EmitResult]:
        return iter(self.results)

    def __len__(self) -> int:
        return len(self.results)

    def __getitem__(self, i):
        return self.results[i]

    @property
    def paths(self) -> list[Path]:
        return [r.path for r in self.results]

    @property
    def predicted_features(self) -> int:
        return sum(r.predicted_features for r in self.results)


def emit_bands(plan: BuildPlan, out_dir: Union[Path, str], bands: Sequence[BandSpec],
               name: Optional[str] = None, slice_report: Optional[dict] = None) -> BandEmit:
    """Write `<name>_B<i>.lsp` for every band plus `<name>_runsheet.md`.

    `slice_report` (optional, `SliceResult.summary()`) adds the slicer's drop / hole counts to every
    band header and the run sheet."""
    name = name or plan.name
    out_dir = Path(out_dir)
    probs = validate_bands(plan, bands)
    for pr in probs:
        log.warning("emit_bands: %s", pr)
    results = []
    for i, b in enumerate(bands):
        # Tartnik 1.7a A10: the calibration mark is drawn by the first band's file only
        q = plan if i == 0 else later_file_plan(plan, results[0].path.name)
        results.append(emit_lisp(q, out_dir, name=f"{name}_{b.label}", band=b, n_bands=len(bands),
                                 slice_report=slice_report))
    sheet = run_sheet(plan, bands, results, name=name, slice_report=slice_report)
    sheet_path = out_dir / f"{name}_runsheet.md"
    sheet_path.write_text(sheet, encoding="utf-8")
    log.info("emit_bands: %d files + %s (total predicted features %d)",
             len(results), sheet_path.name, sum(r.predicted_features for r in results))
    return BandEmit(results, sheet_path, sheet)


def z_step_text(bands: Sequence[BandSpec], i: int) -> str:
    """v1.6 (M8): band i's Z raise less the band before's, "+67" (µm, ours); "datum" for the first band."""
    if i <= 0:
        return "datum"
    return f"+{bands[i].z_raise_um - bands[i - 1].z_raise_um:g}"


def prg_count_step(predicted: int, cal_box: bool) -> str:
    """v1.6 (M7: the calibration box prints, but the text does not): step 3 of a band's
    checklist — the features its .prg should hold, and the two ways to check them (the app's Export sheet, the CLI)."""
    n = int(predicted)
    if cal_box:
        return (f"3) confirm feature count = predicted {n} (ours) + 1 calibration box = {n + 1} in the .prg (the box "
                f"prints, its text does not) — check it in Tartnik's Export sheet (Check a .prg) or with "
                f"`python3 -m ajslice.cli prg-check <file.prg> --expect {n} --cal-box-kept`")
    return (f"3) confirm feature count = predicted {n} (ours) — check it in Tartnik's Export sheet (Check a .prg) or "
            f"with `python3 -m ajslice.cli prg-check <file.prg> --expect {n}`")


def run_sheet(plan: BuildPlan, bands: Sequence[BandSpec], results: Sequence[EmitResult],
              name: Optional[str] = None, slice_report: Optional[dict] = None) -> str:
    """Operator's markdown run sheet: route, provenance, one table row + one checklist per band.

    Never mentions any export other than the lab route (AutoCAD → APPLOAD → command →
    VMTools extension → .prg).  Our calculations (predicted features, Z-raise schedule, lean /
    overlap results, slice report) are labelled "(ours)".  The ArcR column is the radius each
    file DRAWS (min–max over its columns).
    """
    p = plan.profile
    name = name or plan.name
    lh = p.layer_height_um
    total = sum(r.predicted_features for r in results)
    n = len(bands)
    L: list[str] = []
    L.append(f"# {name} — band run sheet")
    L.append("")
    L.append(f"generated by ajslice | {n} bands | nozzle {p.nozzle_um} ({p.preset_label or 'no preset label'}) | "
             f"layer height {lh:g} µm **[ASSUMED] estimate** | {plan.n_layers} layers ≈ "
             f"{plan.n_layers * lh:g} µm tall (from the estimate) | total predicted PRG features {total} "
             "(geometry only) (ours)")
    L.append("")
    L.append(f"**Lab route:** {LAB_ROUTE}")
    L.append("")
    L.append(f"**Checklist** {BAND_CHECKLIST_MARKER}: {format_band_checklist(name, n)}")
    L.append("")
    from .order import drawn_passes                    # alternate starts draw copy passes out: no copy in AutoCAD
    L.append(f"**New drawing per band file:** {new_drawing_line(1 if drawn_passes(plan) else plan.passes)}.")
    L.append("")
    L.append("**Run bands IN ORDER B1 → B%d.  *** ABSOLUTE ORIGIN PRESERVED *** all bands share XY 0,0 "
             "and GLOBAL k: never re-centre the drawing, never move the substrate between bands. "
             "RAISE Z is %s — not cumulative.**" % (n, Z_RAISE_DATUM))
    L.append("")
    L.append("**Feature count:** predicted = geometry only; "
             + ((CAL_BOX_PRINTS_LINE + (ONE_BAND_CAL_BOX_TAIL if n == 1 else MARK_ONCE_TAIL)) if plan.cal_box_mm
                else NO_CAL_BOX_LINE + "."))
    L.append("")
    if getattr(plan, "reference_set", None) is not None:     # one reference set per band file (ajslice.refset)
        from ..refset import REF_LAYER, REF_PILLAR_ID, REF_WALL_ID
        L.append(f"**Reference set:** every band file carries its own {REF_PILLAR_ID} (pillar) and {REF_WALL_ID} "
                 f"(wall) on layer {REF_LAYER}, on its own layers, band i in slot i beside the part; they are counted "
                 f"in each band's predicted features (ours). Measure them in `{name}_reference.csv`.")
        L.append("")
    L.append("**Process values and provenance** (critical angle "
             f"{p.critical_angle_deg:g}° from the substrate"
             + ("" if "critical_angle_deg" in p.user_supplied else " [ASSUMED: default, not user-supplied]")
             + f"; arc diameter {p.arc_diameter_um:g} µm"
             + (" user-supplied" if "arc_diameter_um" in p.user_supplied else " from the preset")
             + f"; {bead_width_text(p)}"
             + ("; the deposit sizes read the bead width" if deposit_reads_bead_width(p) else "")
             + f"; user-supplied: {', '.join(record_names(p.user_supplied)) if p.user_supplied else 'none'}):")
    L.append("")
    for ln in p.provenance_lines(named=True):
        L.append(f"- {ln}")
    L.append("")
    # v1.6 (M8): each band gives its height above the band-1 datum (the
    # absolute one, first) and its step from the band before
    L.append(f"| band | file | layers (k) | height µm (est., ours) | arc diameter µm | ArcR mm (drawn) | speed mm/s | "
             f"RAISE Z µm (ours; {Z_RAISE_DATUM}) | step from the band before µm (ours) | predicted features (ours) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for i, (b, r) in enumerate(zip(bands, results)):
        L.append(f"| {b.index} | {r.path.name} | {b.k_start}–{b.k_end - 1} | "
                 f"{b.k_start * lh:g}–{b.k_end * lh:g} | {b.arc_diameter_um:g} | {format_arc_r(drawn_arc_radii(plan, b))} | "
                 f"{b.scan_speed_mm_s:g} | +{b.z_raise_um:g} | {z_step_text(bands, i)} | {r.predicted_features} |")
    L.append("")
    L.append("ArcR = the arc radius each band file draws (min–max over its pillar columns; n/a = no pillar Arcs): "
             + (f"{ARC_R_RULE_NAMED}" if plan.layers else "parametric radius as generated (default arc diameter / 2)")
             + ", scaled by band arc diameter / arc diameter in a tapered band; per-column dx is the same in every band. "
             f"Z raise (ours) = k_start × the {lh:g} µm layer-height estimate [ASSUMED].")
    L.append("")
    rep = slice_report_lines(plan, None, slice_report)
    if rep:
        L.append("**Slice report (ours):**")
        L.append("")
        L += [f"- {ln}" for ln in rep]
        L.append("")
    L.append(f"**Checks (ours)** — lean / SUPPORT from the {lh:g} µm layer-height estimate [ASSUMED]:")
    L.append("")
    L += [f"- {ln}" for ln in check_lines(plan, None, where="in the part")]
    L.append("")
    L.append("## Step checklist")
    L.append("")
    for i, (b, r) in enumerate(zip(bands, results)):
        cmd = r.path.stem
        L.append(f"### Band {b.index} — {r.path.name}" + (f"  ({b.note})" if b.note else ""))
        L.append("0) open a NEW, empty drawing for this band file (see the note above) [VERIFY in AutoCAD]")
        L.append(f"1) APPLOAD `{r.path.name}` → type `{cmd}`, Enter")
        L.append("2) run the VMTools extension in AutoCAD → .prg")
        L.append(prg_count_step(r.predicted_features, bool(plan.cal_box_mm) and i == 0))
        L.append(f"4) set scan speed {b.scan_speed_mm_s:g} mm/s (focus ratio {p.focus_ratio:g})")
        j = 5
        if i and plan.cal_box_mm:                  # Tartnik 1.7a A10: the mark is file 1's only
            L.append(mark_find_step(j, results[0].path.name))
            j += 1
        L.append(f"{j}) RAISE nozzle Z by +{b.z_raise_um:g} µm — {Z_RAISE_DATUM}"
                 + ("  (band 1: datum — no raise)" if b.index == 1 else "")
                 + (f"; step from band {bands[i - 1].index}: {z_step_text(bands, i)} µm (ours)" if i else ""))
        L.append(f"{j + 1}) run")
        L.append("")
    L.append("ORIGIN PRESERVED — do not re-zero XY between bands.")
    L.append("")
    L.append(f"_Conventions: {CHECKPOINT1_SRC}. Layer height, Z-raise datum and unmeasured preset values keep "
             "their markers above._")
    return "\n".join(L) + "\n"
