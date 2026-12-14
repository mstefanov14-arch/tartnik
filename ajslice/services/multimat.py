"""
ajslice.services.multimat — pure-Python multi-material service layer (By-Height and By-Body).

Wraps ``ajslice.multimat`` (AJ-MM1, ``--segments``) and ``ajslice.multimat_bodies`` (AJ-MM2, ``--bodies``)
for desktop GUI and headless callers without any PySide6/Qt dependency.
"""
from __future__ import annotations

import io
import json
import shlex
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from .. import multimat as MM
from .. import multimat_bodies as MB
from ..cli import preset_notices
from ..model import NOZZLE_PRESETS, PRESET_ERROR, PresetTableError
from ..multimat import Segment, SegmentError, SegmentSpec
from ..multimat_bodies import Body, BodyError
from ..pipeline import safe_command_name
from ..progress import CancelToken, Cancelled
from ..rules.constraints import validate_name


# --------------------------------------------------------------------------- #
# presets & naming helpers
# --------------------------------------------------------------------------- #
#: the three values a preset must carry to be sliced here, with the words the app uses for them
PRESET_VALUES: tuple[tuple[str, str], ...] = (("critical_angle_deg", "critical angle"), ("arc_diameter_um", "arc diameter"),
                                              ("layer_height_um", "layer height"))


def _value(entry: dict, key: str) -> Optional[float]:
    v = (entry or {}).get(key)
    return None if v is None else float(v)


def available_presets() -> list[dict[str, Any]]:
    """Return available presets from ``NOZZLE_PRESETS`` sorted with string IDs first, then numeric.

    A value the preset table does not hold is ``None`` (shown as "—"): no typical value stands in for it."""
    if PRESET_ERROR:
        raise PresetTableError(PRESET_ERROR)
    out: list[dict[str, Any]] = []
    keys = sorted(NOZZLE_PRESETS.keys(), key=lambda k: (0 if isinstance(k, str) else 1, str(k)))
    for k in keys:
        entry = NOZZLE_PRESETS[k] or {}
        out.append({
            "id": str(k),
            "label": str(entry.get("label", k)),
            "layer_height_um": _value(entry, "layer_height_um"),
            "critical_angle_deg": _value(entry, "critical_angle_deg"),
            "arc_diameter_um": _value(entry, "arc_diameter_um"),
        })
    return out


def preset_values_text(preset: dict[str, Any]) -> str:
    """One line for a preset row of `available_presets`: its three values, "—" for one the table does not hold."""
    def f(key: str, unit: str) -> str:
        v = preset.get(key)
        return "—" if v is None else f"{float(v):g}{unit}"
    return (f"critical angle {f('critical_angle_deg', '°')} · arc diameter {f('arc_diameter_um', ' µm')} · "
            f"layer height {f('layer_height_um', ' µm')}")


def missing_preset_values(profile_ref: str) -> list[str]:
    """The values (in plain words) that the preset `profile_ref` does not hold in its preset table; [] when it holds
    all three, and [] for a reference that does not resolve (that error is reported where the reference is read)."""
    try:
        _prof, entry = MM.resolve_profile(str(profile_ref))
    except Exception:
        return []
    return [words for key, words in PRESET_VALUES if (entry or {}).get(key) is None]


#: the missing values that may be sliced at the value the command line uses for them, once the user accepts it: the
#: critical angle, which `ajslice multi` takes from the profile's default and marks "(default) — [ASSUMED]" in its own
#: notice (`cli.preset_notices`). A missing droplet or layer height is refused: the sheet asks for no such value.
ASSUMABLE: tuple[str, ...] = ("critical_angle_deg",)


@dataclass
class PresetGap:
    """One value a used preset does not hold: `assumed` is the value `ajslice multi` slices with (None when the sheet
    may not use it — then the preset is refused)."""
    ref: str
    field: str
    words: str
    assumed: Optional[float]

    def accept_text(self) -> str:
        return f"Use the assumed {self.words} of {self.assumed:g}{'°' if self.field == 'critical_angle_deg' else ' µm'}"


def check_preset_values(profile_refs: Sequence[str], values: Optional[dict] = None) -> list[PresetGap]:
    """What the used presets do not hold in their preset table, one `PresetGap` each (no refusal here: the caller asks
    the user, see `require_preset_values`). No typical value is put in place of a missing one without the user's yes.
    A value given for every ink in `values` (the user's, see `multimat.user_values`) is no gap."""
    out: list[PresetGap] = []
    given = {k for k, v in dict(values or {}).items() if v is not None}
    for ref in dict.fromkeys(str(r) for r in profile_refs if r):
        try:
            prof, entry = MM.resolve_profile(ref)
        except Exception:
            continue                              # an unknown reference is reported where it is read
        for key, words in PRESET_VALUES:
            if key not in given and (entry or {}).get(key) is None:
                out.append(PresetGap(ref, key, words, float(getattr(prof, key)) if key in ASSUMABLE else None))
    return out


def preset_gap_message(gaps: Sequence[PresetGap], accepted: Sequence[str] = ()) -> Optional[str]:
    """The plain refusal for the gaps not covered by `accepted` (fields the user accepted the assumed value of), or
    None when nothing stops the slice."""
    for g in gaps:
        if g.assumed is None:
            return (f"Preset {g.ref} has no {g.words} in the preset table, so it cannot be sliced here: no typical "
                    "value is put in its place. Choose a preset that has it.")
    for g in gaps:
        if g.field not in accepted:
            return (f"Preset {g.ref} has no {g.words} in the preset table. The command line slices it at "
                    f"{g.assumed:g}{'°' if g.field == 'critical_angle_deg' else ' µm'} (assumed): tick "
                    f"\"{g.accept_text()}\" to slice with it.")
    return None


def require_preset_values(profile_refs: Sequence[str], accepted: Sequence[str] = (),
                          values: Optional[dict] = None) -> list[PresetGap]:
    """`check_preset_values`, then `SegmentError` with the plain message when a gap is not accepted."""
    gaps = check_preset_values(profile_refs, values)
    msg = preset_gap_message(gaps, accepted)
    if msg:
        raise SegmentError(msg)
    return gaps


def default_preset_ref(current: Any = None) -> str:
    """The preset the multi-material sheet starts with: `current` (the preset the main window has) when it is in the
    table, else the first preset of the table (``NOZZLE_PRESETS`` in its file order). Nothing is tuned to one ink."""
    if current is not None and str(current).strip():
        for k in NOZZLE_PRESETS:
            if str(k) == str(current).strip():
                return str(k)
    if not NOZZLE_PRESETS:
        return "300"
    return str(next(iter(NOZZLE_PRESETS)))


def default_slice_settings(
    *,
    fill: str = "auto",
    passes: int = 1,
    cal_box: bool = False,
    keep_fillets: bool = False,
    thin: str = "widen",
    growth: str = "auto",
    order: str = "nearest",
    edge: str = "auto",
) -> dict[str, Any]:
    """Return slice settings matching ``cli._slice_settings`` defaults."""
    return {
        "fill": fill,
        "passes": int(passes or 1),
        "cal_box_mm": 10.0 if cal_box else None,
        "square_fillets": not keep_fillets,
        "thin": thin,
        "growth": growth,
        "order": order,
        "edge": edge,
    }


def derived_name(stl_path: str | Path) -> str:
    """Derive a legal AutoLISP command stem from ``stl_path`` (matching ``cli._derived_name``)."""
    p = Path(stl_path)
    name = safe_command_name(p.stem)
    probs = validate_name(name)
    if probs:
        raise ValueError(
            f"cannot derive a legal command name from file name '{p.name}' "
            f"(got '{name}': {'; '.join(probs)})"
        )
    return name


def validate_multi_stems(name: str, stems: Sequence[str] = ()) -> tuple[Optional[str], Optional[str]]:
    """Validate ``name`` and every generated file stem (``<name>_S<i>`` / ``<name>_R<i>``).

    Returns ``(None, None)`` when all stems are valid, or ``(error_message, legal_suggestion)`` matching
    ``cli._check_multi_stems``.
    """
    check_list = list(stems) if stems else [name]
    for st in check_list:
        probs = validate_name(st)
        if probs:
            longest = max((len(x) - len(name) for x in check_list), default=0)
            legal = safe_command_name(name)[: max(1, 48 - longest)]
            msg = (
                "output name "
                + "; ".join(probs)
                + f" — each file's name is the command typed in AutoCAD; try {legal}"
            )
            return msg, legal
    return None, None


def check_multi_stems(name: str, stems: Sequence[str] = ()) -> None:
    """Strict stem validation raising ``ValueError`` if any stem is illegal."""
    err, _legal = validate_multi_stems(name, stems)
    if err:
        raise ValueError(err)


# --------------------------------------------------------------------------- #
# cooperative cancellation & progress bridge
# --------------------------------------------------------------------------- #
def _check_cancel(cancel_token: Any) -> None:
    if cancel_token is not None:
        cancel_token.check()


def _wrap_progress(progress: Optional[Callable[[Any], None]], cancel_token: Any):
    if progress is None and cancel_token is None:
        return None

    def _cb(ev: Any) -> None:
        _check_cancel(cancel_token)
        if progress is not None:
            progress(ev)

    return _cb


def _validate_scale_args(target_height_mm: Optional[float], scale: Optional[float]) -> None:
    if target_height_mm is not None and float(target_height_mm) <= 0:
        raise ValueError(f"target height must be > 0 (got {target_height_mm:g} mm)")
    if scale is not None and float(scale) <= 0:
        raise ValueError(f"scale must be > 0 (got {scale:g})")
    if target_height_mm is not None and scale is not None:
        raise ValueError("give target height or scale, not both")


# --------------------------------------------------------------------------- #
# dataclasses: inspection, planning, execution results
# --------------------------------------------------------------------------- #
@dataclass
class PreparedModelInfo:
    stl_path: Path
    source_name: str
    prepared: tuple[Any, str]
    height_um: float
    size_um: tuple[float, float, float]
    scale_note: str
    derived_name: str


@dataclass
class HeightPreview:
    valid: bool
    segments: list[Segment] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    total_layers: int = 0
    total_height_um: float = 0.0
    model_height_um: float = 0.0
    stems: list[str] = field(default_factory=list)
    error: Optional[str] = None
    preset_notices: list[str] = field(default_factory=list)


@dataclass
class BodyInfo:
    number: int
    closed: bool
    shells: int
    size_um: tuple[float, float, float]
    x_um: tuple[float, float]
    y_um: tuple[float, float]
    z_um: tuple[float, float]
    volume_um3: Optional[float]
    centre_um: tuple[float, float, float]
    faces: int
    empty: bool = False            # an empty shell (no volume): not offered, never sliced (`multimat_bodies.is_empty`)


@dataclass
class BodiesInspection:
    stl_path: Path
    source_name: str
    loaded: tuple[Any, list[Body]]
    scale_note: str
    bodies: list[BodyInfo]
    table_md: str
    derived_name: str
    assignments: dict[int, str] = field(default_factory=dict)
    moves: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    error: Optional[str] = None


@dataclass
class GeneratedFile:
    name: str
    kind: str
    size_bytes: int
    data: bytes


@dataclass
class CheckBadge:
    severity: str                  # "ok" | "warn" | "fail" | "info"
    title: str
    detail: str


@dataclass
class HeightSliceOutcome:
    mode: str
    name: str
    stl_path: Path
    source_name: str
    model_height_um: float
    segments: list[Segment]
    results: list[MM.SegmentResult]
    interfaces: list[MM.Interface]
    notes: list[str]
    run_sheet_md: str
    summary_dict: dict[str, Any]
    files: list[GeneratedFile]
    badges: list[CheckBadge]
    fails: int
    warns: int
    cli_command: str

    def write_folder(self, out_dir: str | Path, *, demo_note: str = "") -> list[Path]:
        return export_multimat_folder(self, out_dir, demo_note=demo_note)

    def to_zip_bytes(self, *, demo_note: str = "") -> bytes:
        return write_multimat_zip(self, demo_note=demo_note)


@dataclass
class BodySliceOutcome:
    mode: str
    name: str
    stl_path: Path
    source_name: str
    outcome: MB.Outcome
    run_sheet_md: str
    summary_dict: dict[str, Any]
    files: list[GeneratedFile]
    badges: list[CheckBadge]
    fails: int
    warns: int
    cli_command: str

    def write_folder(self, out_dir: str | Path, *, demo_note: str = "") -> list[Path]:
        return export_multimat_folder(self, out_dir, demo_note=demo_note)

    def to_zip_bytes(self, *, demo_note: str = "") -> bytes:
        return write_multimat_zip(self, demo_note=demo_note)


# --------------------------------------------------------------------------- #
# model loading & live validation / planning
# --------------------------------------------------------------------------- #
def load_prepared_model(
    stl_path: str | Path,
    *,
    target_height_mm: Optional[float] = None,
    scale: Optional[float] = None,
    center_xy: bool = True,
    cancel_token: Any = None,
) -> PreparedModelInfo:
    """Load, repair, scale, and optionally center an STL once for By-Height planning."""
    _check_cancel(cancel_token)
    _validate_scale_args(target_height_mm, scale)
    p = Path(stl_path)
    if not p.is_file():
        raise FileNotFoundError(f"STL file not found: {p}")
    from ..io.stl import load_mesh

    mesh = load_mesh(p)
    _check_cancel(cancel_token)
    prep = MM.prepared_model(mesh, target_height_mm=target_height_mm, scale=scale, center_xy=center_xy)
    _check_cancel(cancel_token)
    ext = [float(v) * 1000.0 for v in prep[0].extents]
    try:
        dname = derived_name(p)
    except ValueError:
        dname = safe_command_name(p.stem)
    return PreparedModelInfo(
        stl_path=p,
        source_name=p.name,
        prepared=prep,
        height_um=ext[2],
        size_um=(ext[0], ext[1], ext[2]),
        scale_note=prep[1],
        derived_name=dname,
    )


def format_segments_text(rows: Sequence[tuple[str, str]]) -> str:
    """Format ``[(profile_ref, amount_text), ...]`` into CLI ``--segments`` text."""
    parts = []
    for prof, amt in rows:
        p = str(prof or "").strip()
        a = str(amt or "").strip()
        if p or a:
            parts.append(f"{p}:{a}")
    return ",".join(parts)


def plan_height_preview(
    segments_text: str,
    model_height_um: float,
    *,
    name: str = "Sliced_part",
    raise_on_error: bool = False,
    values: Optional[dict] = None,
) -> HeightPreview:
    """Non-slicing validation and arithmetic planning for By-Height segments (`values`: the user's values for every
    ink, `multimat.resolve_profile`)."""
    try:
        specs = MM.parse_segments(segments_text)
        profiles = [MM.resolve_profile(s.profile_ref, values) for s in specs]
        segs, notes = MM.plan_segments(specs, float(model_height_um), profiles)
        stems = [f"{name}_{s.label}" for s in segs]
        check_multi_stems(name, stems)
    except (SegmentError, PresetTableError, ValueError) as exc:
        if raise_on_error:
            raise
        return HeightPreview(
            valid=False,
            model_height_um=float(model_height_um or 0.0),
            error=str(exc),
        )

    notices: list[str] = []
    for s, (prof, _entry) in zip(specs, profiles):
        for line in preset_notices(prof, "multi"):
            notices.append(f"{s.profile_ref}: {line}")

    return HeightPreview(
        valid=True,
        segments=segs,
        notes=notes,
        total_layers=sum(s.n_layers for s in segs),
        total_height_um=segs[-1].z_end_um if segs else 0.0,
        model_height_um=float(model_height_um),
        stems=stems,
        error=None,
        preset_notices=notices,
    )


def format_body_map(assignments: dict[int, str]) -> str:
    """Format ``{body_num: profile_ref}`` into ``--bodies`` text."""
    return ",".join(f"{int(k)}:{str(v).strip()}" for k, v in sorted(assignments.items()) if str(v or "").strip())


def format_moves(moves: dict[int, tuple[float, float, float]]) -> list[str]:
    """Format ``{body_num: (dx, dy, dz)}`` into ``--move`` item strings."""
    out: list[str] = []
    for k, (dx, dy, dz) in sorted(moves.items()):
        if any(abs(float(v)) > 0.0 for v in (dx, dy, dz)):
            if abs(float(dz)) > 0.0:
                out.append(f"{int(k)}:{float(dx):g},{float(dy):g},{float(dz):g}")
            else:
                out.append(f"{int(k)}:{float(dx):g},{float(dy):g}")
    return out


def validate_body_plan(
    bodies: Sequence[Body],
    *,
    body_map_text: Optional[str] = None,
    default_profile: Optional[str] = None,
    moves: Sequence[str] = (),
    name: str = "Sliced_part",
    raise_on_error: bool = False,
    values: Optional[dict] = None,
) -> tuple[dict[int, str], dict[int, tuple[float, float, float]], list[str], Optional[str]]:
    """Non-slicing validation of By-Body assignments, moves, and placement (`values`: the user's values for every
    ink, `multimat.resolve_profile`)."""
    try:
        values = MM.user_values(values) or None
        bmap = MB.parse_body_map(body_map_text)
        mv = MB.parse_moves(moves)
        kept, left = MB.sort_out(bodies, bmap, default_profile or None, mv, values)   # as `plan_by_body`
        refs = MB.assign_profiles(kept, bmap, default_profile or None)
        placed, notes = MB.place(kept, refs, mv, values)
        notes = MB.left_out_notes(left) + notes
        unclosed = [p.n for p in placed if not p.body.closed]
        if unclosed:
            raise BodyError(
                f"bod{'y' if len(unclosed) == 1 else 'ies'} {', '.join(map(str, unclosed))} "
                "not closed (an open surface has no inside): it cannot be sliced — repair the STL"
            )
        inks = []
        for p in sorted(placed, key=lambda q: q.n):
            if p.profile_ref not in inks:
                inks.append(p.profile_ref)
        stems = [f"{name}_R{i}" for i in range(1, len(inks) + 1)]
        check_multi_stems(name, stems)
        return refs, mv, notes, None
    except (BodyError, SegmentError, PresetTableError, ValueError) as exc:
        if raise_on_error:
            raise
        return {}, {}, [], str(exc)


def inspect_bodies(
    stl_path: str | Path,
    *,
    target_height_mm: Optional[float] = None,
    scale: Optional[float] = None,
    center_xy: bool = True,
    body_map_text: Optional[str] = None,
    default_profile: Optional[str] = None,
    moves: Sequence[str] = (),
    name: Optional[str] = None,
    validate_assignments: bool = False,
    cancel_token: Any = None,
) -> BodiesInspection:
    """Detect separate bodies in ``stl_path`` and optionally validate assignments/moves."""
    _check_cancel(cancel_token)
    _validate_scale_args(target_height_mm, scale)
    p = Path(stl_path)
    if not p.is_file():
        raise FileNotFoundError(f"STL file not found: {p}")

    loaded = MB.load_bodies(p, target_height_mm=target_height_mm, scale=scale, center_xy=center_xy)
    _check_cancel(cancel_token)
    prepared, bodies = loaded
    table_md = MB.bodies_table(bodies)

    body_infos: list[BodyInfo] = []
    for b in bodies:
        d = b.as_dict()
        body_infos.append(
            BodyInfo(
                number=int(d["number"]),
                closed=bool(d["closed"]),
                shells=int(d["shells"]),
                size_um=(float(d["size_um"][0]), float(d["size_um"][1]), float(d["size_um"][2])),
                x_um=(float(d["x_um"][0]), float(d["x_um"][1])),
                y_um=(float(d["y_um"][0]), float(d["y_um"][1])),
                z_um=(float(d["z_um"][0]), float(d["z_um"][1])),
                volume_um3=None if d["volume_um3"] is None else float(d["volume_um3"]),
                centre_um=(float(d["centre_um"][0]), float(d["centre_um"][1]), float(d["centre_um"][2])),
                faces=int(d["faces"]),
                empty=MB.is_empty(b),
            )
        )

    try:
        dname = derived_name(p)
    except ValueError:
        dname = safe_command_name(p.stem)
    use_name = name or dname

    assignments: dict[int, str] = {}
    parsed_moves: dict[int, tuple[float, float, float]] = {}
    notes: list[str] = []
    err: Optional[str] = None
    if validate_assignments or body_map_text or default_profile or moves:
        assignments, parsed_moves, notes, err = validate_body_plan(
            bodies,
            body_map_text=body_map_text,
            default_profile=default_profile,
            moves=moves,
            name=use_name,
            raise_on_error=False,
        )

    return BodiesInspection(
        stl_path=p,
        source_name=p.name,
        loaded=loaded,
        scale_note=str(prepared[1]),
        bodies=body_infos,
        table_md=table_md,
        derived_name=dname,
        assignments=assignments,
        moves=parsed_moves,
        notes=notes,
        error=err,
    )


# --------------------------------------------------------------------------- #
# CLI command builder
# --------------------------------------------------------------------------- #
#: the user's values for every ink and the `multi` flags that take them (the names `slice` uses)
VALUE_FLAGS: tuple[tuple[str, str], ...] = (("critical_angle_deg", "--crit"), ("arc_diameter_um", "--arc-diameter"),
                                            ("layer_height_um", "--layer"))


def _num_text(v: Any) -> str:
    """A number as the command line is given it: the short form when it reads back to the same float, else every
    digit (so the command line slices at exactly the value the sheet sliced at)."""
    f = float(v)
    short = f"{f:g}"
    return short if float(short) == f else repr(f)


def height_text(target_height_mm: float) -> str:
    """`--height` (µm) for a target height in mm, written so that the command line, which takes ``float(text) /
    1000.0`` as the target in mm, slices exactly the size the sheet slices: the shortest of the value's own short forms
    and of its nearest neighbours (a few units in the last place, where µm × 1000 rounding lands) that reads back to
    the same mm; every digit of the nearest µm value when none does (a size the command line cannot be given
    exactly)."""
    import math
    mm = float(target_height_mm)
    x = mm * 1000.0
    near = [x]
    lo = hi = x
    for _ in range(4):
        lo, hi = math.nextafter(lo, -math.inf), math.nextafter(hi, math.inf)
        near += [lo, hi]
    for v in near:
        for s in [_num_text(v)] + [f"{v:.{d}g}" for d in range(7, 18)]:
            if "e" not in s and float(s) / 1000.0 == mm:
                return s
    for v in near:
        if float(repr(v)) / 1000.0 == mm:
            return repr(v)
    return repr(x)


def build_multi_cli_command(
    mode: str,
    stl_path: str | Path,
    *,
    name: Optional[str] = None,
    target_height_mm: Optional[float] = None,
    scale: Optional[float] = None,
    center_xy: bool = True,
    segments: Optional[str] = None,
    bodies: Optional[str] = None,
    default_profile: Optional[str] = None,
    moves: Sequence[str] = (),
    settings: Optional[dict[str, Any]] = None,
    out_dir: Optional[str | Path] = None,
    values: Optional[dict] = None,
    reference_set: bool = False,
    alternate_starts: bool = False,
    lead_in: bool = False,
) -> str:
    """Build an accurate ``ajslice multi ...`` CLI command for the given configuration (`values`: the user's critical
    angle, arc diameter and layer height for every ink → ``--crit`` / ``--arc-diameter`` / ``--layer``;
    `reference_set` → ``--reference-set``; the settings' order, growth and edge when not the default, and the start
    switches → ``--order`` / ``--growth`` / ``--edge`` / ``--alternate-starts`` / ``--lead-in``)."""
    q = lambda s: shlex.quote(str(s)) if (" " in str(s) or ";" in str(s) or "," in str(s) and "#" in str(s)) else str(s)
    parts: list[str] = ["ajslice", "multi", shlex.quote(str(stl_path)) if " " in str(stl_path) else str(stl_path)]

    if mode == "height":
        if segments:
            parts += ["--segments", q(segments)]
    else:
        if bodies:
            parts += ["--bodies", q(bodies)]
        if default_profile:
            parts += ["--default", q(default_profile)]
        for mv in moves or ():
            if str(mv).strip():
                parts += ["--move", q(str(mv).strip())]

    if name:
        parts += ["--name", q(name)]
    # 1.9: every digit the size needs (it was 6 significant digits): the command slices the size the sheet slices
    if target_height_mm is not None:
        parts += ["--height", height_text(target_height_mm)]
    elif scale is not None:
        parts += ["--scale", _num_text(scale)]
    if not center_xy:
        parts.append("--no-center")
    for key, flag in VALUE_FLAGS:
        v = (values or {}).get(key)
        if v is not None:
            parts += [flag, _num_text(v)]

    st = dict(settings or {})
    if st.get("fill") and st["fill"] != "auto":
        parts += ["--fill", str(st["fill"])]
    if st.get("cal_box_mm"):
        parts.append("--cal-box")
    if reference_set:
        parts.append("--reference-set")
    if st.get("thin") and st["thin"] != "widen":
        parts += ["--thin", str(st["thin"])]
    if st.get("square_fillets") is False:
        parts.append("--keep-fillets")
    if st.get("passes") and int(st["passes"]) != 1:
        parts += ["--passes", str(int(st["passes"]))]
    for key, flag, default in (("order", "--order", "nearest"), ("growth", "--growth", "auto"),
                               ("edge", "--edge", "auto")):
        if st.get(key) and st[key] != default:
            parts += [flag, str(st[key])]
    if alternate_starts:
        parts.append("--alternate-starts")
    if lead_in:
        parts.append("--lead-in")
    if out_dir:
        parts += ["--out", shlex.quote(str(out_dir)) if " " in str(out_dir) else str(out_dir)]

    return " ".join(parts)


# --------------------------------------------------------------------------- #
# result file materialization & badges
# --------------------------------------------------------------------------- #
def _classify_file_kind(fname: str) -> str:
    low = fname.lower()
    if low.endswith(".lsp"):
        return "AutoLISP"
    if low.endswith("_runsheet.md"):
        return "Run sheet"
    if low.endswith(".json"):
        return "Summary JSON"
    if low.endswith("_reference.csv"):
        return "Reference sheet"
    return "File"


def _collect_generated_files(paths: Sequence[Path]) -> list[GeneratedFile]:
    out: list[GeneratedFile] = []
    for p in paths:
        data = p.read_bytes()
        out.append(GeneratedFile(name=p.name, kind=_classify_file_kind(p.name), size_bytes=len(data), data=data))
    return out


def _height_badges(results: Sequence[MM.SegmentResult], interfaces: Sequence[MM.Interface]) -> tuple[list[CheckBadge], int, int]:
    badges: list[CheckBadge] = []
    fails = 0
    warns = 0
    for r in results:
        f_, w_ = MM._flag_counts(r.plan.flags)
        fails += f_
        warns += w_
        sev = "fail" if f_ else ("warn" if w_ else "ok")
        badges.append(CheckBadge(
            severity=sev,
            title=f"Segment {r.segment.index} ({r.segment.spec.profile_ref})",
            detail=f"{r.plan.n_layers} layers · {r.plan.predicted_features()} features · FAIL {f_} WARN {w_}",
        ))
    if not interfaces:
        badges.append(CheckBadge(
            severity="info",
            title="Interfaces",
            detail="Single segment — no inter-material interfaces.",
        ))
    else:
        for itf in interfaces:
            f_ = sum(1 for fl in itf.findings if fl.severity.value == "fail")
            w_ = sum(1 for fl in itf.findings if fl.severity.value == "warn")
            fails += f_
            warns += w_
            sev = itf.worst if itf.worst in ("ok", "warn", "fail") else "ok"
            detail = (
                f"Allowed step {itf.allowed_step_um:.3g} µm · unsupported {itf.unsupported_area_um2:.0f} "
                f"of {itf.upper_area_um2:.0f} µm²"
            )
            if itf.note:
                detail += f" · {itf.note}"
            badges.append(CheckBadge(
                severity=sev,
                title=f"Interface {itf.lower}→{itf.upper} at {itf.z_um:g} µm",
                detail=detail,
            ))
    return badges, fails, warns


def _body_badges(outcome: MB.Outcome) -> tuple[list[CheckBadge], int, int]:
    judged = MB.judged_findings(outcome.placed, outcome.joints, outcome.pairs, outcome.runs_res)
    fails = MB.n_fail(judged)
    warns = (
        sum(MM._flag_counts(v)[1] for v in judged["own"].values())
        + MM._flag_counts(judged["joints"])[1]
        + MM._flag_counts(judged["pairs"])[1]
        + sum(MM._flag_counts(v)[1] for v in judged.get("runs", {}).values())
    )
    badges: list[CheckBadge] = []
    overall_sev = "fail" if fails else ("warn" if warns else "ok")
    badges.append(CheckBadge(
        severity=overall_sev,
        title=f"Schedule: {outcome.sched['runs']} run(s), {outcome.sched['ink_changes']} ink change(s)",
        detail=f"FAIL {fails} · WARN {warns}",
    ))
    for rr in outcome.runs_res:
        f_, w_ = MM._flag_counts(rr.own)
        f_lost = sum(1 for fl in rr.lost if fl.severity.value == "fail")
        sev = "fail" if (f_ or f_lost) else ("warn" if w_ else "ok")
        blocks = ", ".join(f"body {b} layers {k0 + 1}-{k1}" for b, k0, k1 in rr.run.blocks)
        badges.append(CheckBadge(
            severity=sev,
            title=f"Run {rr.run.index} ({rr.run.ink})",
            detail=f"{blocks} · {rr.run.z_lo_um:.4g}–{rr.run.z_hi_um:.4g} µm · FAIL {f_ + f_lost} WARN {w_}",
        ))
    for jt in outcome.joints:
        sev = jt.worst if jt.worst in ("ok", "warn", "fail") else "ok"
        lw = ", ".join(f"body {a} layer {j}" for a, j in jt.lowers)
        badges.append(CheckBadge(
            severity=sev,
            title=f"Joint: body {jt.upper} layer {jt.k} on {lw}",
            detail=f"Allowed step {jt.allowed_step_um:.3g} µm · unsupported {jt.unsupported_area_um2:.0f} of {jt.upper_area_um2:.0f} µm²",
        ))
    for pr in outcome.pairs:
        pf_, pw_ = MM._flag_counts(pr.findings)
        sev = "fail" if pf_ else ("warn" if pw_ else "ok")
        if pr.findings:
            detail = "; ".join(fl.message for fl in pr.findings)
        elif pr.contact_z_um is not None:
            detail = (
                f"Side contact {pr.contact_z_um[0]:.4g}–{pr.contact_z_um[1]:.4g} µm, "
                f"area {pr.contact_area_um2:.0f} µm²"
            )
        elif pr.min_gap_um is not None:
            detail = f"Min gap {pr.min_gap_um:.4g} µm (clearance {pr.clearance_um:.4g} µm)"
        else:
            detail = "No overlap or gap issue"
        badges.append(CheckBadge(severity=sev, title=f"Pair: body {pr.a} vs body {pr.b}", detail=detail))
    return badges, fails, warns


# --------------------------------------------------------------------------- #
# slicing execution
# --------------------------------------------------------------------------- #
def _start_switches(plans: Sequence[Any], alternate_starts: bool, lead_in: bool) -> None:
    """The print order's start switches onto every file's plan, as `ajslice multi --alternate-starts / --lead-in`
    sets them (off: the plans keep their defaults)."""
    for plan in plans:
        if alternate_starts:
            plan.alternate_starts = True
        if lead_in:
            plan.lead_in = True


def slice_by_height(
    stl_path: str | Path,
    segments_text: str,
    *,
    name: Optional[str] = None,
    target_height_mm: Optional[float] = None,
    scale: Optional[float] = None,
    center_xy: bool = True,
    settings: Optional[dict[str, Any]] = None,
    workers: Optional[int] = None,
    progress: Optional[Callable[[Any], None]] = None,
    cancel_token: Any = None,
    demo_note: str = "",
    accept_assumed: Sequence[str] = (),
    values: Optional[dict] = None,
    reference_set: bool = False,
    alternate_starts: bool = False,
    lead_in: bool = False,
) -> HeightSliceOutcome:
    """Slice ``stl_path`` by height segments with cooperative cancellation and CLI-identical outputs.

    A preset lacking a value is refused unless the value may be assumed (`ASSUMABLE`) and its field is in
    `accept_assumed` (the user's yes); then it slices at the value `ajslice multi` uses, so the files stay the CLI's.
    `values`: the user's critical angle, arc diameter and layer height for every ink (`ajslice multi --crit
    --arc-diameter --layer`); None: each ink's preset values.  `reference_set`: one reference pillar and wall per
    segment file, after the checks (`ajslice multi --reference-set`).  `alternate_starts` / `lead_in`: the print
    order's start switches on every file (`--alternate-starts` / `--lead-in`; off: as before)."""
    _check_cancel(cancel_token)
    _validate_scale_args(target_height_mm, scale)
    p = Path(stl_path)
    if not p.is_file():
        raise FileNotFoundError(f"STL file not found: {p}")

    values = MM.user_values(values)
    specs = MM.parse_segments(segments_text)
    profiles = [MM.resolve_profile(s.profile_ref, values) for s in specs]
    require_preset_values([s.profile_ref for s in specs], accept_assumed, values)
    _check_cancel(cancel_token)

    use_name = name or derived_name(p)
    prep_info = load_prepared_model(
        p,
        target_height_mm=target_height_mm,
        scale=scale,
        center_xy=center_xy,
        cancel_token=cancel_token,
    )
    height_um = prep_info.height_um
    segs, notes = MM.plan_segments(specs, height_um, profiles)
    check_multi_stems(use_name, [f"{use_name}_{s.label}" for s in segs])
    _check_cancel(cancel_token)

    use_settings = default_slice_settings()
    if settings:
        use_settings.update(settings)

    wrapped_progress = _wrap_progress(progress, cancel_token)
    results = MM.slice_segments(
        p,
        segs,
        name=use_name,
        target_height_mm=target_height_mm,
        scale=scale,
        center_xy=center_xy,
        settings=use_settings,
        workers=workers,
        progress=wrapped_progress,
        prepared=prep_info.prepared,
    )
    _check_cancel(cancel_token)
    interfaces = MM.check_interfaces(results)
    _check_cancel(cancel_token)
    if reference_set:                              # one reference set per segment file, after the checks (as the CLI)
        from .. import refset
        refset.attach_print([r.plan for r in results], [f"{r.name}.lsp" for r in results],
                            f"{use_name}_reference.csv")
    _start_switches([r.plan for r in results], alternate_starts, lead_in)

    with tempfile.TemporaryDirectory(prefix="ajslice_mm_h_") as td:
        written = MM.write_outputs(
            Path(td),
            use_name,
            p.name,
            results,
            interfaces,
            notes,
            height_um,
            demo_note=demo_note,
        )
        gen_files = _collect_generated_files(written)

    run_sheet_md = next((gf.data.decode("utf-8") for gf in gen_files if gf.name.endswith("_runsheet.md")), "")
    summary_raw = next((gf.data.decode("utf-8") for gf in gen_files if gf.name == "multimat_summary.json"), "{}")
    summary_dict = json.loads(summary_raw)
    badges, fails, warns = _height_badges(results, interfaces)
    cli_cmd = build_multi_cli_command(
        "height",
        p,
        name=use_name,
        target_height_mm=target_height_mm,
        scale=scale,
        center_xy=center_xy,
        segments=segments_text,
        settings=use_settings,
        values=values,
        reference_set=reference_set,
        alternate_starts=alternate_starts,
        lead_in=lead_in,
    )
    return HeightSliceOutcome(
        mode="height",
        name=use_name,
        stl_path=p,
        source_name=p.name,
        model_height_um=height_um,
        segments=segs,
        results=results,
        interfaces=interfaces,
        notes=notes,
        run_sheet_md=run_sheet_md,
        summary_dict=summary_dict,
        files=gen_files,
        badges=badges,
        fails=fails,
        warns=warns,
        cli_command=cli_cmd,
    )


def slice_by_body(
    stl_path: str | Path,
    body_map_text: Optional[str],
    default_profile: Optional[str] = None,
    moves: Sequence[str] = (),
    *,
    name: Optional[str] = None,
    target_height_mm: Optional[float] = None,
    scale: Optional[float] = None,
    center_xy: bool = True,
    settings: Optional[dict[str, Any]] = None,
    workers: Optional[int] = None,
    progress: Optional[Callable[[Any], None]] = None,
    cancel_token: Any = None,
    demo_note: str = "",
    accept_assumed: Sequence[str] = (),
    values: Optional[dict] = None,
    reference_set: bool = False,
    alternate_starts: bool = False,
    lead_in: bool = False,
) -> BodySliceOutcome:
    """Slice ``stl_path`` by body with cooperative cancellation and CLI-identical outputs.

    A preset lacking a value is refused unless the value may be assumed (`ASSUMABLE`) and its field is in
    `accept_assumed` (the user's yes); then it slices at the value `ajslice multi` uses, so the files stay the CLI's.
    `values`: the user's critical angle, arc diameter and layer height for every ink (`ajslice multi --crit
    --arc-diameter --layer`); None: each ink's preset values.  `reference_set`: one reference pillar and wall per ink
    run file, after the checks (`ajslice multi --reference-set`).  `alternate_starts` / `lead_in`: the print order's
    start switches on every file (`--alternate-starts` / `--lead-in`; off: as before)."""
    _check_cancel(cancel_token)
    _validate_scale_args(target_height_mm, scale)
    p = Path(stl_path)
    if not p.is_file():
        raise FileNotFoundError(f"STL file not found: {p}")

    values = MM.user_values(values)
    use_name = name or derived_name(p)
    loaded = MB.load_bodies(p, target_height_mm=target_height_mm, scale=scale, center_xy=center_xy)
    _check_cancel(cancel_token)

    use_settings = default_slice_settings()
    if settings:
        use_settings.update(settings)

    # Validate stems before slicing (consistent with CLI)
    refs, _mv, _notes, _err = validate_body_plan(
        loaded[1],
        body_map_text=body_map_text,
        default_profile=default_profile,
        moves=moves,
        name=use_name,
        raise_on_error=True,
        values=values,
    )
    require_preset_values(list(refs.values()), accept_assumed, values)
    _check_cancel(cancel_token)

    wrapped_progress = _wrap_progress(progress, cancel_token)
    outcome = MB.plan_by_body(
        p,
        body_map_text,
        default_profile or None,
        moves or (),
        name=use_name,
        target_height_mm=target_height_mm,
        scale=scale,
        center_xy=center_xy,
        settings=use_settings,
        workers=workers,
        progress=wrapped_progress,
        loaded=loaded,
        values=values or None,
    )
    _check_cancel(cancel_token)
    check_multi_stems(use_name, [r.name for r in outcome.runs_res])
    if reference_set:                              # one reference set per ink run file, after the checks (as the CLI)
        from .. import refset
        refset.attach_print([rr.plan for rr in outcome.runs_res], [f"{rr.name}.lsp" for rr in outcome.runs_res],
                            f"{use_name}_reference.csv")
    _start_switches([rr.plan for rr in outcome.runs_res], alternate_starts, lead_in)

    with tempfile.TemporaryDirectory(prefix="ajslice_mm_b_") as td:
        written = outcome.write(Path(td), demo_note=demo_note)
        gen_files = _collect_generated_files(written)

    run_sheet_md = next((gf.data.decode("utf-8") for gf in gen_files if gf.name.endswith("_runsheet.md")), "")
    summary_raw = next((gf.data.decode("utf-8") for gf in gen_files if gf.name == "multimat_summary.json"), "{}")
    summary_dict = json.loads(summary_raw)
    badges, fails, warns = _body_badges(outcome)
    cli_cmd = build_multi_cli_command(
        "body",
        p,
        name=use_name,
        target_height_mm=target_height_mm,
        scale=scale,
        center_xy=center_xy,
        bodies=body_map_text,
        default_profile=default_profile,
        moves=moves,
        settings=use_settings,
        values=values,
        reference_set=reference_set,
        alternate_starts=alternate_starts,
        lead_in=lead_in,
    )
    return BodySliceOutcome(
        mode="body",
        name=use_name,
        stl_path=p,
        source_name=p.name,
        outcome=outcome,
        run_sheet_md=run_sheet_md,
        summary_dict=summary_dict,
        files=gen_files,
        badges=badges,
        fails=fails,
        warns=warns,
        cli_command=cli_cmd,
    )


# --------------------------------------------------------------------------- #
# folder & ZIP bundle exports
# --------------------------------------------------------------------------- #
def build_multimat_files(
    outcome: HeightSliceOutcome | BodySliceOutcome,
    *,
    demo_note: str = "",
) -> list[tuple[str, bytes]]:
    """Return ``[(filename, bytes), ...]`` matching ``MM.write_outputs`` / ``outcome.write``."""
    if not demo_note and outcome.files:
        return [(gf.name, gf.data) for gf in outcome.files]
    with tempfile.TemporaryDirectory(prefix="ajslice_mm_files_") as td:
        paths = export_multimat_folder(outcome, Path(td), demo_note=demo_note)
        return [(p.name, p.read_bytes()) for p in paths]


def export_multimat_folder(
    outcome: HeightSliceOutcome | BodySliceOutcome,
    out_dir: str | Path,
    *,
    demo_note: str = "",
) -> list[Path]:
    """Write all multi-material outputs (``.lsp``, run sheet, ``multimat_summary.json``) into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if isinstance(outcome, HeightSliceOutcome):
        return MM.write_outputs(
            out,
            outcome.name,
            outcome.source_name,
            outcome.results,
            outcome.interfaces,
            outcome.notes,
            outcome.model_height_um,
            demo_note=demo_note,
        )
    if isinstance(outcome, BodySliceOutcome):
        return outcome.outcome.write(out, demo_note=demo_note)
    raise TypeError(f"Unsupported multi-material outcome type: {type(outcome)!r}")


def write_multimat_zip(
    outcome: HeightSliceOutcome | BodySliceOutcome,
    zip_path: Optional[str | Path] = None,
    *,
    demo_note: str = "",
) -> bytes:
    """Bundle all generated ``.lsp``, run-sheet, and summary files into a ZIP archive.

    Writes to ``zip_path`` when given and returns the raw ZIP bytes.
    """
    files = build_multimat_files(outcome, demo_note=demo_note)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname, data in files:
            zf.writestr(fname, data)
    raw = buf.getvalue()
    if zip_path is not None:
        zp = Path(zip_path)
        zp.parent.mkdir(parents=True, exist_ok=True)
        zp.write_bytes(raw)
    return raw


# --------------------------------------------------------------------------- #
# plain words for the sheet: no command-line flag in the app (rule U-1), the reason of a failed run
# --------------------------------------------------------------------------- #
#: whole phrases of the command line's refusals, as the sheet says them (first match wins; then single flags)
_FLAG_PHRASES: tuple[tuple[str, str], ...] = (
    ("name it in --bodies or give --default <profile> (see --list-bodies for the numbers)",
     "give it an ink in the table, or choose a default profile"),
    ("; see --list-bodies", ""),
    ("(set it down with --move n:0,0,dz, or move it onto another body)",
     "(set it down on the plate with a move dz, or move it onto another body)"),
    ("move them apart (--move)", "move them apart"),
    ("print the stack by height (--segments)", "print the stack by height"),
    ("generated by ajslice multi --bodies", "generated by ajslice multi, by body"),
    ("--bodies names body", "the ink table names body"),
    ("--move names body", "a move names body"),
)
_FLAG_WORDS: tuple[tuple[str, str], ...] = (
    (r"--move (\d+):", r"the move of body \1:"),
    (r"--bodies:?\s", "body inks: "),
    (r"--move:?\s", "moves: "),
    (r"--segments:?\s", "segments: "),
    (r"--default\b", "the default profile"),
    (r"(?<![\w-])--([a-z][a-z-]*)", r"\1"),             # any other flag: its word without the dashes
)


def plain_flags(text: str) -> str:
    """A refusal or a run sheet line as the sheet shows it: the command line's flags in words (the written files keep
    the command line's text)."""
    import re as _re
    t = str(text or "")
    for a, b in _FLAG_PHRASES:
        t = t.replace(a, b)
    for pat, rep in _FLAG_WORDS:
        t = _re.sub(pat, rep, t)
    return t


#: what a joint / interface finding is, in the run sheet's words
_WHERE_WORDS = {"body": "where one body rests on another, a layer has too little under it",
                "height": "where one ink is printed on another, a layer has too little under it"}


def _code_words(code: str) -> str:
    from . import helpers as H
    from . import plain as P
    pair = P.CODE_PLAIN.get(str(code))
    if pair:
        return pair[0]
    return (H.CODE_INFO.get(str(code), ("", ""))[1] or str(code).replace("_", " ").lower())


def failure_reason(outcome: "HeightSliceOutcome | BodySliceOutcome") -> Optional[str]:
    """One plain sentence on what kind of FAIL a run ended with: the largest group of its FAIL findings (by check;
    ties in the app's order of reasons), in the program's own words; None when nothing FAILs."""
    from . import plain as P
    groups: dict[str, int] = {}
    if isinstance(outcome, BodySliceOutcome):
        o = outcome.outcome
        judged = MB.judged_findings(o.placed, o.joints, o.pairs, o.runs_res)
        flags = [f for v in judged["own"].values() for f in v] + list(judged["pairs"]) \
            + [f for v in judged.get("runs", {}).values() for f in v]
        joint = [f for f in judged["joints"]]
        where = "body"
    else:
        flags = [f for r in outcome.results for f in r.plan.flags]
        joint = [f for i in outcome.interfaces for f in i.findings]
        where = "height"
    at_joint = {id(f) for f in joint}
    for f in flags + joint:
        if getattr(f.severity, "value", f.severity) != "fail":
            continue
        key = "INTERFACE" if id(f) in at_joint else str(f.code)
        groups[key] = groups.get(key, 0) + 1
    total = sum(groups.values())
    if not total:
        return None
    order = ("INTERFACE",) + tuple(P.CODE_PRIORITY)
    key, n = max(groups.items(), key=lambda kv: (kv[1], -(order.index(kv[0]) if kv[0] in order else len(order))))
    words = _WHERE_WORDS[where] if key == "INTERFACE" else _code_words(key)
    if n == total:
        lead = "The one failure" if total == 1 else f"All {total} failures"
    else:
        lead = f"The largest group of the {total} failures ({n})"
    return f"{lead}: {words}."


__all__ = [
    "BodyError",
    "SegmentError",
    "CancelToken",
    "Cancelled",
    "PreparedModelInfo",
    "HeightPreview",
    "BodyInfo",
    "BodiesInspection",
    "GeneratedFile",
    "CheckBadge",
    "HeightSliceOutcome",
    "BodySliceOutcome",
    "available_presets",
    "default_preset_ref",
    "default_slice_settings",
    "derived_name",
    "validate_multi_stems",
    "check_multi_stems",
    "load_prepared_model",
    "format_segments_text",
    "plan_height_preview",
    "format_body_map",
    "format_moves",
    "validate_body_plan",
    "inspect_bodies",
    "build_multi_cli_command",
    "height_text",
    "build_multimat_files",
    "export_multimat_folder",
    "write_multimat_zip",
    "slice_by_height",
    "slice_by_body",
    "plain_flags",
    "failure_reason",
]
