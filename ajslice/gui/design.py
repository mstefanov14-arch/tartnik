"""
ajslice.gui.design — an optimized design held in memory (v1.1 Phase 1, module; design specification A1, A7).

process rule: "Do I have to save a directory to preview the adjusted geometry? Ideally I shouldnt have to save a
permanent file until I do the last export." · "The chevron optimized mantas prints as a solid manta instead of making
the brackets."

Qt-free helpers the window, the export sheet and the compare panes share:

* `appslice_from_result(res, …)` — a `pipeline.SliceResult` (the optimizer's own slice, or `slice_sections` of its
  stack) as the app's `H.AppSlice`, exactly as `H.run_pipeline` builds one from a file — so the result installs like
  any slice and nothing is read from or written to disk;
* `slice_design(cand, profile, …)` — "Slice the optimized shape as is": the candidate's own layer sections re-checked
  with the current settings (`slice_sections(stack)`), or, at another size / layer height, its mesh re-cut in memory
  (`stack_from_mesh` → `slice_sections`) — never the staircase STL through the 3D surface check (QA v1.0 m7);
* `design_mesh(cand)` / `stl_bytes(mesh)` — the design's STL for Export: each body its own shell when module's
  `stack_to_mesh(stack, per_body=True)` is in this build (feature-detected), else the candidate's mesh;
* `bodies_of(mesh)` / `body_face_rgba(...)` — one colour per body; `links_of(cand)` — per link "joint" or
  "fused — <reason>" (module's structured report when present, else the G5 report's own lines);
  `design_label(cand)` — "Solid body (links fused)" / "Jointed (N of M links move)"; `joint_layers(cand)` — the
  layers where two bodies come closest (where the gaps show in Layer 2D).

The GUI computes no score and no rule: every number here is read from the candidate, its report or its stack.
"""
from __future__ import annotations

import math

import inspect
import io
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np

from ..services import helpers as H

log = logging.getLogger("ajslice.gui")

#: the operators of the two articulated outputs (process rule: "a solid bodied version … and then a version where
#: joints are POSSIBLE")
JOINT_OPS = ("articulate_chevron", "articulate", "articulate_joints")
SOLID_OPS = ("lowpoly_rigid",)


# --------------------------------------------------------------------------- #
# the slice of an in-memory design
# --------------------------------------------------------------------------- #
def appslice_from_result(res: Any, *, mesh: Any = None, source_name: Optional[str] = None,
                         errors: Sequence[str] = ()) -> Any:
    """`H.AppSlice` of a SliceResult (the post-processing of `H.run_pipeline`, without a file)."""
    out = H.AppSlice(None)
    out.errors = [str(e) for e in errors]
    if res is None or getattr(res, "plan", None) is None:
        out.errors.append("the design has no slice result")
        return out
    if source_name:
        res.plan.source_stl = source_name
    try:
        out.summary = res.summary()
    except Exception as exc:
        out.errors.append(f"SliceResult.summary() failed: {exc.__class__.__name__}: {exc}")
        out.summary = H.minimal_summary(res.plan)
    out.plan = res.plan
    out.result = res
    out.lean_report = list(getattr(res, "lean_report", None) or [])
    out.notes = list(getattr(res, "notes", None) or [])
    m = mesh if mesh is not None else getattr(res, "mesh", None)
    if m is not None:
        try:
            v = np.asarray(m.vertices, dtype=float)
            f = np.asarray(m.faces, dtype=np.int64)
            mask = H._coerce_mask(getattr(res, "overhang", None), len(f))
            notes = []
            if mask is None:
                mask = H._mask_from_normals(v, f, res.plan.profile.critical_angle_deg)
                notes.append("overhang colouring from face normals (the design's own mesh)")
            out.mesh = H.MeshView(v, f, mask, None, dict(getattr(res, "mesh_report", None) or {}), notes)
        except Exception as exc:
            out.notes.append(f"mesh view unavailable: {exc}")
    stat = H.layer_status_for(res)
    out.layer_status, out.failure_ranges = stat["statuses"], stat["ranges"]
    out.status_source, out.status_note = stat["source"], stat["note"]
    return out


def design_height_mm(cand: Any) -> Optional[float]:
    """The design's height (mm): its mesh's z extent, else layers × its layer height."""
    m = getattr(cand, "mesh", None)
    try:
        if m is not None and len(m.vertices):
            return float(m.extents[2])
    except Exception:
        pass
    st = getattr(cand, "stack", None)
    if st is not None and getattr(st, "n_layers", 0):
        return float(st.n_layers) * float(st.layer_height_mm)
    return None


def slice_plan(cand: Any, profile: Any, target_height_mm: Optional[float]) -> dict:
    """How "Slice the optimized shape as is" will slice: {"how": "sections" | "recut", "height_mm", "why"}."""
    st = getattr(cand, "stack", None)
    h0 = design_height_mm(cand)
    tgt = float(target_height_mm) if target_height_mm else h0
    same_h = h0 is None or tgt is None or abs(tgt - h0) <= 0.5 * float(profile.layer_height_mm)
    same_dz = st is not None and abs(float(st.layer_height_mm) - float(profile.layer_height_mm)) < 1e-9
    if st is not None and getattr(st, "sections", None) and same_h and same_dz:
        return dict(how="sections", height_mm=h0, why="its own layer sections, checked with the current settings")
    return dict(how="recut", height_mm=tgt, why=("its shape cut again in memory at "
                                                 f"{(tgt or 0) * 1000:,.0f} µm with the current layer height"))


def slice_design(cand: Any, profile: Any, *, target_height_mm: Optional[float] = None, name: Optional[str] = None,
                 progress: Optional[Callable] = None, cancel: Any = None) -> Any:
    """`pipeline.slice_sections` of the design (see `slice_plan`) → an `H.AppSlice` (raises progress.Cancelled)."""
    from ..pipeline import slice_sections
    from ..progress import Cancelled
    how = slice_plan(cand, profile, target_height_mm)
    plan0 = getattr(getattr(cand, "result", None), "plan", None)
    nm = name or (plan0.name if plan0 is not None else "Optimized")
    try:
        if how["how"] == "sections":
            stack = cand.stack
        else:
            from ..optimize.stack import stack_from_mesh
            stack = stack_from_mesh(cand.mesh, profile, target_height_mm=float(how["height_mm"]), name=nm)
        res = slice_sections(stack, profile, name=nm, progress=progress, cancel=cancel)
    except Cancelled:
        raise
    except Exception as exc:
        log.exception("slice the optimized shape")
        return appslice_from_result(None, errors=[f"could not slice the design: {exc.__class__.__name__}: {exc}"])
    for line in list(getattr(plan0, "extra_header", None) or []):
        if line not in res.plan.extra_header:            # the optimizer's provenance line stays in the header
            res.plan.extra_header.append(line)
    out = appslice_from_result(res, mesh=getattr(cand, "mesh", None))
    out.notes.append(f"sliced as is: {how['why']} (the redesign was made for the optimizer's settings)")
    return out


def candidate_from_plan(path: Any) -> Any:
    """v1.6 work-package (D4): a written design opened again from its <name>_plan.json — with or without its STL — as a
    `Candidate` for `install_candidate`: its stack and profile read back (the plan's "design" block), its slice the
    plan re-checked (`candidates.reopen_design_plan`), its mesh for the 3D view, its operators' lines, and the STL
    verdict the file records ("stl_refused": Export then greys only the STL row with that reason).  ValueError when the
    file holds no design (a plan written before 1.6, or not by the optimizer).  Never writes anything."""
    import dataclasses
    import json
    from pathlib import Path

    from ..optimize import candidates as C
    from ..optimize.contracts import Candidate, OpReport
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    d = doc.get("design") if isinstance(doc, dict) else None
    if not isinstance(d, dict):
        raise ValueError(f"{Path(path).name} holds no design to open (a plan written before Tartnik 1.6, or not by the "
                         "optimizer)")
    st, prof = C.design_plan_stack(d)
    res, got = C.reopen_design_plan(d, name=doc.get("name") or None)
    rec = doc.get("optimized") or {}
    if rec.get("optimized") and rec["optimized"] not in res.plan.extra_header:
        res.plan.extra_header.append(rec["optimized"])
    names = {f.name for f in dataclasses.fields(OpReport)}
    ops = [OpReport(**{k: v for k, v in r.items() if k in names}) for r in rec.get("ops") or [] if isinstance(r, dict)]
    mesh = None
    try:
        from ..optimize.stack import stack_to_mesh
        mesh = stack_to_mesh(st, per_body=True, profile=prof)
    except Exception:                                    # the 3D view only
        log.exception("the reopened design's mesh")
    if doc.get("stl_refused"):
        st.meta["stl_check"] = {"key": C._design_key(st, prof), "ok": False, "reason": str(doc["stl_refused"])}
    if got != d.get("build"):
        res.notes.append(f"the design's plan, opened again, differs from what was written ({got} — written "
                         f"{d.get('build')}) [VERIFY]")
    return Candidate(name=str(rec.get("name") or st.name or "design"), intent=str(rec.get("intent") or ""), ops=ops,
                     stack=st, metrics=None, result=res, mesh=mesh)


# --------------------------------------------------------------------------- #
# the design's STL (each body its own shell)
# --------------------------------------------------------------------------- #
def per_body_supported() -> bool:
    """module `stack.stack_to_mesh(stack, per_body=True)` is in this build."""
    try:
        from ..optimize.stack import stack_to_mesh
        return "per_body" in inspect.signature(stack_to_mesh).parameters
    except Exception:
        return False


def design_name(cand: Any) -> str:
    """The design's one name (v1.1 fix round, F2 — QA note 1: the title said `SYNTH_mushroom_opt1`, the Export /
    Discard question "Solid support"): its plan's name, the stem of every file Export writes; else the candidate's."""
    plan = getattr(getattr(cand, "result", None), "plan", None)
    return str(getattr(plan, "name", "") or getattr(cand, "name", "") or "design")


def _profile_of(cand: Any) -> Any:
    plan = getattr(getattr(cand, "result", None), "plan", None)
    return getattr(plan, "profile", None)


def mesh_is_current(mesh: Any) -> bool:
    """The mesh is `stack_to_mesh(..., per_body=True)`'s current form (v1.1 fix round, F2: the real bodies only, each
    its own shell, welded for STL) — a union mesh (per_body=False) or an older one is rebuilt for Export."""
    try:
        from ..optimize.stack import MESH_FORMAT
    except Exception:
        return False
    md = getattr(mesh, "metadata", None) or {}
    return (mesh is not None and len(getattr(mesh, "faces", ())) > 0 and md.get("ajslice_mesh") == MESH_FORMAT
            and bool(md.get("per_body")))


def design_mesh(cand: Any) -> tuple[Any, str]:
    """(mesh, how) — the design for its STL: `stack_to_mesh(stack, per_body=True)` (each body its own closed shell,
    never a union across bodies) when available and the stack has sections, else the candidate's mesh.

    v1.1 fix round (F2, QA memory defect 6: > 2.3 GB during the manta's Export): the candidate's own mesh is used as
    is when the optimizer already built it in the current form (`mesh_is_current`) — the export no longer meshes the
    design a second time.  The mesh's STL header names the design (`design_name`).  v1.1 fix round 2 (F3): raises
    `optimize.stack.ExportRefused` when no mesh of the design reopens like it (`_verified`)."""
    from ..optimize import stack as S
    st = getattr(cand, "stack", None)
    m = getattr(cand, "mesh", None)
    how = None
    if mesh_is_current(m) and st is not None:
        how = "per_body"
    elif st is not None and getattr(st, "sections", None) and per_body_supported():
        try:
            m, how = S.stack_to_mesh(st, per_body=True, profile=_profile_of(cand)), "per_body"
        except TypeError:                                # a build without the profile keyword
            m, how = S.stack_to_mesh(st, per_body=True), "per_body"
        except Exception:
            log.exception("stack_to_mesh(per_body=True)")
            m = getattr(cand, "mesh", None)
    if how is None:
        if m is None and st is not None and getattr(st, "sections", None):
            m = S.stack_to_mesh(st)
        how = "union"
    if how == "per_body" and m is not None and hasattr(S, "verified_mesh") and _profile_of(cand) is not None:
        m = _verified(cand, st, m)
    if m is not None:
        try:
            m.metadata["ajslice_header"] = S.design_header(design_name(cand))
        except Exception:
            pass
    return m, how


def design_fail_layers(cand: Any) -> Optional[set]:
    """The FAIL layers of the design's own slice (its result), None without one."""
    res = getattr(cand, "result", None)
    if res is None:
        return None
    try:
        st = H.layer_status_for(res)["statuses"]
    except Exception:
        return None
    from ..optimize.stack import fail_layers_of_statuses
    return fail_layers_of_statuses(st)


def _verified(cand: Any, st: Any, m: Any) -> Any:
    """`optimize.stack.verified_mesh` for Export (v1.1 fix round, F2): a mesh cut at a coarse tolerance is used only
    when it reopens without a FAIL the design does not have, else a finer one — cached on the candidate.

    v1.1 fix round 2 (F3, QA2 defect 2): every mesh is checked, the 10 nm one too; when none passes, or the check
    itself cannot run, `stack.ExportRefused` is raised (and remembered on the candidate) — never the unchecked mesh.
    v1.6 work-package: the one check the CLI's `save_candidate` runs too (`candidates.verified_candidate_mesh`), so the two
    never disagree; a refusal leaves the design installed and greys only the STL row of Export."""
    from ..optimize import stack as S
    try:
        from ..optimize.candidates import verified_candidate_mesh
    except ImportError:                                  # pragma: no cover - a build without it
        verified_candidate_mesh = None
    if verified_candidate_mesh is not None and getattr(cand, "result", None) is not None:
        return verified_candidate_mesh(cand, m, log_cb=lambda t: log.info("design STL: %s", t))
    hit = getattr(cand, "_f2_export_mesh", None)
    if hit is not None and hit[0] == id(st):
        if isinstance(hit[1], S.ExportRefused):
            raise hit[1]
        return hit[1]
    try:
        out = S.verified_mesh(st, _profile_of(cand), m, design_fails=design_fail_layers(cand),
                              log_cb=lambda t: log.info("design STL: %s", t))
    except S.ExportRefused as exc:
        out = exc
    except Exception as exc:                             # the check could not run: nothing is written on a guess
        log.exception("verified_mesh")
        out = S.ExportRefused(f"the design STL is not written: its reopen check could not run "
                              f"({exc.__class__.__name__}: {exc})")
    try:
        cand._f2_export_mesh = (id(st), out)
    except Exception:
        pass
    if isinstance(out, S.ExportRefused):
        raise out
    return out


def stl_bytes(mesh: Any, header: Optional[str] = None) -> bytes:
    """Binary STL of a trimesh (in memory), its 80-byte header "ajslice <version> optimized design <name>" when the
    mesh is a design (`optimize.stack.stl_bytes`; v1.1 fix round, F2) — a reopened export is recognised as one."""
    try:
        from ..optimize.stack import stl_bytes as _stl
        return _stl(mesh, header)
    except ImportError:                                  # pragma: no cover - a build without it
        pass
    data = mesh.export(file_type="stl")
    if isinstance(data, str):
        data = data.encode("utf-8")
    if not isinstance(data, (bytes, bytearray)):
        buf = io.BytesIO()
        mesh.export(buf, file_type="stl")
        data = buf.getvalue()
    return bytes(data)


def n_shells(mesh: Any) -> int:
    """The bodies of a mesh (v1.1 fix round 2, F3: by volume and containment, `bodies_of` — a closed void inside a
    body is part of it, a small body is still a body; the name stays for the callers)."""
    try:
        return int(len(bodies_of(mesh)[1]))
    except Exception:
        return 1


def n_bodies(mesh: Any) -> int:
    return n_shells(mesh)


def bodies_text(mesh: Any, design_bodies: Optional[int] = None) -> str:
    """"2 bodies, each its own shell" / "1 body, with 16 closed voids inside" — what the design STL holds, from
    `bodies_of` (the one count the Export note and the legend show).  ``design_bodies`` (v1.1 G): the design's own
    count — a smaller separate piece the design counts as a sliver is then named as one (`stack.bodies_note`)."""
    try:
        from ..optimize.stack import bodies_note
        return bodies_note(mesh, design_bodies)
    except Exception:
        n, nv = n_shells(mesh), 0
    txt = f"{n} bod{'ies' if n != 1 else 'y'}" + (", each its own shell" if n > 1 else "")
    if nv:
        txt += f", with {nv} closed void{'s' if nv != 1 else ''} inside"
    return txt


# --------------------------------------------------------------------------- #
# bodies and links (A7)
# --------------------------------------------------------------------------- #
def bodies_of(mesh: Any, min_share: Optional[float] = None) -> tuple[np.ndarray, list[int]]:
    """(per-face body index, the body ids, largest first) — v1.1 fix round 2 (F3, QA2 defect 5: "3 bodies" for the
    fused manta, 1 body + 16 voids; "1 body" for a two-body STL): `optimize.stack.mesh_shells` — a shell with volume
    > 0 is a body however few faces it has, a void shell (a closed cavity) takes the index of the body around it,
    and only noise shells (|volume| < 1e-9 mm³) are −1, drawn in the neutral mesh colour.  `min_share` is no longer
    used (the old face-share sliver rule)."""
    from ..optimize.stack import mesh_shells
    f = np.asarray(mesh.faces, dtype=np.int64)
    if not len(f):
        return np.zeros(0, dtype=np.int64), []
    sh = mesh_shells(mesh)
    return np.asarray(sh["face_body"], dtype=np.int64), list(range(len(sh["bodies"])))


#: body colours (A7): mixes of the theme's axis / ghost tokens — never Carnegie Red (the accent) and never a status
#: colour (ok / warn / fail / info carry meaning in this UI): blue, purple, teal, tan, slate, plum (no new hex)
BODY_MIXES = (("axis_z", "axis_z", 0.0), ("axis_z", "axis_x", 0.5), ("axis_z", "axis_y", 0.55),
              ("axis_x", "mesh", 0.45), ("ghost", "mesh", 0.25), ("axis_x", "axis_z", 0.3))


def body_colors(n: int, theme: str) -> list[tuple[float, float, float, float]]:
    from . import tokens as T
    from .viewdata import mix
    pal = T.palette(theme)
    base = [T.rgbaf(mix(pal[a], pal[b], t), 1.0) for a, b, t in BODY_MIXES]
    out = []
    for i in range(max(0, n)):
        c = np.array(base[i % len(base)], dtype=float)
        if i >= len(base):                               # a second round: the same hues, half-way to the mesh grey
            c = 0.55 * c + 0.45 * np.array(T.rgbaf(pal["mesh"], 1.0))
        out.append(tuple(float(x) for x in c))
    return out


def body_face_rgba(mesh: Any, theme: str) -> tuple[Optional[np.ndarray], list]:
    """Per-face RGBA, one colour per body, + the legend entries — (None, []) for a one-body mesh."""
    from . import tokens as T
    lab, ids = bodies_of(mesh)
    if len(ids) < 2:
        return None, []
    cols = body_colors(len(ids), theme)
    pal = T.palette(theme)
    neutral = np.array(T.rgbaf(pal["mesh"], 1.0), dtype=np.float32)
    out = np.repeat(neutral[None, :], len(lab), axis=0)
    for i in ids:
        out[lab == i] = np.array(cols[i], dtype=np.float32)
    legend = [("square", _hex(cols[i]), f"body {i + 1}") for i in ids[:8]]
    if len(ids) > 8:
        legend.append(("square", pal["mesh"][:7], f"+{len(ids) - 8} more bodies"))
    return out, legend


def _hex(c) -> str:
    r, g, b = (int(round(255 * float(x))) for x in c[:3])
    return f"#{r:02X}{g:02X}{b:02X}"


@dataclass
class LinkInfo:
    """One link of an articulated design: a joint that moves, or fused (and why)."""
    label: str                         # "Link 1"
    moves: bool
    text: str                          # "joint (chevron, 40 µm open)" | "fused — the arch is too short …"
    style: str = ""
    k: Optional[int] = None            # a layer where the joint shows (its gap), when known
    xy_mm: Optional[tuple] = None
    size_mm: Optional[float] = None    # the part size at which a fused link would joint (module), when known
    detail: dict = field(default_factory=dict)
    # v1.7 (process rule, "As designed, warn if tight"): a pin that stays though the preset's estimate calls
    # its fit tight — the warning's words ("" = none); the numbers are in ``detail["fit_warning"]``
    warning: str = ""


def _joint_report(cand: Any):
    return next((r for r in (getattr(cand, "ops", None) or []) if getattr(r, "op", "") in JOINT_OPS), None)


def is_separate(cand: Any) -> bool:
    """A design of separate parts: linked bodies the original holds none of (the engine's flag on its G5 report,
    ``params["separate_parts"]``; process rule, "Separate, not articulated") — one design, not the Jointed
    half of a pair."""
    rep = _joint_report(cand)
    return rep is not None and bool((getattr(rep, "params", None) or {}).get("separate_parts"))


def separate_part_rows(cand: Any) -> list[dict]:
    """v1.7 (work-package; process rule, "sure"): the Separate parts card lists PARTS, not links — one row per part,
    "Part 1: prints 88 µm from part 2" — {"part", "line", "why" (the link records that name it), "kind": "separate"};
    [] for any other design.  The link records themselves are unchanged."""
    if not is_separate(cand):
        return []
    rep = _joint_report(cand)
    recs = _structured_links(rep, cand) or []
    near: dict = {}
    why: dict = {}
    laid: dict = {}                                    # v1.7 work-package: part → its record's offset where it is laid apart
    for d in recs:
        idx = [int(x) for x in (d.get("body_index") or [])]
        if len(idx) != 2:
            continue
        gap = d.get("gap_um")
        mv, off = d.get("moved_part"), d.get("offset_mm") or [0.0, 0.0]
        if d.get("apart") and mv is not None and str(mv).isdigit() and math.hypot(*map(float, off[:2])) > 0:
            laid[int(mv) - 1] = (float(off[0]), float(off[1]))
        for a, b in (idx, idx[::-1]):
            near.setdefault(a, {})[b] = gap
            why.setdefault(a, []).append(str(d.get("text") or ""))
    rows = []
    for a in sorted(near):
        by_gap: dict = {}
        for b, gap in sorted(near[a].items()):
            by_gap.setdefault(None if gap is None else round(float(gap)), []).append(b + 1)
        bits = []
        if a in laid:                                  # (process rule, "correct.": laid apart, and said)
            from ..optimize.joints import dir_words
            ox, oy = laid[a]
            bits.append(f"laid apart, {math.hypot(ox, oy):.1f} mm toward {dir_words(ox, oy)} of its place")
        for gap, bs in by_gap.items():
            who = f"part {bs[0]}" if len(bs) == 1 else "parts " + ", ".join(str(x) for x in bs[:-1]) + f" and {bs[-1]}"
            bits.append(f"prints {gap:,.0f} µm from {who}" if gap is not None else f"prints apart from {who}")
        rows.append({"part": a + 1, "line": f"Part {a + 1}: " + "; ".join(bits), "why": " ".join(w for w in why[a] if w),
                     "kind": "separate"})
    return rows


def is_jointed(cand: Any) -> bool:
    return _joint_report(cand) is not None and not is_separate(cand)


def is_solid_body(cand: Any) -> bool:
    """The "solid bodied version" of an articulated STL: low-poly with its links fused (more than one body before)."""
    ops = [getattr(r, "op", "") for r in (getattr(cand, "ops", None) or [])]
    if not any(o in SOLID_OPS for o in ops) or is_jointed(cand):
        return False
    m = getattr(cand, "metrics", None)
    b = dict(getattr(m, "elements", None) or {}).get("bodies") if m is not None else None
    if isinstance(b, (tuple, list)) and len(b) == 2:
        try:
            return int(b[0]) > 1
        except (TypeError, ValueError):
            return False
    rep = next((r for r in cand.ops if getattr(r, "op", "") in SOLID_OPS), None)
    return int((getattr(rep, "elements_before", None) or {}).get("bodies", 1) or 1) > 1


def _structured_links(rep: Any, cand: Any) -> Optional[list]:
    """Structured per-link records when present: OpReport.params["links"] or stack.meta["links"] /
    ["joints"] — dicts with any of style / moves | captured | fused / reason / gap_um / slot_um / k / xy / size_mm."""
    for src in (getattr(rep, "params", None) or {}, (getattr(getattr(cand, "stack", None), "meta", None) or {})):
        for key in ("links", "joints"):
            v = src.get(key) if isinstance(src, dict) else None
            if isinstance(v, (list, tuple)) and v and all(isinstance(x, dict) for x in v):
                return list(v)
    return None


_LINK_RE = re.compile(r"^link\s*(\d+)?\s*(?:\(([^)]*)\))?\s*:\s*(.*)$", re.IGNORECASE)


def links_of(cand: Any) -> list[LinkInfo]:
    """Every link of a jointed candidate: "joint" (it moves) or "fused — <reason>"."""
    rep = _joint_report(cand)
    if rep is None:
        return []
    out: list[LinkInfo] = []
    recs = _structured_links(rep, cand)
    if recs is not None:
        for i, d in enumerate(recs, 1):
            moves = bool(d.get("moves", d.get("captured", not d.get("fused", False))))
            style = str(d.get("style") or d.get("kind") or ("chevron" if moves else ""))
            fused = bool(d.get("fused")) or style == "fused" or (not moves and not style)
            state = str(d.get("state") or "")
            if state == "separate" and not moves:   # v1.1.1 FIX11: parts the original leaves apart — never a "joint"
                text = "separate parts, as in the original" + (
                    f" ({float(d['gap_um']):,.0f} µm open)" if d.get("gap_um") is not None else "")
            elif state == "unheld" and not moves:   # (the hold gate never offers this; said plainly if it shows)
                text = "does not hold — " + str(d.get("hold_text") or "it comes apart")
            elif moves:
                bits = [style or "joint"]
                if d.get("gap_um") is not None:
                    bits.append(f"{float(d['gap_um']):,.0f} µm open")
                text = "joint (" + ", ".join(bits) + ")"
            elif not fused:                   # v1.1 (G2): a joint of this style whose arch does not capture its tongue
                text = f"joint that does not capture ({style})"
            else:
                text = "fused — " + str(d.get("reason") or "no printed joint captures it at this size")
                ja = d.get("joint_at") if isinstance(d.get("joint_at"), dict) else None
                if d.get("size_mm"):
                    text += f" (it joints at ≈ {float(d['size_mm']):g} mm)"
                elif ja and ja.get("width_mm"):        # module: the part size at which it would joint (ours)
                    text += (f" (it joints" + (f" as a {ja['style']}" if ja.get("style") else "")
                             + f" at ≈ {float(ja['width_mm']):.2g} mm wide)")
            xy = d.get("xy_mm") or d.get("xy")
            fw = d.get("fit_warning") if isinstance(d.get("fit_warning"), dict) else None
            warn = str(fw.get("text") or "") if fw and moves else ""
            if warn:                                # a link that still moves, with its warning
                text += f" — warning: {warn}"
            out.append(LinkInfo(label=f"Link {i}", moves=moves, text=text, style=style,
                                k=int(d["k"]) if d.get("k") is not None else None,
                                xy_mm=tuple(xy) if xy is not None else None,
                                size_mm=float(d["size_mm"]) if d.get("size_mm") else None, detail=dict(d),
                                warning=warn))
        return out
    # v1.0 G5 report lines: "link 1: chevron joint (…) — captures the tongue …" / "link (bodies 3 / 4 before fusing):
    # fused — the arch is too short to capture its tongue …"
    n = 0
    for line in getattr(rep, "details", None) or []:
        m = _LINK_RE.match(str(line).strip())
        if not m:
            continue
        n += 1
        body = m.group(3).strip()
        fused = body.lower().startswith("fused") or "before fusing" in (m.group(2) or "")
        if fused:
            reason = body.split("—", 1)[1].strip() if "—" in body else body
            reason = reason.split("; the two parts print", 1)[0].strip()
            out.append(LinkInfo(label=f"Link {n}", moves=False, text=f"fused — {reason}"))
        else:
            style = body.split(" joint", 1)[0].strip() or "joint"
            moves = "does not capture" not in body.lower() and "not capture" not in body.lower()
            gap = (getattr(rep, "params", None) or {}).get("gap_um")
            bits = [style] + ([f"{float(gap):,.0f} µm open"] if gap is not None else [])
            out.append(LinkInfo(label=f"Link {n}", moves=moves, style=style,
                                text=("joint (" + ", ".join(bits) + ")") if moves else
                                f"joint that does not capture — {style}"))
    if not out:
        ea = dict(getattr(rep, "elements_after", None) or {})
        nj, nf = int(ea.get("joints", 0) or 0), int(ea.get("fused_links", 0) or 0)
        out += [LinkInfo(label=f"Link {i + 1}", moves=True, text="joint") for i in range(nj)]
        out += [LinkInfo(label=f"Link {nj + i + 1}", moves=False, text="fused") for i in range(nf)]
    return out


def design_label(cand: Any) -> Optional[str]:
    """"Solid body (links fused)" / "Jointed (N of M links move)" for the two outputs of an articulated STL, else
    None (the candidate's own name stays)."""
    if is_jointed(cand):
        rep = _joint_report(cand)
        own = (getattr(rep, "params", None) or {}).get("jointed_label")
        if isinstance(own, str) and own.strip():     # G5's own label (module): the same text everywhere
            return own.strip()
        links = links_of(cand)
        n = sum(1 for ln in links if ln.moves)
        return f"Jointed ({n} of {len(links)} link{'s' if len(links) != 1 else ''} move)"
    if is_solid_body(cand):
        # v1.2 (B2): the candidate's own name — "Solid body (5 links bridged)" or "Solid body (low-poly)"
        for r in (getattr(cand, "ops", None) or []):
            if getattr(r, "op", "") == "lowpoly_rigid":
                lab = (getattr(r, "params", None) or {}).get("solid_label")
                if isinstance(lab, str) and lab.strip():
                    return lab.strip()
        nm = str(getattr(cand, "name", "") or "")
        return nm if nm.startswith("Solid body") else "Solid body (links fused)"
    return None


#: the two outputs of an articulated STL, in the words the sheet uses (process rule: "both options should be
#: offered, one with the larger joint gap, the other with a fused")
PAIR_TITLES = {"jointed": "Jointed (links move)", "solid": "Solid body (links fused)"}


def articulated_pair(cands: Sequence) -> tuple[Optional[Any], Optional[Any]]:
    """(the jointed candidate, the solid-body candidate) of an optimizer run — the best-ranked of each (either None)."""
    j = next((c for c in cands if is_jointed(c)), None)
    s = next((c for c in cands if is_solid_body(c)), None)
    return j, s


def joint_styles_text(cand: Any) -> str:
    """"1 chevron + 1 strut bracket" — the joint styles of a jointed candidate (module's `params["styles"]`, else
    its per-link records); "" when none is known."""
    rep = _joint_report(cand)
    if rep is None:
        return ""
    st = (getattr(rep, "params", None) or {}).get("styles")
    counts: dict = {}
    if isinstance(st, dict):
        counts = {str(k): int(v or 0) for k, v in st.items()}
    else:
        for ln in links_of(cand):
            if ln.style and ln.style != "fused" and (ln.moves or ln.text.startswith("joint")):
                counts[ln.style] = counts.get(ln.style, 0) + 1
    words = {"bracket": "strut bracket", "chevron": "chevron", "hook": "hook", "assembled": "assembled", "pin": "pin"}
    return " + ".join(f"{n} {words.get(k, k)}{'s' if n != 1 and k in words and k != 'assembled' else ''}"
                      for k, n in counts.items() if n)


def _body_index(cand: Any):
    """(sections, {(k, part): body}, number of bodies) of the candidate's stack — cached on the candidate."""
    hit = getattr(cand, "_g_bodies", None)
    if hit is not None:
        return hit
    st = getattr(cand, "stack", None)
    secs = list(getattr(st, "sections", None) or [])
    out = (secs, {}, 0)
    if secs:
        try:
            from ..optimize.skeleton import section_bodies
            groups = section_bodies(secs)
            owner = {(k, i): b for b, g in enumerate(sorted(groups, key=len, reverse=True)) for k, i in g}
            out = (secs, owner, len(groups))
        except Exception:
            log.debug("section_bodies", exc_info=True)
    try:
        cand._g_bodies = out
    except Exception:
        pass
    return out


def layer_bodies(cand: Any, k: int) -> tuple[list[tuple[int, Any]], Optional[tuple]]:
    """Layer k of the design: [(body, polygon)] and the closest pair of parts of DIFFERENT bodies —
    ((x1, y1), (x2, y2), gap µm) — or None (one body on that layer)."""
    secs, owner, _n = _body_index(cand)
    if not 0 <= k < len(secs) or secs[k] is None:
        return [], None
    from ..optimize.stack import section_parts
    parts = section_parts(secs[k])
    items = [(owner.get((k, i), 0), p) for i, p in enumerate(parts)]
    best = None
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if items[i][0] == items[j][0]:
                continue
            d = float(items[i][1].distance(items[j][1]))
            if best is None or d < best[0]:
                best = (d, i, j)
    if best is None:
        return items, None
    from shapely.ops import nearest_points
    pa, pb = nearest_points(items[best[1]][1], items[best[2]][1])
    return items, ((pa.x, pa.y), (pb.x, pb.y), best[0] * 1000.0)


def joint_layers(cand: Any, max_n: int = 6) -> list[tuple[int, float]]:
    """[(k, closest gap µm)] — the layers where two bodies of the design come closest (the joints' gaps), from its
    stack: module's per-link layers when given, else the bodies' sections (`skeleton.section_bodies`) — one entry
    per pair of bodies, closest first."""
    ks = [ln.k for ln in links_of(cand) if ln.moves and ln.k is not None]
    if ks:
        return [(int(k), float("nan")) for k in ks[:max_n]]
    secs, owner, nb = _body_index(cand)
    if nb < 2:
        return []
    from ..optimize.stack import section_parts
    best: dict = {}
    for k, sec in enumerate(secs):
        parts = section_parts(sec) if sec is not None else []
        if len(parts) < 2:
            continue
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                a, b = owner.get((k, i)), owner.get((k, j))
                if a is None or b is None or a == b:
                    continue
                d = float(parts[i].distance(parts[j]))
                key = (min(a, b), max(a, b))
                if key not in best or d < best[key][1]:
                    best[key] = (k, d)
    out = sorted(((k, d * 1000.0) for k, d in best.values()), key=lambda t: t[1])
    return out[:max_n]


__all__ = ["appslice_from_result", "slice_design", "slice_plan", "design_height_mm", "design_mesh", "stl_bytes",
           "design_name", "mesh_is_current", "design_fail_layers",
           "per_body_supported", "n_shells", "n_bodies", "bodies_text", "bodies_of", "body_colors", "body_face_rgba",
           "LinkInfo", "links_of",
           "design_label", "is_jointed", "is_separate", "separate_part_rows", "is_solid_body", "joint_layers", "layer_bodies", "articulated_pair",
           "joint_styles_text", "PAIR_TITLES"]
