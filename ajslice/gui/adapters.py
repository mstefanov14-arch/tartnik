"""
ajslice.gui.adapters — framework-free display adapters for the desktop app (v0.8).

Everything here composes what `ajslice.services.helpers` (H) already computes into the pieces the Qt widgets show: rich
text from H's markdown fragments, provenance tags, the verdict's tiles and check lines, the layer inspector's lines.
No rule, count or time is computed here — each value comes from an H function, only its presentation changes.
Plain Python: unit-tested without Qt.

Severity words used here: "ok" | "warn" | "fail" | "info" (tokens.STATUS).
"""
from __future__ import annotations

import html as _html
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from ..services import helpers as H

# --------------------------------------------------------------------------- #
# markdown fragments of H → Qt rich text
# --------------------------------------------------------------------------- #
#: Streamlit colour directive → severity (H.widen_lines and friends use :gray / :orange / :green / :red)
MD_COLOUR_SEV = {"gray": "info", "grey": "info", "orange": "warn", "green": "ok", "red": "fail", "blue": "info"}
_GLYPH_SEV = {"●": "info", "▲": "warn", "✓": "ok", "✕": "fail"}
_COLOUR_RE = re.compile(r":(gray|grey|orange|green|red|blue)\[(.*?)\]", re.S)
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*", re.S)


def esc(text: Any) -> str:
    """HTML-escape plain text for a rich-text QLabel."""
    return _html.escape(str(text), quote=False)


def md_inline(text: Any, colours: Optional[dict] = None) -> str:
    """H's markdown fragment → rich text: ``**bold**``, ``:orange[…]`` colour spans (colour = the severity's text
    colour from `colours`, a {sev: '#hex'} map; without it the span is plain), ``\\[`` / ``\\]`` escapes."""
    s = str(text).replace("\\[", "\x01").replace("\\]", "\x02")
    s = esc(s)

    def colour(m: re.Match) -> str:
        sev = MD_COLOUR_SEV.get(m.group(1), "info")
        inner = m.group(2)
        if colours and sev in colours:
            return f'<span style="color:{colours[sev]}">{inner}</span>'
        return inner
    for _ in range(2):                                   # nested once at most in H's lines
        s = _COLOUR_RE.sub(colour, s)
    s = _BOLD_RE.sub(r"<b>\1</b>", s)
    return s.replace("\x01", "[").replace("\x02", "]")


def md_status(text: Any) -> tuple[str, str]:
    """(severity, the line without its leading status glyph) for an H line that starts with a colour directive and
    a glyph, e.g. ':orange[▲ **Pattern not kept …**] — …' → ('warn', '**Pattern not kept …** — …').  Lines without
    a marker are 'info'.  The glyph is dropped: the StatusLine draws the icon."""
    s = str(text).strip()
    m = re.match(r":(gray|grey|orange|green|red|blue)\[\s*([●▲✓✕])\s*(.*?)\](.*)$", s, re.S)
    if m:
        sev = MD_COLOUR_SEV.get(m.group(1), "info")
        inner, rest = m.group(3), m.group(4)
        return sev, (inner + rest).strip()
    m = re.match(r"([●▲✓✕])\s*(.*)$", s, re.S)
    if m:
        return _GLYPH_SEV[m.group(1)], m.group(2)
    return "info", s


# --------------------------------------------------------------------------- #
# provenance tags (H.field_provenance / H.prov_tags) → pills
# --------------------------------------------------------------------------- #
#: H.prov_tags label → the `tag` property of a QLabel[role=tag] (style.py)
TAG_STYLE = {"preset": "preset", "default": "default", "ours": "default", "ASSUMED": "assumed",
             "VERIFY": "verify", "MISSING": "assumed", "measured": "measured", "yours": "user"}
#: one pill per row: the strongest tag (the others are in the tooltip)
_TAG_RANK = {"ASSUMED": 0, "MISSING": 0, "VERIFY": 1, "measured": 2, "ours": 3, "default": 4, "preset": 5,
             "yours": 6}


def prov_source(profile, f: str) -> str:
    """The whole source line of field `f` — the tooltip text `H.prov_tags_html` puts in its title attribute (same
    composition: the caption text, plus the preset note when the caption cut it short)."""
    kind, text = H.field_provenance(profile, f)
    note = str(profile.preset_notes.get(f, "") or "")
    head, sep, tail = text.partition(" — ")
    if not note or note in text:
        return ui_marks(text)
    if sep and tail and note.startswith(tail.rstrip("…")):
        return ui_marks(f"{head} — {note}")
    return ui_marks(f"{text} — {note}")         # v1.3: the tooltip says "(est.)", never "(ours)"


def field_tags(profile, f: str) -> list[tuple[str, str]]:
    """[(label, tag style)] for a settings row, strongest first.  The labels are `H.prov_tags` (preset / ours /
    default / ASSUMED / VERIFY / MISSING); a preset value whose note starts with "measured" is shown as `measured`
    (its note says so — the 300-NMC preset); a value you typed with no marker left shows `yours`."""
    kind, text = H.field_provenance(profile, f)
    tags = [lbl for lbl, _ in H.prov_tags(kind, text)]
    note = str(profile.preset_notes.get(f, "") or "")
    if "preset" in tags and note.startswith("measured"):
        tags = ["measured" if t == "preset" else t for t in tags]
    if kind == "user" and not tags:
        tags = ["yours"]
    tags = sorted(dict.fromkeys(tags), key=lambda t: _TAG_RANK.get(t, 9))
    # v1.3: our own estimate shows as "est." (written files keep "(ours)")
    return [("est." if t == "ours" else t, TAG_STYLE.get(t, "default")) for t in tags]


# --------------------------------------------------------------------------- #
# the profile: H.build_profile + the v0.8 field H does not list yet (ADAPTER — see the note)
# --------------------------------------------------------------------------- #
#: preset fields the settings edit that `H.PROFILE_WIDGET_FIELDS` may not list yet.  v0.8: the shutter-time baseline
#: (`shutter_cycle_s`, "Time per feature").  While H does not list a field, `build_profile` below applies a CHANGED
#: value on top of `H.build_profile` exactly as H does for its own fields (value + `user_supplied`); once H
#: lists the field, H handles it and this adapter does nothing.
#: The growth margin (`growth_margin`, "Growth margin") is not a preset value: its default is 0 (none).
EXTRA_WIDGET_FIELDS: tuple[str, ...] = ("shutter_cycle_s", "growth_margin")


def _preset_value(nozzle, f: str):
    from ..model import ProcessProfile
    return getattr(ProcessProfile.from_nozzle(nozzle), f, None)


def preset_defaults(nozzle) -> dict:
    """`H.preset_defaults` + the EXTRA_WIDGET_FIELDS (the preset's value, None when it has none)."""
    d = dict(H.preset_defaults(nozzle))
    for f in EXTRA_WIDGET_FIELDS:
        if f not in d:
            d[f] = _preset_value(nozzle, f)
    return d


def build_profile(nozzle, values: dict, confirmed: Sequence[str] = ()):
    """`H.build_profile(nozzle, values, confirmed)` — plus a changed EXTRA_WIDGET_FIELDS value H does not handle yet."""
    import dataclasses
    prof = H.build_profile(nozzle, values, confirmed=confirmed)
    for f in EXTRA_WIDGET_FIELDS:
        if f in H.PROFILE_WIDGET_FIELDS or f not in values:
            continue
        v, d = values.get(f), _preset_value(nozzle, f)
        if H._differs(v, d):
            prof = dataclasses.replace(prof, **{f: float(v)},
                                       user_supplied=tuple(dict.fromkeys([*prof.user_supplied, f])))
    return prof


# --------------------------------------------------------------------------- #
# presets
# --------------------------------------------------------------------------- #
def preset_entry(nozzle) -> dict:
    from ..model import NOZZLE_PRESETS
    return dict(NOZZLE_PRESETS.get(nozzle) or {})


#: a preset's growth range per type, in the words the settings use
_GROWTH_WORDS = {"pillar": "pillars", "wall": "walls", "pad": "pads"}


def preset_growth_line(nozzle) -> tuple[str, str]:
    """(caption, tooltip) for a preset whose calibration record keeps a growth range: the low end per type, which the
    leans are judged and designed at — "Leans judged at the measured low end: pillars 2.9 µm per layer (typical 3.6)."
    ("", "") for a preset without one (every built-in preset)."""
    from ..model import growth_low_from_entry
    rng = growth_low_from_entry(preset_entry(nozzle))
    if not rng:
        return "", ""
    parts = [(w, rng[k]) for k, w in _GROWTH_WORDS.items() if k in rng]
    if len(parts) == 1:
        w, r = parts[0]
        cap = f"Leans judged at the measured low end: {w} {r['low']:.3g} µm per layer (typical {r['typical']:.3g})."
    else:
        cap = ("Leans judged at the measured low end: " + ", ".join(f"{w} {r['low']:.3g}" for w, r in parts)
               + " µm per layer.")
    tip = ("This preset was fitted on the calibration coupon and keeps the spread of each growth it measured. Leans "
           "are judged, and asked angles turned into steps, at the low end, so they hold on a print that grows less: "
           + "; ".join(f"{w} {r['low']:.3g} µm per layer (typical {r['typical']:.3g})" for w, r in parts) + ".")
    return cap, tip


def preset_is_measured(nozzle) -> bool:
    """A preset fitted from a calibration coupon: it carries a `calibration` block or "measured …" notes."""
    e = preset_entry(nozzle)
    if e.get("calibration"):
        return True
    return any(str(v).startswith("measured") for v in (e.get("notes") or {}).values())


def preset_table_path() -> str:
    from ..model import _DEFAULT_PRESET_FILE
    return str(os.environ.get("AJSLICE_NOZZLES") or _DEFAULT_PRESET_FILE)


def preset_error_line() -> Optional[str]:
    """The Streamlit app's one line when the preset table could not be read (else None)."""
    from .. import model as _model
    err = getattr(_model, "PRESET_ERROR", None)
    if not err:
        return None
    fix = ("fix that file or unset $AJSLICE_NOZZLES" if os.environ.get("AJSLICE_NOZZLES")
           else "fix ajslice/config/nozzles.json")
    return f"{err} — {fix}, then restart ajslice."


# --------------------------------------------------------------------------- #
# the verdict: tiles + check lines (the Streamlit verdict_panel, same H calls in the same order)
# --------------------------------------------------------------------------- #
@dataclass
class Tile:
    label: str
    value: str
    help: str = ""
    status: Optional[str] = None

    def __post_init__(self) -> None:            # v1.3: a tile's tooltip says "(est.)", never "(ours)"
        self.help = ui_marks(self.help)


@dataclass
class Verdict:
    kind: str                      # "empty" | "fail" | "warn" | "ok"
    headline: str                  # rich text (H.verdict_line, markdown → html)
    reasons: list[str]             # rich text, for the Why list
    tiles: list[Tile]
    counts_line: str               # rich text caption under the tiles
    time_line: Optional[str]
    checks: list[tuple[str, str]]  # (severity, rich text)
    min_size: Optional[dict] = None  # {height_um, text} for "Slice at H µm" (STL, nothing to print)
    min_size_none: Optional[str] = None
    # v1.0 (B1, progressive disclosure — ui/plain.py): what the inspector shows BY DEFAULT
    plain_headline: str = ""         # "199 of 200 layers fail." (plain, no codes)
    chip_text: str = ""              # "does not print as is"
    layer_counts: dict = field(default_factory=dict)   # {"fail": n, "warn": n} layers (the chips)
    lines: list = field(default_factory=list)          # [PlainLine] — one plain sentence each, worst first
    plain_note: Optional[str] = None                   # zero height / nothing to print / no layers (one sentence)
    optimize: Optional[dict] = None  # {code, reason, pattern} — the "Slice as is / Optimize for AJ…" prompt (STL)


@dataclass
class PlainLine:
    """One plain sentence of the default inspector (a range group, a whole-model flag, the pattern) and its
    "Why ▾" rationale (ui.plain.Rationale)."""
    severity: str                  # "fail" | "warn"
    sentence: str
    rationale: Any = None
    k0: Optional[int] = None       # the first layer it is about (click → that layer)
    code: str = ""


def plain_lines(plan, summary: dict, statuses: Sequence, ranges: Sequence) -> list[PlainLine]:
    """The default inspector's sentences (ui/plain.py): one per group of ranges told by the same reason (FAIL first),
    then whole-model flags no range covers, then "pattern not kept"."""
    from ..services import plain as P
    prof = plan.profile
    meaning = {c: v[1] for c, v in H.CODE_INFO.items()}
    out: list[PlainLine] = []
    covered: set = set()
    for g in P.group_ranges(ranges, plan.flags, max_groups=0, statuses=statuses):
        fl = [f for f in plan.flags if f.k is not None and sev_of(f.severity) == g.severity
              and any(a <= int(f.k) <= b for a, b in g.runs) and f.code not in P.INFO_CODES]
        r = P.range_rationale(g.codes, g.runs, g.severity, profile=prof, flags=fl, z_um=g.z_um, n_layers=g.n_layers,
                              code_meaning=meaning, stack_layers=plan.n_layers)
        out.append(PlainLine(g.severity, g.sentence(), r, g.k0, g.code))
        covered |= set(g.codes)
    model = [f for f in plan.flags if f.k is None and sev_of(f.severity) in ("fail", "warn")
             and f.code not in P.INFO_CODES and f.code not in covered]
    for code in dict.fromkeys(f.code for f in sorted(model, key=lambda f: 0 if sev_of(f.severity) == "fail" else 1)):
        fl = [f for f in model if f.code == code]
        sev = "fail" if any(sev_of(f.severity) == "fail" for f in fl) else "warn"
        sl = sliver_info(plan) if code == "SUBTRACE" else None
        if sl is not None and sl["all"]:                # v1.1 fix round (F2): slicing noise, not a lost part
            r = P.Rationale(heading="Why tiny slivers are skipped",
                            rows=[("Slivers", f"{sl['n']:,}"), ("Total area", f"{sl['area_um2']:,.2f} µm²"),
                                  ("Largest", f"{sl['max_um2']:,.2f} µm²"),
                                  ("Limit", f"< {sl['limit_um2']:,.2f} µm² each — {P.SLIVER_TRACE_SHARE:g} of one "
                                            f"trace's area ({prof.line_width_um:g} µm square) [ASSUMED]"),
                                  ("One droplet", f"≈ {sl['arc_disc_um2']:,.0f} µm²")],
                            bullets=["Slicing a curved or fused outline leaves pieces far smaller than one droplet; "
                                     "the slicer skips them and prints everything else.",
                                     "No part of the design is left out: every contour wider than these slivers "
                                     "prints."],
                            basis=[ln for f in fl[:3] for ln in P.split_para(f.message)])
            out.append(PlainLine("info", P.sliver_sentence(sl["n"], sl["area_um2"]), r, None, "SLIVER"))
            continue
        r = P.Rationale(heading=f"Why the whole model is flagged ({code})",
                        rows=[("Check", code), ("Flags", f"{len(fl):,}")],
                        bullets=[f"{code}: {meaning.get(code) or P.code_sentence(code, sev)}."]
                        + ([P.CODE_HELP[code]] if code in P.CODE_HELP else []),
                        basis=[ln for f in fl[:3] for ln in P.split_para(f.message)])
        out.append(PlainLine(sev, P.model_sentence(code, sev), r, None, code))
    wd = (summary or {}).get("widened") or {}
    closed, narrow, merged = (int(wd.get(k) or 0) for k in ("gaps_closed", "gaps_narrowed", "merged_features"))
    if closed or narrow or merged:
        rows = [("Gaps checked", f"{int(wd.get('gaps_checked') or 0):,}"), ("Closed", f"{closed:,}"),
                ("Narrowed", f"{narrow:,}")]
        if merged:
            rows.append(("Merged lines", f"{merged:,}"))
        rows.append(("Limit", f"{prof.min_trace_um:g} µm min trace · {P.clearance_limit(prof, plan.n_layers)}"))
        if wd.get("keep_gaps_factor"):
            rows.append(("Keeps 95 % at", f"×{float(wd['keep_gaps_factor']):.3g} this size (est.)"))
        r = P.Rationale(heading="Why the pattern is not kept", rows=rows,
                        bullets=["Lines thinner than one printed trace are widened to one trace; where two of them sit "
                                 "closer than that, their footprints merge and the gap between them closes.",
                                 P.CODE_HELP["GAP"]],
                        basis=[ln for x in H.widen_lines(summary, prof) for ln in P.split_para(md_status(x)[1]
                                                                                              .replace("**", ""))])
        out.append(PlainLine("warn", P.pattern_sentence(closed, narrow), r, None, "PATTERN"))
    return out


def sliver_info(plan) -> Optional[dict]:
    """The contours the min-trace filter dropped, as slivers (v1.1 fix round, F2): {"n", "area_um2", "max_um2",
    "limit_um2", "arc_disc_um2", "all"} — "all" when EVERY dropped contour is listed and smaller than
    `ui.plain.SLIVER_TRACE_SHARE` of one trace's area (line width²); None when nothing was dropped."""
    from ..services import plain as P
    layers = list(getattr(plan, "layers", None) or [])
    total = sum(int(getattr(L, "dropped_subtrace", 0) or 0) for L in layers)
    if total <= 0:
        return None
    w = float(plan.profile.line_width_mm)
    lim = P.SLIVER_TRACE_SHARE * w * w
    polys = [p for L in layers for p in (getattr(L, "dropped_polygons", None) or []) if p is not None]
    small = [float(p.area) for p in polys if float(p.area) < lim]
    d = float(plan.profile.droplet_mm)
    return dict(n=len(small), area_um2=sum(small) * 1e6, max_um2=max(small, default=0.0) * 1e6, limit_um2=lim * 1e6,
                arc_disc_um2=3.141592653589793 * (d / 2.0) ** 2 * 1e6, total=total,
                all=bool(small) and len(polys) == total and len(small) == total)


def optimize_offer(plan, summary: dict, statuses: Sequence, lines: Sequence[PlainLine], *, stl_mode: bool,
                   optimized: bool = False) -> Optional[dict]:
    """The "Slice as is / Optimize for AJ…" prompt (PLAN_v1.0 §3 E): after a SLICE (STL) with FAIL layers or "pattern
    not kept" — {code, reason, pattern}; None otherwise (an OK / WARN-only slice, a parametric structure).

    v1.1 fix round (F2): never for an optimized design (``optimized``: one the optimizer made in this
    session, or a reopened STL ajslice exported — its header) — it is already redesigned."""
    from ..services import plain as P
    if optimized or not stl_mode or not plan.n_layers or plan.predicted_features() == 0:
        return None
    c = H.status_counts(statuses or [])
    pattern = any(ln.code == "PATTERN" for ln in lines)
    detail = any(ln.code == "DETAIL" for ln in lines)
    if not c.get("fail") and not pattern and not detail:
        return None
    fails = [ln for ln in lines if ln.severity == "fail" and ln.code not in ("PATTERN", "DETAIL")]
    code = fails[0].code if fails else ("PATTERN" if pattern else ("DETAIL" if detail else None))
    return dict(code=code, reason=P.optimize_reason(code, pattern=pattern), action=P.optimize_action(code),
                pattern=pattern)


#: v1.3: an attribution or a decision leftover inside a core line — a name with a date, a decision number, a
#: review item number — never shown; a bracket or parenthesis left empty goes with it
_WHO_WHEN = re.compile(r"\bMike(?:'s)?(?:,?\s+\d{4}-\d{2}-\d{2}(?:\s+\d{1,2}:\d{2})?)?|\bD-\d{3}\b|\bQA ?m\d+\b")
_VERSION_TAG = re.compile(r"(?<![\w.])v\d+\.\d+(?:\.\d+)?:\s*")
_GROUP = re.compile(r"\(([^()]*)\)|\[([^\[\]]*)\]")


def _drop_who_when(t: str) -> str:
    def group(m: re.Match) -> str:
        paren = m.group(1) is not None
        inner = m.group(1) if paren else m.group(2)
        if not _WHO_WHEN.search(inner):
            return m.group(0)
        parts = [p.strip() for p in re.split(r"[,;]", inner)]
        keep = [p for p in parts if p and not _WHO_WHEN.fullmatch(p) and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", p)]
        keep = [_WHO_WHEN.sub("", p).strip() for p in keep]
        keep = [p for p in keep if p]
        if not keep:
            return ""
        return ("(" if paren else "[") + ", ".join(keep) + (")" if paren else "]")
    if not (_WHO_WHEN.search(t) or _VERSION_TAG.search(t)):
        return t
    t = _VERSION_TAG.sub("", _GROUP.sub(group, t))
    return re.sub(r"[ \t]+([.,;:])", r"\1", re.sub(r"[ \t]{2,}", " ", t)).strip()


#: v1.3 (2026-11-07): "300 um" as the app shows it — "300 µm" (the preset table's notes are ASCII; display only)
_UM = re.compile(r"(?<=\d)\s?um\b")


def um_text(text: Any) -> str:
    """`text` with "um" after a number shown as "µm" ("~30 um", "300-500 um", "1.7 um/layer")."""
    return _UM.sub(" µm", str(text or ""))


def preset_short(n: Any) -> str:
    """v1.3: a preset as a combo or a menu shows it — its id and the machine, ≤ 6 words ("300-LFP · Optomec
    AJ300, 300 µm nozzle"); `preset_label` (the note, [ASSUMED], the measurement date) is the item's tooltip."""
    short = um_text(preset_label(n).split(" — ", 1)[0].split(" (", 1)[0].split(" [", 1)[0]).strip()
    return short if str(n) in short else f"{n} · {short}"


def when_text(stamp: Any) -> str:
    """v1.3 fix round (2026-11-07): an ISO time stamp as the app shows it — "7 Nov 2026, 12:28" (the stamp itself is
    the tooltip); a stamp it cannot read comes back as given."""
    import datetime as _dt
    try:
        t = _dt.datetime.fromisoformat(str(stamp).strip().replace("Z", "+00:00"))
    except ValueError:
        return str(stamp)
    return f"{t.day} {t:%b %Y}" + (f", {t:%H:%M}" if "T" in str(stamp) or " " in str(stamp).strip() else "")


def preset_label(n: Any) -> str:
    """`H.nozzle_label(n)` with "µm" (a tooltip's whole label)."""
    return um_text(H.nozzle_label(n))


def ui_marks(text: str) -> str:
    """v1.2 (2026-11-05): a core line shown in the app says "(est.)" where written files say "(ours)";
    "Est. … time (ours)" needs no second mark.  v1.3: every form of the mark — "(ours, …)", "(…, ours)",
    "(est., ours)" — and no attribution, decision ID or version tag ("v0.7: ") in app text."""
    t = um_text(text)                           # v1.3 (2026-11-07): "µm", never "um"
    for k in ("Est. print time", "Est. deposition time", "deposition"):
        t = t.replace(f"{k} (ours)", k)
    t = t.replace("(est., ours)", "(est.)").replace("est., ours)", "est.)")
    t = re.sub(r"\(ours[,;]\s*", "(est., ", t)
    t = re.sub(r"[,;]\s*ours\)", ", est.)", t)
    t = t.replace("(ours)", "(est.)")
    return code_names(layer_words(_drop_who_when(t)))


_CODE_RE: Optional[re.Pattern] = None


def code_names(text: str) -> str:
    """v1.6: a check code with an underscore ("STRUT_DROP", "FILL_GAP", "OPEN_MESH" …) is an identifier — the
    app says its plain short name instead ("strut covered in part by one drop"); codes without one ("ANGLE") stay
    where the app shows them as codes (the Checks row, Engineering detail)."""
    global _CODE_RE
    if _CODE_RE is None:
        from ..services import plain as P
        codes = set(H.CODE_INFO) | set(P.CODE_PLAIN) | set(P.INFO_CODES) | set(P.CODE_PRIORITY)
        codes = sorted((c for c in codes if "_" in c and H.code_short(c) != c), key=len, reverse=True)
        _CODE_RE = re.compile(r"(?<![\w])(" + "|".join(map(re.escape, codes)) + r")(?![\w])") if codes else \
            re.compile(r"(?!x)x")
    return _CODE_RE.sub(lambda m: H.code_short(m.group(1)), str(text))


#: v1.6: "k 0–49", "k 3, 7–9 and 2 more ranges", "k=12" — the code's letter for a layer, as the core writes it
_N = r"\d+(?:,\d{3})*"
_K_NUM = re.compile(rf"(?<![\w.\-/])k(?: |\s*=\s*)({_N}(?:\s*[–-]\s*{_N})?(?:, {_N}(?:\s*[–-]\s*{_N})?)*)")


def layer_words(text: str) -> str:
    """v1.6: the app says "layer 12" / "layers 0–49", never "k 12" — lab-mates read words, not the
    code's letter.  At the start of a line the word is capitalised ("Where: Layers 0–49")."""
    def one(m: re.Match) -> str:
        nums = m.group(1)
        word = "layers" if ("–" in nums or "-" in nums or ", " in nums) else "layer"
        if m.start() == 0:
            word = word.capitalize()
        return f"{word} {nums}"
    return _K_NUM.sub(one, str(text))


def reference_count_note(plan) -> str:
    """' Includes the reference set: …' for a plan that carries the reference pillar and wall (`ajslice.refset`):
    how many of the predicted features (and of the time) are theirs; '' without one."""
    rs = getattr(plan, "reference_set", None)
    if rs is None or not hasattr(rs, "count"):
        return ""
    n = int(rs.count(plan)) * max(1, int(getattr(plan, "passes", 1) or 1))
    return (f" Includes the reference set: {n:,} features (one pillar Arc and one wall a layer), also counted in the "
            "print time.")


def print_time_tile(summary: dict, empty: bool) -> Optional[Tile]:
    """The time tile from `summary()["print_time"]` (H.print_time_info): the total (deposition + travel, + shutter
    when the preset times it) when the pipeline gives one, else the deposition time."""
    pti = H.print_time_info(summary)
    if not pti:
        return None
    pt = summary.get("print_time") or {}
    total = pt.get("total_seconds")
    label = "Est. print time" if total is not None else "Deposition time"
    if empty:
        return Tile(label, "—", "Nothing to deposit at this size.")
    value = H.fmt_hours(float(total)) if total is not None else str(pti["value"])
    help_ = pti["help"] + (f" Total: {pt['total_text']}." if pt.get("total_text") else "")
    return Tile(label, value or "—", ui_marks(help_))          # v1.3: the tile's tooltip says "(est.)"


def detail_lines(reasons: Sequence) -> list[PlainLine]:
    """DETAIL reasons of `candidates.diagnose` (F1: a scalloped edge finer than one printed line) → ONE
    warning sentence; every reason's numbers in its Why dropdown (the first one's rows, the others' sentences in the
    Basis)."""
    from ..services import plain as P
    ds = [r for r in reasons or () if getattr(r, "code", "") == "DETAIL"]
    if not ds:
        return []
    r0 = ds[0]
    rat = P.detail_rationale(getattr(r0, "detail", None), int(r0.k0), int(r0.k1))
    for r in ds[1:]:
        rat.basis += P.split_para(P.fix_layers((getattr(r, "detail", None) or {}).get("plain") or ""))
    return [PlainLine("warn", P.detail_sentence(getattr(r0, "detail", None)), rat, int(r0.k0), "DETAIL")]


def verdict_for(plan, summary: dict, statuses: Sequence, ranges: Sequence, lean: Sequence, *, stl_mode: bool,
                outline_only: bool = False, result_sug: Optional[dict] = None, colours: Optional[dict] = None,
                zero_height: bool = False, reasons: Sequence = (), optimized: bool = False) -> Verdict:
    """Everything the verdict card shows for a plan (the Streamlit `verdict_panel`).  ``optimized`` (v1.1 fix round,
    F2): the plan is an optimized design — no "Optimize for AJ…" offer (`optimize_offer`)."""
    prof = plan.profile
    head = H.verdict_headline(plan, statuses, summary)
    line, bits = H.verdict_line(head, prof.min_trace_um)
    empty = head["kind"] == "empty"
    md = lambda s: md_inline(s, colours)

    # minimum printable size offer (U1)
    min_size, min_none = None, None
    if empty and stl_mode and (zero_height or not plan.n_layers):
        # no layers at all: no size advice applies (round 2)
        min_none = ("The model has no height (z extent 0) — nothing to slice. A flat sheet has no layers; give the part "
                    "a thickness in CAD." if zero_height else
                    "This size gives no layers — nothing to slice (see Notes); a taller target height gives layers.")
    elif empty and stl_mode:
        sug = result_sug or {}
        m, h_mm = sug.get("min_scale"), sug.get("min_height_mm")
        if not m or not h_mm:
            min_none = ("The min-printable-scale check found no printable size for this model — try a smaller arc "
                        "diameter or min trace (settings).")
        else:
            h_um = float(h_mm) * 1000.0
            n = H.n_layers_for(float(h_mm), prof.layer_height_mm)
            surv = float(sug.get("survive_fraction") or 0.95)
            min_size = dict(height_um=round(h_um, 2), text=(
                f"<b>Minimum printable size:</b> ×{float(m):.4g} → {h_um:,.1f} µm tall"
                + (f", {n:,} layers" if n else "") + f" — ≥ {surv:.0%} of the wall area at least the "
                f"{prof.min_trace_um:g} µm min trace thick (est.)."))

    # tiles
    m = H.plan_metrics(plan)
    pred = summary.get("predicted_features", m["predicted_features"])
    dz = prof.layer_height_um
    tiles = [Tile("Layers", f"{m['layers']:,}",
                  f"{m['layers']:,} layers × {dz:g} µm = {m['layers'] * dz:,.1f} µm [ASSUMED layer height]."),
             Tile("Predicted features",                 # v1.6.0 (UI review UI-05): the count the .prg will hold
                  ((f"{int(pred):,} + 1 box" if plan.cal_box_mm else f"{int(pred):,}")
                   if isinstance(pred, (int, float)) else str(pred)),
                  "Geometry only: 1 AutoCAD entity = 1 PRG feature (× passes). "
                  + (f"+1 feature ({int(pred) + 1:,}) for the calibration box: it prints, its text does not (M7)."
                     if plan.cal_box_mm else "No calibration square in this plan.")
                  + reference_count_note(plan))]
    tt = print_time_tile(summary, empty)
    if tt:
        tiles.append(tt)
    if statuses:
        c = H.status_counts(statuses)
        tiles.append(Tile("Fail / warn / ok", f"{c['fail']:,} / {c['warn']:,} / {c['ok']:,}",
                          "✕ fail / ▲ warn / ✓ ok layers, as in the layer-status strip of the workspace (ok includes "
                          f"INFO layers). {len(ranges or []):,} failure range(s), listed in the inspector.",
                          status="fail" if c["fail"] else ("warn" if c["warn"] else "ok")))

    # the counts caption
    sub = H.subtrace_info(summary)
    mt = prof.min_trace_um
    frac = f" ({sub['area_fraction']:.1%} of the contour area)" if sub["area_fraction"] is not None else ""
    counts = [f"columns (Arc) <b>{m['columns']:,}</b>", f"paths (LWPOLYLINE) <b>{m['paths']:,}</b>",
              f"dropped sub-trace <b>{sub['dropped']:,}</b> contour(s) narrower than {mt:g} µm{frac}"]
    if sub["closed_holes"] is not None:
        counts.append(f"closed sub-trace holes <b>{sub['closed_holes']:,}</b> [ASSUMED rule]")
    counts_line = " · ".join(counts) + " — all counted by Tartnik from every layer."
    pti = H.print_time_info(summary)
    time_line = esc(ui_marks(pti["line"])) if pti and not empty else None
    if time_line:                                # v1.1 (S2): the estimate leaves out the strut-drop slowdown — said once
        from ..services.plain import strut_drop_time_note
        tn = strut_drop_time_note(plan.flags)
        if tn:
            time_line = f"{time_line} {esc(tn)}"

    # one line per check
    checks: list[tuple[str, str]] = []
    ov = H.overhang_verdict(summary)
    if ov:
        sev = ov["severity"]
        checks.append(("info" if empty else sev, f"<b>Overhang {sev.upper()}</b> — {esc(ov['text'])}."))
    elif stl_mode:
        checks.append(("warn", "<b>No mesh overhang report</b> (see the Notes tab)."))
    else:
        checks.append(("info", "No mesh: no surface-overhang report (parametric plan) — column lean is checked."))
    fc = [c for c in H.flag_code_counts(plan.flags) if c["severity"] in ("fail", "warn")]
    if not fc:
        checks.append(("ok", "<b>No WARN / FAIL flags</b>"))
    else:
        parts = []
        for sev in ("fail", "warn"):
            part = [f"{esc(c['code'])} ×{c['count']:,}" for c in fc if c["severity"] == sev]
            if part:
                word = f"<b>{sev.upper()}</b>"
                if colours and sev in colours:
                    word = f'<span style="color:{colours[sev]}">{word}</span>'
                parts.append(word + " " + " · ".join(part))
        checks.append(("fail" if any(c["severity"] == "fail" for c in fc) else "warn", "&nbsp;&nbsp;&nbsp;".join(parts)))
    rows = H.lean_table(lean or [], prof.critical_angle_deg)
    if rows:
        n_below = sum(1 for r in rows if r.get("below_critical"))
        checks.append(("fail" if n_below else "ok",
                       f"{n_below} of {len(rows)} column(s) lean below {prof.critical_angle_deg:g}° from the substrate."))
    dc = H.dropped_layer_counts(plan)
    if not empty and (dc["fail"] or dc["warn"]):
        if dc["fail"]:
            checks.append(("fail", f"<b>{dc['fail']:,} layer(s) print nothing</b> (DROPPED: every contour narrower than "
                                   f"{mt:g} µm) — grey dashed in the 2D view."))
        if dc["warn"]:
            checks.append(("warn", f"<b>{dc['warn']:,} layer(s) lose part of their area</b> (DROPPED: ≥ 5 % narrower "
                                   f"than {mt:g} µm [ASSUMED]) — grey dashed in the 2D view."))
    fl = H.fillet_line(summary)
    if fl:
        checks.append(("info", esc(fl)))
    if stl_mode and outline_only:
        checks.append(("info", "Outlines only (vase mode): solid sections print their outline, no infill."))
    for ln in H.widen_lines(summary, prof):
        sev, rest = md_status(ln)
        checks.append((sev, md(rest)))
    unconf = H.unconfirmed_critical(prof)
    if unconf:
        checks.append(("warn", "<b>Taken from the preset / default, not confirmed by you:</b> " + esc("; ".join(unconf))
                       + " — [ASSUMED]; tick “These are my values” in Settings › Process."))
    note = H.compact_note(summary, prof)
    if note:
        checks.append(("info", esc(str(note).replace("sidebar → Advanced", "Settings › Advanced"))))

    # v1.0: the plain default view (ui/plain.py)
    from ..services import plain as P
    lines = plain_lines(plan, summary, statuses, ranges) if not empty else []
    dlines = detail_lines(reasons) if not empty else []
    lines += dlines
    kind = head["kind"]
    title = head.get("title", "")
    if dlines and kind == "ok":                          # it prints, but a design element is lost at this size
        kind, title = "warn", "Prints, but loses a detail"
    lc = H.status_counts(statuses) if statuses else {}
    note = None
    if empty:
        if zero_height:
            note = P.zero_height_sentence()
        elif not plan.n_layers:
            note = P.no_layers_sentence()
        else:
            note = P.nothing_sentence("narrower than" in str(head.get("detail") or ""))
    return Verdict(kind=kind, headline=md(line), reasons=[md(b) for b in bits], tiles=tiles,
                   counts_line=counts_line, time_line=time_line, checks=checks, min_size=min_size,
                   min_size_none=min_none, plain_headline=P.verdict_plain(kind, title),
                   chip_text=P.VERDICT_CHIP.get(kind, ""),
                   layer_counts={k: int(lc.get(k, 0)) for k in ("fail", "warn")}, lines=lines, plain_note=note,
                   optimize=optimize_offer(plan, summary, statuses, lines, stl_mode=stl_mode, optimized=optimized))


# --------------------------------------------------------------------------- #
# the layer inspector (the Streamlit inspector() + why_panel())
# --------------------------------------------------------------------------- #
@dataclass
class LayerView:
    k: int
    n: int
    header: str                               # "Layer 12 of 199 · z = 26.0 µm (slice plane)"
    z_text: str = ""                          # v1.0: "z = 26.0 µm" (the panel's second line; the header is its tooltip)
    status: Optional[str] = None              # severity of the layer status, None without statuses
    codes_text: str = ""                      # H.codes_plain
    overhang_note: Optional[str] = None
    empty_note: Optional[str] = None
    ok_title: Optional[str] = None            # "Layer k is OK"
    ok_text: Optional[str] = None
    question: Optional[str] = None            # "Why does layer k fail?"
    q_sev: Optional[str] = None
    q_codes: str = ""
    disagree: Optional[str] = None
    text: Optional[str] = None
    other: list[str] = field(default_factory=list)
    spots: list[dict] = field(default_factory=list)
    caption: Optional[str] = None
    note: Optional[str] = None
    sentence: str = ""                        # v1.0: ONE plain sentence for the layer (ui/plain.py)
    rationale: Any = None                     # v1.0: the "Why" dropdown's content (ui.plain.Rationale)
    sentence_tip: str = ""                    # v1.3 fix round: the sentence a "Part of layers … above." stands for


def said_once(lv: "LayerView", lines: Sequence) -> "LayerView":
    """v1.3 fix round (2026-11-07): a layer whose sentence is word for word a verdict line's ("Layers 1–199: a column
    leans further than the ink can stack." above, "A column leans further …" for layer 199) says "Part of layers 1–199
    above." ("See layer 0 above." for a one-layer line) — the sentence is said once on the screen; it is the line's
    tooltip.  `lines`: the verdict's PlainLines."""
    full = str(lv.sentence or "").strip()
    # v1.6: a layer with two reasons says two sentences ("A column leans … . A strut printed as one drop …"):
    # the first is compared, the second stays after it
    m = re.match(r"(.+?\.)\s+(?=[A-Z])(.*)$", full)
    first, more = (m.group(1), m.group(2)) if m else (full, "")
    s = first.rstrip(".").lower()
    if not s:
        return lv
    for ln in lines or []:
        head, sep, tail = ui_marks(getattr(ln, "sentence", "") or "").partition(": ")
        if not sep or tail.strip().rstrip(".").lower() != s or not head.startswith("Layer"):
            continue
        for a, b in re.findall(r"(\d[\d,]*)(?:–(\d[\d,]*))?", head):
            k0, k1 = int(a.replace(",", "")), int((b or a).replace(",", ""))
            if k0 <= int(lv.k) <= k1:
                lv.sentence_tip = lv.sentence
                lv.sentence = (f"Part of {head[0].lower()}{head[1:]} above." if head.startswith("Layers") else
                               f"See {head[0].lower()}{head[1:]} above.")          # (a line for this one layer)
                if more:
                    lv.sentence += f" {more}"
                return lv
    return lv


SPOT_COLUMNS = ["spot", "x_um", "y_um", "past_the_allowed_step_um", "slope_deg", "reaches_beyond_k-1_um", "edge_um",
                "area_um2", "note"]


def spot_headers(k: int) -> dict[str, str]:
    return {"spot": "spot", "x_um": "x (µm)", "y_um": "y (µm)", "past_the_allowed_step_um": "past limit (µm)",
            "slope_deg": "slope (°)", "reaches_beyond_k-1_um": f"beyond {k - 1} (µm)", "edge_um": "edge (µm)",
            "area_um2": "area (µm²)", "note": "note"}


def layer_view(plan, k: int, statuses: Sequence, exp: Optional[dict], *, has_mesh: bool) -> LayerView:
    """What the layer inspector shows for layer k (`exp` = H.explain_for(...) of an INFO / WARN / FAIL layer)."""
    from ..preview.explain_view import spot_rows
    n = int(plan.n_layers)
    prof = plan.profile
    z = (float(plan.layers[k].z_mm) * 1000.0) if 0 <= k < len(plan.layers) else k * prof.layer_height_um
    lv = LayerView(k=k, n=n, header=f"Layer {k:,} of {max(n - 1, 0):,} · z = {z:,.1f} µm"
                   + (" (slice plane)" if has_mesh else ""), z_text=f"z = {z:,.1f} µm")
    here = None
    if statuses:
        here = statuses[k] if k < len(statuses) and getattr(statuses[k], "k", None) == k else \
            next((s for s in statuses if s.k == k), None)
    if here is not None:
        sev = str(getattr(here.severity, "value", here.severity)).lower()
        lv.status = "ok" if sev == "info" else sev
        if sev in ("warn", "fail"):
            lv.codes_text = H.codes_plain(here.codes)
            if "OVERHANG" in here.codes:
                lv.overhang_note = ("OVERHANG here = STL faces below the critical angle in this layer's z range (red in "
                                    "the 3D model); the 2D view shows the deposits.")
    lay = plan.layers[k] if 0 <= k < len(plan.layers) else None
    if lay is not None and getattr(lay, "dropped_polygons", None) and not lay.polygons and \
            not any(p.k == k for p in plan.paths) and not any(c.center_at(k) is not None for c in plan.columns):
        lv.empty_note = (f"Layer {k:,} has no deposits: everything on it is narrower than the {prof.min_trace_um:g} µm "
                         "min trace (grey dashed in the 2D view).")
    from ..services import plain as P
    if lv.empty_note:
        lv.sentence = P.empty_layer_sentence()
    elif here is not None and lv.status in ("warn", "fail"):
        code = P.primary_code(here.codes)
        lv.sentence = P.capital(P.code_sentence(code or "", lv.status)) + "."
        sd = P.strut_drop_layer_sentence(plan.flags, k)     # v1.1 (S2): slow down here, with this layer's number
        if sd:
            lv.sentence = sd if code == P.STRUT_DROP else f"{lv.sentence} {sd}"
        rn = P.run_layer_note(plan.flags, k)                # 1.9: a warning that stands for a run of layers
        if rn:
            lv.sentence = f"{lv.sentence} {rn}"
    elif here is not None:
        lv.sentence = P.ok_layer_sentence()
        rn = P.run_layer_note(plan.flags, k)                # 1.9: a layer inside a run warned on its first layer
        if rn:
            lv.sentence = f"{lv.sentence} {rn}"
    if exp is None:
        lv.ok_title = f"Layer {k:,} is OK"
        lv.ok_text = (f"Layer {k:,} has no WARN / FAIL flag, so there is nothing to explain. Next failure moves to a "
                      "flagged layer.")
        return lv
    ex = exp["ex"]
    sev = str(getattr(ex, "severity", "") or "ok").lower()
    lv.q_sev = sev
    lv.q_codes = ", ".join(getattr(ex, "codes", ()) or ())
    lv.question = f"Why does layer {k:,} fail?" if sev == "fail" else f"Why is layer {k:,} flagged?"
    if exp.get("agrees") is False:
        lv.disagree = (f"The explanation says {sev.upper()} but the layer status says "
                       f"{str(getattr(here, 'severity', '?')).upper()} — they must agree; please report it.")
    text = str(getattr(ex, "text", "") or "")
    if text:
        lv.text = H.no_fail_start(text)
    lv.other = [_run_line(plan.flags, k, H.no_fail_start(o)) for o in (getattr(ex, "other", None) or [])
                if str(o).split(": ", 1)[-1].strip() not in text]
    lv.spots = spot_rows(ex)
    frac = float(getattr(ex, "overhang_edge_fraction", 0.0) or 0.0)
    allowed = float(getattr(ex, "allowed_step_um", 0.0) or 0.0)
    dz = float(getattr(ex, "layer_height_um", 0.0) or prof.layer_height_um)
    bits = []
    if lv.spots:
        bits.append(f"{len(lv.spots)} flagged overhang spot(s) along {frac:.1%} of the layer's outline (facet-sized "
                    "slivers are not flagged)")
    if allowed and (lv.spots or "SUPPORT" in (getattr(ex, "codes", ()) or ())):
        bits.append(f"allowed step {allowed:.2f} µm per {dz:g} µm layer [ASSUMED layer height]")
    bits.append(f"source: {exp['source']}")
    lv.caption = " · ".join(bits) + " (est.)."
    lv.note = exp.get("note")
    lv.rationale = P.layer_rationale(k, severity=sev, codes=list(getattr(ex, "codes", ()) or ()), z_um=z,
                                     allowed_um=allowed or None, dz_um=dz, n_spots=len(lv.spots), edge_fraction=frac,
                                     source=str(exp.get("source") or ""), code_meaning={c: v[1] for c, v in
                                                                                        H.CODE_INFO.items()},
                                     include_source=False)          # the caption (Basis) names the source
    lv.rationale.heading = ""                 # the dropdown's header already asks the question
    return lv


def _run_line(flags: Sequence, k: int, line: str) -> str:
    """1.9: a line of the layer's warning list from a SHORT warning or a folded GAP run ("SHORT (WARN): …") starts
    with the plain sentence that names the run's layers ("SHORT (WARN): Layers 8–149: a short line printed on many
    layers builds up as a cone, not a wall — …"); every other line as it is."""
    from ..services import plain as P
    m = re.match(r"(SHORT|GAP) \((WARN|INFO)\): (.*)$", str(line), re.S)
    if m is None:
        return line
    run = P.message_run(m.group(1), m.group(2).lower(), m.group(3))
    if run is None or run[1] == run[0]:
        return line
    if m.group(2) == "WARN":
        said = P.range_sentence([m.group(1)], [run], "warn").rstrip(".")
    else:
        said = f"part of the warning on layer {run[0]:,} (layers {run[0]:,}–{run[1]:,})"
    return f"{m.group(1)} ({m.group(2)}): {said[:1].upper() + said[1:]} — {m.group(3)}"


def needs_explain(statuses: Sequence, k: int) -> bool:
    """The Streamlit app explains INFO, WARN and FAIL layers (v0.4.1), not OK ones."""
    if not statuses:
        return False
    here = statuses[k] if k < len(statuses) and getattr(statuses[k], "k", None) == k else \
        next((s for s in statuses if s.k == k), None)
    return here is not None and str(getattr(here.severity, "value", here.severity)).lower() in ("info", "warn", "fail")


def status_at(statuses: Sequence, k: int):
    if not statuses:
        return None
    if k < len(statuses) and getattr(statuses[k], "k", None) == k:
        return statuses[k]
    return next((s for s in statuses if s.k == k), None)


def first_layer_of(statuses: Sequence, sev: str) -> Optional[int]:
    """The first layer whose status is `sev` ('ok' includes 'info') — the status bar's count buttons."""
    for s in statuses or ():
        v = str(getattr(s.severity, "value", s.severity)).lower()
        if (v in ("ok", "info") and sev == "ok") or v == sev:
            return int(s.k)
    return None


def sev_of(v: Any) -> str:
    return str(getattr(v, "value", v)).lower()


# --------------------------------------------------------------------------- #
# notes (the Streamlit notes_panel)
# --------------------------------------------------------------------------- #
def notes_lines(summary: dict, notes: Sequence, compact_note: Optional[str]) -> list[str]:
    """Slicer notes, each once (SliceResult.notes and summary()["notes"] carry the same lines), minus what the
    compact note already quotes."""
    return [ln for ln in H.dedupe_lines([summary.get("scale_note"), *(summary.get("repairs") or []), *(notes or []),
                                         *(summary.get("notes") or [])])
            if not (compact_note and ln in compact_note)]


def fmt_num(v: Any, nd: int = 1) -> str:
    """Display a table number: ints with thousands separators, floats to `nd` decimals; None → ''."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{v:,.{nd}f}"
    return str(v)


# --------------------------------------------------------------------------- #
# v1.4 (R06, R13): the three values in one line; the Notes tab's Setting / Value / Source table
# --------------------------------------------------------------------------- #
#: v1.4 (R06): the three values' short names, for the check box beside Slice (one line in a narrow panel)
SHORT_NAMES = {"arc_diameter_um": "arc Ø", "layer_height_um": "layer", "critical_angle_deg": "angle"}


def confirm_values_line(profile, short: bool = False) -> str:
    """"Arc diameter 30 µm · layer height 2 µm · critical angle 40°" — what *These are my values* records (R06);
    `short`: "Arc Ø 30 µm · layer 2 µm · angle 40°" (the check box beside Slice: at most six words)."""
    if profile is None:
        return ""
    bits = []
    for f in H.CRITICAL_USER_FIELDS:
        v = getattr(profile, f, None)
        if v is None:
            continue
        unit = "°" if f.endswith("_deg") else " µm"
        name = SHORT_NAMES.get(f) if short else None
        bits.append(f"{name or H.FIELD_LABELS.get(f, f.replace('_', ' '))} {float(v):g}{unit}")
    line = " · ".join(bits)
    return line[:1].upper() + line[1:]


#: the Notes tab's settings, in the settings column's names and units: field → (label, unit, decimals)
PROVENANCE_FIELDS: dict[str, tuple[str, str, int]] = {
    "arc_diameter_um": ("Arc diameter", "µm", 1), "layer_height_um": ("Layer height (est.)", "µm", 2),
    "critical_angle_deg": ("Critical angle", "°", 1), "min_trace_um": ("Min trace", "µm", 1),
    "clearance_um": ("Clearance", "µm", 1), "leaning_clearance_um": ("Leaning clearance", "µm", 1),
    "line_width_um": ("Bead width", "µm", 1), "pillar_max_diam_um": ("Pillar max Ø", "µm", 1),
    "scan_speed_mm_s": ("Scan speed", "mm/s", 3), "rapid_speed_mm_s": ("Rapid speed", "mm/s", 1),
    "focus_ratio": ("Focus ratio", "", 2), "shutter_cycle_s": ("Time per feature", "s", 2),
}
#: one plain sentence per source (the badge's tooltip) — the saved summary keeps each value's full source
SOURCE_TIPS = {
    "preset": "From the preset table.",
    "yours": "You typed or confirmed this value.",
    "ASSUMED": "An estimate, not measured — check it against your prints.",
    "VERIFY": "Taken from the group's files, not from a print record — check it.",
    "measured": "Measured on a calibration coupon.",
    "est.": "The app's own estimate.",
    "default": "The app's default.",
    "MISSING": "No value — the preset does not give one.",
}


def provenance_rows(profile) -> list[dict]:
    """[{"label", "value", "tag", "style", "tip"}] — the profile's settings as the Notes tab shows them (R13): plain
    names, µm, one source badge each (`field_tags`), a one-sentence tooltip.  No names, dates, file paths or field
    identifiers: those stay in the saved summary's provenance lines."""
    if profile is None:
        return []
    out = []
    for f, (lbl, unit, nd) in PROVENANCE_FIELDS.items():
        v = getattr(profile, f, None)
        if f == "pillar_max_diam_um" and not v:
            v = getattr(profile, "pillar_max_diam_mm", None)
            v = float(v) * 1000.0 if v else None
            tags = [("default", "default")]
        else:
            try:
                tags = field_tags(profile, f)
            except Exception:
                tags = []
        if v is None:
            continue
        if f == "layer_height_um" and not any(t[0] in ("measured", "ASSUMED") for t in tags):
            tags = [("ASSUMED", "assumed")] + list(tags)    # always an estimate in the outputs
        tag, style = (tags[0] if tags else ("preset", "preset"))
        num = f"{float(v):,.{nd}f}".rstrip("0").rstrip(".") if isinstance(v, (int, float)) else str(v)
        val = f"{num}{unit}" if unit == "°" else f"{num} {unit}".strip()
        # v1.6: an ASSUMED / VERIFY badge's tooltip is built by the badge itself around what it is about
        out.append({"label": lbl, "value": val, "tag": tag, "style": style,
                    "tip": f"{lbl} {val}" if tag in ("ASSUMED", "VERIFY", "MISSING") else SOURCE_TIPS.get(tag, "")})
    return out


def status_source_text(source: str) -> str:
    """The Notes tab's "where the layer status comes from", in words (R13: no code identifiers in app text)."""
    s = str(source or "").strip()
    if not s or s == "none":
        return "No layer status for this plan."
    if "layer_status" in s:
        return "Layer status: the slicer's own check of every layer."
    if s.startswith("a generated structure"):
        return "Layer status: from the checks of the generated structure."
    if "plan.flags" in s or "flags' own" in s:
        return "Layer status: from the plan's flags (no per-layer check in this build)."
    return "Layer status: " + um_text(ui_marks(s.split(" (", 1)[0]))


# --------------------------------------------------------------------------- #
# v1.4 (R14): the Flags tab — one row per run of layers, plain columns; the Lean tab's plain columns
# --------------------------------------------------------------------------- #
_K_AT = re.compile(r"\s*\b(?:at\s+)?k\s*=\s*\d+\b:?")
_MARK = re.compile(r"\s*\[(ASSUMED|VERIFY|MISSING)[^\]]*\]")


def plain_marks(text: Any) -> str:
    """A core sentence as the app shows it: "(est.)", µm, and no bracketed marker ("[ASSUMED]" → "(assumed)")."""
    t = ui_marks(str(text or ""))
    return _MARK.sub(lambda m: f" ({m.group(1).lower()})", t)


def _layers_text(k0: Any, k1: Any) -> str:
    if k0 is None:
        return "all"
    return f"{int(k0):,}" if k1 is None or int(k1) == int(k0) else f"{int(k0):,}–{int(k1):,}"


def group_flag_rows(rows: Sequence[dict]) -> list[dict]:
    """`H.flags_table` rows (sorted severity → code → k) → one row per run of consecutive layers with the same
    severity, code and part: {"severity", "code", "what" (the code in words), "layers" ("1–199"), "n" (flags in the
    run), "k" (its first layer — a click goes there), "k0", "k1", "message" (the first flag's sentence, without its
    "k=…"), "x_um", "y_um", "features", "tip"}.  200 identical lines become "Layers 1–199 · 199 flags"."""
    out: list[dict] = []
    for r in rows or ():
        k = r.get("k")
        key = (str(r.get("severity")), str(r.get("code")), str(r.get("features") or ""))
        last = out[-1] if out else None
        if (last is not None and last["_key"] == key and k is not None and last["k1"] is not None
                and int(k) == int(last["k1"]) + 1):
            last["k1"] = int(k)
            last["n"] += 1
            continue
        msg = _K_AT.sub("", str(r.get("message") or "")).strip()
        out.append({"_key": key, "severity": r.get("severity"), "code": r.get("code"),
                    "what": H.code_short(str(r.get("code") or "")).capitalize(), "k": k, "k0": k,
                    "k1": None if k is None else int(k), "n": 1, "message": plain_marks(msg),
                    "x_um": r.get("x_um"), "y_um": r.get("y_um"), "features": r.get("features") or ""})
    from ..services import plain as P
    for g in out:
        g.pop("_key", None)
        run = P.message_run(str(g["code"] or ""), str(g["severity"] or ""), g["message"]) if g["n"] == 1 else None
        if run is not None and g["k0"] is not None and run[0] == int(g["k0"]) and run[1] > run[0]:
            g["k1"] = run[1]                             # 1.9: one warning that stands for a run names its layers
        g["layers"] = _layers_text(g["k0"], g["k1"])
        # v1.6: the row reads as the Inspect tab's plain sentence; the rule's own string is the
        # Details (its column when the inspector is wide, the tooltip always)
        g["sentence"] = flag_sentence(str(g["code"] or ""), str(g["severity"] or ""), g["message"])
        many = g["k1"] is not None and g["k1"] != g["k0"]
        g["lead"] = (f"Layer{'s' if many else ''} {g['layers']} · {g['sentence']}" if g["k0"] is not None
                     else f"All layers · {g['sentence']}")
        meaning = H.CODE_INFO.get(str(g["code"]), ("", ""))[1]
        g["tip"] = (f"{g['what']} on layer{'s' if many else ''} {g['layers']}"
                    + (" — one warning for the run" if run is not None and many and g["n"] == 1 else "") + ". "
                    + (plain_marks(meaning)[:1].upper() + plain_marks(meaning)[1:] + ". " if meaning else "")
                    + "Click to go to the first layer.")
        details = f"Details: {g['message']}" if g["message"] else ""
        g["_tip_sentence"] = "\n\n".join(x for x in (g["lead"], details, g["tip"]) if x)
        g["_tip_message"] = g["_tip_sentence"]
    return out


def code_legend_words(codes: Sequence[str]) -> list[str]:
    """v1.6: `H.code_legend` in words — "Column lean — a pillar column leans below the critical angle", never the
    code's name ("ANGLE — …")."""
    out = []
    for c in dict.fromkeys(str(c) for c in codes if c):
        short, meaning = H.CODE_INFO.get(c, ("", ""))
        word = (short or c.replace("_", " ").lower())
        out.append(ui_marks(f"{word[:1].upper() + word[1:]} — {meaning}" if meaning else word[:1].upper() + word[1:]))
    return out


def flag_sentence(code: str, severity: str, message: str = "") -> str:
    """v1.6 (G3): a flag code as the Inspect tab says it — `ui.plain.CODE_PLAIN` (the FAIL or the WARN wording),
    "A column leans further than the ink can stack."; a code the table does not know: its meaning in words, else the
    flag's own message."""
    from ..services import plain as P
    pair = P.CODE_PLAIN.get(str(code))
    if pair:
        t = pair[0] if str(severity).lower() == "fail" else pair[1]
    else:
        t = H.CODE_INFO.get(str(code), ("", ""))[1] or str(message or code)
    t = plain_marks(t).strip()
    grown = P.growth_phrase(message)                   # a lean judged at a fitted preset's low end: say which growth
    if t and grown:
        t = f"{t.rstrip('.')} — {plain_marks(grown)}"
    return (t[:1].upper() + t[1:] + ("" if t[-1:] in ".?!" else ".")) if t else ""


#: the Lean tab's columns, in words (R14) — any other key keeps its own name, made readable
LEAN_NAMES = {"id": "Part", "layer_name": "AutoCAD layer", "k_start": "From layer", "k_end": "To layer",
              "min_lean_deg": "Least lean (°)", "max_lean_deg": "Most lean (°)", "mean_lean_deg": "Mean lean (°)",
              "below_critical": "Below the angle", "n_layers": "Layers", "length_um": "Length (µm)",
              "start_x_um": "Start x (µm)", "start_y_um": "Start y (µm)", "end_x_um": "End x (µm)",
              "end_y_um": "End y (µm)", "drift_um": "Drift (µm)", "diam_um": "Diameter (µm)"}


def lean_column_name(key: str) -> str:
    """A Lean-table key as a column title: `LEAN_NAMES`, else the words of the key ("tip_drift_um" → "Tip drift
    (µm)", "_deg" → "(°)")."""
    if key in LEAN_NAMES:
        return LEAN_NAMES[key]
    k = str(key)
    unit = ""
    for suf, u in (("_um", " (µm)"), ("_deg", " (°)"), ("_mm", " (mm)")):
        if k.endswith(suf):
            k, unit = k[: -len(suf)], u
            break
    words = k.replace("_", " ").strip()
    return (words[:1].upper() + words[1:] + unit) if words else str(key)
