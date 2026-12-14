"""
ajslice.services.plain — the plain-language table (docs/PLAN_v1.0.md §3 A).

The critical words are the fail or warning layers, with a brief non-technical explanation of why, and the full
rationale in a dropdown — formatted for reading, not a wall of text.

One table so the wording stays consistent everywhere (the desktop inspector, the optimizer prompt, the playback chip):

* ``CODE_PLAIN`` — a flag code → ONE short, non-technical sentence (no code names, no numbers);
* ``range_sentence`` — "Layers 9–60: part of the shape sticks out with nothing under it.";
* ``verdict_plain`` / ``zero_height_sentence`` / ``nothing_sentence`` / ``pattern_sentence`` — verdict situations;
* ``optimize_reason`` — the one sentence of the "Slice as is / Optimize for AJ…" prompt;
* ``Rationale`` + ``range_rationale`` / ``layer_rationale`` — the content of a "Why ▾" dropdown, laid out for reading:
  a heading, key–value rows (where, how far, the limit, which layers), short bullets, and a muted "Basis" block last
  (formulas, ``[ASSUMED]`` / ``[VERIFY]``, sources).  Numbers come from the flags / explanations / the profile, never
  invented here; every paragraph is split to at most ``MAX_PARA_WORDS`` words.

Framework-free (no Qt, no Streamlit): unit-tested on its own.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

#: no paragraph of a dropdown is longer than this (words; the brief: "no paragraph over ~40 words")
MAX_PARA_WORDS = 40

# --------------------------------------------------------------------------- #
# code → one plain sentence (fail wording, warn wording)
# --------------------------------------------------------------------------- #
CODE_PLAIN: dict[str, tuple[str, str]] = {
    "SUPPORT": ("part of the shape sticks out with nothing under it",
                "part of the shape sticks out with little under it"),
    "OVERHANG": ("part of the shape sticks out with nothing under it",
                 "the surface faces down too steeply here"),
    "ANGLE": ("a column leans further than the ink can stack",
              "a column leans further than the ink can stack"),
    "STEP": ("a column moves sideways too far per drop and would split",
             "a column moves sideways a lot per drop"),
    "GAP": ("the pattern is finer than one printed line at this size",
            "the pattern is finer than one printed line at this size"),
    "DROPPED": ("everything here is finer than one printed line at this size, so nothing prints",
                "the pattern is finer than one printed line at this size"),
    "SUBTRACE": ("some parts are finer than one printed line and are left out",
                 "some parts are finer than one printed line and are left out"),
    "CLEARANCE": ("two features sit so close that the spray may join them",
                  "two features sit so close that the spray may join them"),
    "CONVERGE": ("two leaning columns run into each other",
                 "two leaning columns head towards each other"),
    "OVERLAP": ("a column shifts so far that its drops barely overlap",
                "a column shifts so far that its drops barely overlap"),
    "FILL_GAP": ("the filled area keeps small holes between the printed lines",
                 "the filled area keeps small holes between the printed lines"),
    "OPEN_MESH": ("the model's surface has holes, so parts may be missing",
                  "the model's surface has holes; the slicer repaired what it could"),
    "SKELETON": ("a wall prints as its outline only", "a wall prints as its outline only"),
    "SHUTTER": ("the arc settings differ from the group standard", "the arc settings differ from the group standard"),
    "FILLET": ("a rounded edge prints as a sharp edge", "a rounded edge prints as a sharp edge"),
    # v1.1 (PLAN_v1.1 §4): a WARN only — never a FAIL
    "STRUT_DROP": ("a strut printed as one drop covers only part of its section — slow the print speed well down here",
                   "a strut printed as one drop covers only part of its section — slow the print speed well down here"),
    "REFSET": ("the reference pillar and wall sit too close to the part, so the spray may join them",
               "the reference pillar and wall sit close to the part"),
    # 1.9: a WARN only — never a FAIL
    "SHORT": ("a short line printed on many layers builds up as a cone, not a wall",
              "a short line printed on many layers builds up as a cone, not a wall"),
}
#: v1.1 (S2): the strut-drop WARN (`slicer.classify.STRUT_DROP_CODE`) is told on its own, one sentence per run of layers
#: with its numbers (`strut_drop_runs`), never as another range's reason nor hidden behind one
STRUT_DROP = "STRUT_DROP"
#: the order in which a range's codes are told (the first one present is "the" reason of the range); STRUT_DROP last:
#: a layer's reason only when it is the layer's only one (its own sentence says it either way)
CODE_PRIORITY = ("SUPPORT", "ANGLE", "STEP", "DROPPED", "GAP", "OPEN_MESH", "OVERHANG", "CONVERGE", "CLEARANCE",
                 "SHORT", "OVERLAP", "FILL_GAP", "SUBTRACE", "SKELETON", "FILLET", "SHUTTER", "STRUT_DROP")
#: information-only codes: never a reason
INFO_CODES = ("LAYER", "CLASSIFY", "DRIFT", "STRUT_WIDTH", "GROWTH")
#: "what helps" — one plain line per code family, the dropdown's last bullet
CODE_HELP: dict[str, str] = {
    "SUPPORT": "Widen it below so each layer rests on the one under it — Optimize for AJ… does this.",
    "OVERHANG": "Widen it below so each layer rests on the one under it — Optimize for AJ… does this.",
    "ANGLE": "Re-angle the column above the critical angle, or merge it into a solid — Optimize for AJ… does this.",
    "STEP": "Spread the lean over more drops, or re-angle the column — Optimize for AJ… does this.",
    "GAP": "Print it larger, or redraw it with fewer, larger repeats — Optimize for AJ… does this.",
    "DROPPED": "Print it larger, or redraw it with fewer, larger repeats — Optimize for AJ… does this.",
    "SUBTRACE": "Print it larger, or thicken the thin parts — Optimize for AJ… does this.",
    "CLEARANCE": "Move the features apart, or accept that they may fuse.",
    "CONVERGE": "Lean the columns apart, or accept that they may touch.",
    "OVERLAP": "Lean the column less per layer.",
    "FILL_GAP": "Use a denser fill (a smaller pitch).",
    "OPEN_MESH": "Repair the mesh in CAD and export it again.",
    "REFSET": "Turn the reference pillar and wall off in Settings, or measure the print without them.",
    "STRUT_DROP": "Slow the print speed well down at these layers. The print-time estimate does not include this "
                  "slowdown — its factor is not known yet.",
    "SHORT": "Make the line longer — a few bead widths at least — or expect a cone there.",
}
#: the optimizer prompt — the reason in ONE short plain sentence (what a redesign does is the Optimize button's tooltip)
OPT_REASON: dict[str, str] = {
    "SUPPORT": "Overhangs with nothing below — redesign it?",
    "OVERHANG": "Overhangs with nothing below — redesign it?",
    "ANGLE": "Too steep to stack — redesign it?",
    "STEP": "Too steep to stack — redesign it?",
    "GAP": "Too fine to print — redesign it?",
    "DROPPED": "Too fine to print — redesign it?",
    "SUBTRACE": "Too fine to print — redesign it?",
    "PATTERN": "Too fine to print — redesign it?",
    "DETAIL": "Keep its detail — redesign it?",
}
OPT_REASON_DEFAULT = "Does not print as is — redesign it?"
#: what the optimizer does about each reason (the Optimize button's tooltip / the sheet's subtitle)
OPT_ACTION: dict[str, str] = {
    "SUPPORT": "The optimizer widens the overhangs below, so every layer rests on the one under it.",
    "OVERHANG": "The optimizer widens the overhangs below, so every layer rests on the one under it.",
    "ANGLE": "The optimizer re-angles the columns, or merges them into a solid that keeps the outline.",
    "STEP": "The optimizer re-angles the columns, or merges them into a solid that keeps the outline.",
    "GAP": "The optimizer redraws the pattern with fewer, larger repeats, or thickens its lines.",
    "DROPPED": "The optimizer redraws the pattern with fewer, larger repeats, or thickens its lines.",
    "SUBTRACE": "The optimizer thickens the thin parts instead of leaving them out.",
    "PATTERN": "The optimizer redraws the pattern with fewer, larger repeats, or thickens its lines.",
    "DETAIL": "The optimizer redraws the edge with fewer, larger scallops that print — never smoothed away.",
}
OPT_ACTION_DEFAULT = "The optimizer redesigns the shape so it prints — thicker, re-angled or coarser."


#: v1.1 fix round (F2): CLI flags → the app's own control, for optimizer text shown in the app ("allowing removal
#: of material (--allow-removal)" was on the sheet; the sentence itself is, `candidates.no_candidate_reason`)
APP_CONTROL_FOR_FLAG = {"--allow-removal": "the “Also offer a trimmed design” box", "--height": "the envelope's Height",
                        "--max-width": "the envelope's Max width", "--intent": "the Intent", "--preset": "the preset",
                        "--crit": "the critical angle", "--layer": "the layer height", "--droplet": "the droplet",
                        "--no-time-limit": "the “Run it without the time limit” button"}


def app_text(text: str) -> str:
    """Optimizer / core text as the app shows it: a CLI flag in parentheses becomes the control's name ("allowing
    removal of material (the “Also offer a trimmed design” box)"); any other "--flag" is dropped with its parentheses."""
    s = str(text or "")
    if "--" not in s:
        return s

    def paren(m):
        name = APP_CONTROL_FOR_FLAG.get(m.group(1))
        return f" ({name})" if name else ""
    s = re.sub(r"\s*\((--[a-z][a-z0-9-]*)[^)]*\)", paren, s)
    s = re.sub(r"(--[a-z][a-z0-9-]*)", lambda m: APP_CONTROL_FOR_FLAG.get(m.group(1), "").strip() or "", s)
    return re.sub(r"\s{2,}", " ", s).strip()


#: v1.1 fix round 2 (F4): a "—" standing in for a missing VALUE ("struts — → ≥ — µm", "of — µm"), not
#: the dash between two clauses ("stopped — over its budget")
_PLACEHOLDER_RE = re.compile(r"(?:^|(?<=[\s(]))—(?=\s*(?:→|µm|mm|%|°|\)|,|;|\.|$))|(?:→|≥)\s*—")
_UNIT = r"(?:\s?(?:µm²|µm|mm³|mm²|mm|%|°))?"
_ARROW_RE = re.compile(r"(?P<a>-?\d[\d,]*(?:\.\d+)?)(?P<ua>" + _UNIT + r")\s*→\s*(?:≥\s*)?"
                       r"(?P<b>-?\d[\d,]*(?:\.\d+)?)(?P<ub>" + _UNIT + r")(?![\d.])")


#: a negative zero in a coordinate or a number ("(-58, -0)", "−0 µm"), never "-0.5"
_NEG_ZERO_RE = re.compile(r"(?<![\w.])[-−]0(?![\d.,]\d|\d)")
#: "volume kept 95%" / "volume kept 95 %" (an IoU) — not the share of the volume kept
_VOLUME_KEPT_RE = re.compile(r"\bvolume kept (\d+(?:\.\d+)?) ?%")


def _num_eq(a: str, b: str) -> bool:
    try:
        return float(a.replace(",", "")) == float(b.replace(",", ""))
    except ValueError:
        return a == b


def honest_text(text: str) -> str:
    """A line of optimizer text as the app shows it (v1.1 fix round 2, F4 — Benchy's "What changed"
    read "struts — → ≥ — µm (measured min — µm); holes — → — µm", "a solid border of — µm", "cell um 52.5 → 52.5"):
    every clause ("; ") that holds a "—" placeholder is left out; an unchanged "a → a" is said once ("8 openings,
    unchanged"), and a clause that is nothing but a label and an unchanged "a → a" ("symmetry order 1 → 1") is left
    out.  "" when nothing real is left — the caller then leaves the line out."""
    s = re.sub(r"\bLayers (\d[\d,]*)–\1\b", r"Layer \1", str(text or ""))       # "Layers 233–233" → "Layer 233"
    s = _NEG_ZERO_RE.sub("0", s)                       # v1.1 F9 (10): "(-58, -0)" → "(-58, 0)"
    # v1.1 F9 (10): the low-poly body's "volume kept 95 %" is the volume match (IoU) — beside "Material ×1.05 ·
    # nothing removed" it read as a 5 % loss; said as what it measures
    s = _VOLUME_KEPT_RE.sub(lambda m: f"volume match {m.group(1)} % (IoU: shared ÷ combined volume)", s)
    if "—" not in s and "→" not in s:
        return s
    out = []
    for clause in re.split(r";\s+", s):
        if _PLACEHOLDER_RE.search(clause):
            continue
        same = [m for m in _ARROW_RE.finditer(clause) if _num_eq(m.group("a"), m.group("b"))
                and (m.group("ua") or "").strip() in ("", (m.group("ub") or "").strip())]
        if same and len(_ARROW_RE.findall(clause)) == len(same):
            rest = _ARROW_RE.sub("", clause)
            if not re.search(r"\d", rest) and len(re.findall(r"[A-Za-z]+", rest)) <= 3:
                continue                                    # "symmetry order 1 → 1": nothing changed, nothing said
        for m in reversed(same):
            unit = (m.group("ub") or m.group("ua") or "")
            tail = clause[m.end():]
            noun = re.match(r"\s([a-z][a-z ]*?)(?=\)|,|$)", tail)
            if noun:                                        # "(8 → 8 openings)" → "(8 openings, unchanged)"
                rep = f"{m.group('a')}{unit} {noun.group(1)}, unchanged"
                clause = clause[:m.start()] + rep + tail[noun.end():]
            else:                                           # "cell 52 → 52 µm" → "cell 52 µm (unchanged)"
                clause = clause[:m.start()] + f"{m.group('a')}{unit} (unchanged)" + tail
        out.append(clause)
    return "; ".join(c for c in out if c.strip()).strip()


def code_sentence(code: str, severity: str = "fail") -> str:
    """ONE plain sentence fragment for a flag code (no code name, no number); unknown codes get a neutral line."""
    pair = CODE_PLAIN.get(str(code))
    if pair is None:
        return "a check flags this part" if str(severity).lower() == "fail" else "a check asks you to look at this part"
    return pair[0] if str(severity).lower() == "fail" else pair[1]


def primary_code(codes: Iterable[str]) -> Optional[str]:
    """The code a range is told by: the first of CODE_PRIORITY present (info codes ignored), else the first given."""
    cs = [str(c) for c in codes if c and str(c) not in INFO_CODES]
    for c in CODE_PRIORITY:
        if c in cs:
            return c
    return cs[0] if cs else None


def capital(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


# --------------------------------------------------------------------------- #
# layers
# --------------------------------------------------------------------------- #
def runs_label(runs: Sequence[tuple[int, int]], show: int = 2) -> str:
    """'Layer 9' · 'Layers 9–60' · 'Layers 9–60 and 72–76' · 'Layers 9–60, 72–76 and 3 more ranges'."""
    runs = [(int(a), int(b)) for a, b in runs]
    if not runs:
        return "No layers"
    parts = [f"{a:,}" if a == b else f"{a:,}–{b:,}" for a, b in runs[:show]]
    more = len(runs) - show
    single = len(runs) == 1 and runs[0][0] == runs[0][1]
    head = "Layer " if single else "Layers "
    if more > 0:
        return head + ", ".join(parts) + f" and {more:,} more range{'s' if more != 1 else ''}"
    if len(parts) == 2:
        return head + f"{parts[0]} and {parts[1]}"
    return head + parts[0]


def range_sentence(codes: Iterable[str], runs: Sequence[tuple[int, int]], severity: str = "fail") -> str:
    """'Layers 9–60: part of the shape sticks out with nothing under it.' — ONE plain sentence for a range (or a group
    of ranges told by the same reason)."""
    code = primary_code(codes)
    return f"{runs_label(runs)}: {code_sentence(code or '', severity)}."


# --------------------------------------------------------------------------- #
# 1.9: a warning that stands for a run of layers — a short line (SHORT, one warning per run) and a run of the same gaps
# (GAP: one warning on the run's first layer, the other layers INFO) — is told with the run's layers
# --------------------------------------------------------------------------- #
#: the codes whose warning can stand for a run of layers
RUN_CODES = ("SHORT", "GAP")
_RUN_RE = re.compile(r"\bon layers (\d[\d,]*)–(\d[\d,]*)\b")
_RUN_INFO_RE = re.compile(r"\(layers (\d[\d,]*)–(\d[\d,]*): one warning, on layer \d[\d,]*\)")


def message_run(code: str, severity: Any, message: str) -> Optional[tuple[int, int]]:
    """(k0, k1) of the run a SHORT warning, a folded GAP run's warning or one of its INFO lines names in its own words,
    else None."""
    code, msg = str(code), str(message or "")
    if code not in RUN_CODES:
        return None
    m = _RUN_RE.search(msg) if (code == "SHORT" or _sev(severity) == "warn") else _RUN_INFO_RE.search(msg)
    if m is None:
        return None
    return int(m.group(1).replace(",", "")), int(m.group(2).replace(",", ""))


def flag_run(f: Any) -> Optional[tuple[int, int]]:
    """(k0, k1) of the run a flag stands for or belongs to: the facts it carries (``ajslice_short_run``,
    ``ajslice_gap_run``), else its own words (`message_run`); None for any other flag."""
    if str(getattr(f, "code", "")) not in RUN_CODES:
        return None
    for attr in ("ajslice_short_run", "ajslice_gap_run"):
        r = getattr(f, attr, None)
        if r is not None:
            return int(r[0]), int(r[1])
    return message_run(getattr(f, "code", ""), getattr(f, "severity", ""), getattr(f, "message", ""))


def said_runs(code: str, severity: str, runs: Sequence[tuple[int, int]], flags: Sequence = ()) -> list:
    """`runs` (a group's layers) as a sentence names them: a layer whose `code` warning stands for a run of layers
    reaches to the run's last layer ('Layer 8' → 'Layers 8–149'); overlapping runs merge."""
    ends: dict[int, int] = {}
    for f in flags or ():
        if str(getattr(f, "code", "")) != code or _sev(getattr(f, "severity", "")) != severity:
            continue
        r = flag_run(f)
        if r is not None and getattr(f, "k", None) is not None and int(f.k) == r[0]:
            ends[r[0]] = max(ends.get(r[0], r[0]), r[1])
    runs = [(int(a), int(b)) for a, b in runs]
    if not any(a <= k <= b and e > b for a, b in runs for k, e in ends.items()):
        return runs                                        # no run reaches past its layers: as they are
    out: list = []
    for a, b in sorted(runs):
        b = max([b] + [e for k, e in ends.items() if a <= k <= b])
        if out and a <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def run_layer_note(flags: Sequence, k: int) -> Optional[str]:
    """The layer panel's words on a run of layers that layer k is part of: on the run's first layer 'One warning for
    layers 8–149.'; on its other layers 'Part of the warning on layer 8 (layers 8–149): a short line printed on many
    layers builds up as a cone, not a wall.'  None when no such run reaches layer k."""
    k = int(k)
    best = None
    for f in flags or ():
        if str(getattr(f, "code", "")) not in RUN_CODES:
            continue
        r = flag_run(f)
        if r is None or not r[0] <= k <= r[1] or r[1] == r[0]:
            continue
        if _sev(getattr(f, "severity", "")) != "warn" or getattr(f, "k", None) is None or int(f.k) != r[0]:
            continue
        key = (RUN_CODES.index(str(f.code)), r)
        if best is None or key < best[0]:
            best = (key, str(f.code), r)
    if best is None:
        return None
    _, code, (k0, k1) = best
    if k == k0:
        return f"One warning for layers {k0:,}–{k1:,}."
    return f"Part of the warning on layer {k0:,} (layers {k0:,}–{k1:,}): {code_sentence(code, 'warn')}."


# --------------------------------------------------------------------------- #
# v1.1 (S2, PLAN_v1.1 §4): a strut printed as one drop that covers only part of its section
# --------------------------------------------------------------------------- #
#: the numbers of a STRUT_DROP flag's message (`slicer.classify._strut_drop_flags`)
_STRUT_COVER_RE = re.compile(r"covers only (\d+(?:\.\d+)?) % of its")
_STRUT_LIMIT_RE = re.compile(r"under (\d+(?:\.\d+)?) % \[ASSUMED\]")
_STRUT_DROP_RE = re.compile(r"\(ArcR (\d+(?:\.\d+)?) µm, a (\d+(?:\.\d+)?) µm disc\)")


@dataclass
class StrutDropRun:
    """A run of consecutive layers with a STRUT_DROP WARN: the least and most of a section its drop covers (%, as the
    flags say it), and whether some layer has two or more such struts."""
    k0: int
    k1: int
    lo: Optional[float] = None
    hi: Optional[float] = None
    plural: bool = False
    flags: list = field(default_factory=list)

    @property
    def runs(self) -> list:
        return [(self.k0, self.k1)]


def _cover_pct(f: Any) -> Optional[float]:
    m = _STRUT_COVER_RE.search(str(getattr(f, "message", "") or ""))
    return float(m.group(1)) if m else None


def strut_drop_runs(flags: Sequence = ()) -> list[StrutDropRun]:
    """The STRUT_DROP flags as runs of consecutive layers (one sentence each), in layer order."""
    by_k: dict[int, list] = {}
    for f in flags or ():
        if str(getattr(f, "code", "")) == STRUT_DROP and getattr(f, "k", None) is not None:
            by_k.setdefault(int(f.k), []).append(f)
    out: list[StrutDropRun] = []
    for k in sorted(by_k):
        if out and k == out[-1].k1 + 1:
            out[-1].k1 = k
        else:
            out.append(StrutDropRun(k, k))
        out[-1].flags += by_k[k]
        out[-1].plural = out[-1].plural or len(by_k[k]) > 1
    for r in out:
        p = [v for v in (_cover_pct(f) for f in r.flags) if v is not None]
        if p:
            r.lo, r.hi = min(p), max(p)
    return out


def _pct_text(lo: Optional[float], hi: Optional[float]) -> Optional[str]:
    if lo is None or hi is None:
        return None
    a, b = f"{lo:g}", f"{hi:g}"
    return f"{a} %" if a == b else f"{a}–{b} %"


def strut_drop_sentence(runs: Sequence[tuple[int, int]], lo: Optional[float] = None, hi: Optional[float] = None, *,
                        plural: bool = False) -> str:
    """'Layers 44–51: a strut printed as one drop covers only 49–50 % of its section — slow the print speed well down
    at these layers.'  ONE sentence for a run, with the covered share when the flags give it."""
    one = len(runs) == 1 and int(runs[0][0]) == int(runs[0][1])
    pct = _pct_text(lo, hi)
    share = f"only {pct} of" if pct else "only part of"
    what = (f"struts printed as one drop each cover {share} their sections" if plural else
            f"a strut printed as one drop covers {share} its section")
    return f"{runs_label(runs)}: {what} — slow the print speed well down at {'this layer' if one else 'these layers'}."


def strut_drop_lines(flags: Sequence = ()) -> list[str]:
    """Every STRUT_DROP run as its sentence (the CLI's lines)."""
    return [strut_drop_sentence(r.runs, r.lo, r.hi, plural=r.plural) for r in strut_drop_runs(flags)]


def strut_drop_layer_sentence(flags: Sequence, k: int) -> Optional[str]:
    """The layer panel's sentence for layer k when it has a STRUT_DROP WARN, else None."""
    fl = [f for f in flags or () if str(getattr(f, "code", "")) == STRUT_DROP and getattr(f, "k", None) is not None
          and int(f.k) == int(k)]
    if not fl:
        return None
    p = [v for v in (_cover_pct(f) for f in fl) if v is not None]
    s = strut_drop_sentence([(int(k), int(k))], min(p, default=None), max(p, default=None), plural=len(fl) > 1)
    return capital(s.split(": ", 1)[1])


def strut_drop_time_note(flags: Sequence = ()) -> Optional[str]:
    """Said once where the print-time estimate is shown, when the plan has STRUT_DROP layers (the slowdown's
    factor is not known yet, so the estimate leaves it out); None otherwise."""
    ks = {int(f.k) for f in flags or () if str(getattr(f, "code", "")) == STRUT_DROP and getattr(f, "k", None) is not None}
    if not ks:
        return None
    n = len(ks)
    return (f"The print time does not include slowing down at the {n:,} layer{'s' if n != 1 else ''} where a strut "
            "prints as one drop — the factor is not known yet.")


# --------------------------------------------------------------------------- #
# verdict situations
# --------------------------------------------------------------------------- #
VERDICT_CHIP = {"empty": "nothing to print", "fail": "does not print as is", "warn": "check", "ok": "prints"}


def verdict_plain(kind: str, title: str = "") -> str:
    """The verdict headline in plain words: the H.verdict_headline title (e.g. "199 of 200 layers fail"), or the
    situation's own line."""
    if title:
        return title.rstrip(".") + "."
    return {"empty": "Nothing to print at this size.", "fail": "Does not print as is.",
            "warn": "Prints — check the flagged layers.", "ok": "Prints as is."}.get(kind, "")


def zero_height_sentence() -> str:
    return "The model is flat — it has no height, so there are no layers to print."


def nothing_sentence(dropped_all: bool = True) -> str:
    return ("Nothing to print — every part is finer than one printed line at this size." if dropped_all else
            "Nothing to print — the plan has no lines or columns.")


def no_layers_sentence() -> str:
    return "Nothing to print — this size gives no layers."


#: v1.1 fix round (F2: optimized Benchy's inspector said "some parts … are left out" for 38 slivers, 9 µm²
#: in total): a contour the min-trace filter dropped is slicing noise, not a lost part, when its area is below this
#: share of one trace's area — a square one printed line on a side (3.0 µm² at 300, 3.2 µm² at 300-LFP) [ASSUMED]
SLIVER_TRACE_SHARE = 1e-3


def _um2(a: float) -> str:
    a = float(a)
    if a >= 10:
        return f"{a:,.0f}"
    if a >= 1:
        return f"{a:.1f}".rstrip("0").rstrip(".")
    return f"{a:.2g}"


def sliver_sentence(n: int, area_um2: float) -> str:
    """'38 tiny slivers, 9 µm² in total, are below one droplet and are skipped.' — the honest line for slicing noise."""
    n = int(n)
    return (f"{n:,} tiny sliver{'s' if n != 1 else ''}, {_um2(area_um2)} µm² in total, "
            f"{'are' if n != 1 else 'is'} below one droplet and {'are' if n != 1 else 'is'} skipped.")


def pattern_sentence(closed: int = 0, narrowed: int = 0) -> str:
    """'Pattern not kept' (widened thin features merged / gaps closed) in plain words."""
    tail = " — some of its gaps close" if closed else (" — some of its gaps narrow" if narrowed else "")
    return f"The pattern is finer than one printed line at this size{tail}."


def model_sentence(code: str, severity: str = "fail") -> str:
    """A whole-model flag (no layer): 'The model: its surface has holes, so parts may be missing.'"""
    return f"The whole model: {code_sentence(code, severity)}."


def ok_layer_sentence() -> str:
    return "Nothing to fix on this layer."


def empty_layer_sentence() -> str:
    return "Nothing prints on this layer — everything here is finer than one printed line."


def coupon_sentence() -> str:
    return "The coupon is meant to fail in places."


def optimize_reason(code: Optional[str], *, pattern: bool = False) -> str:
    """The one sentence of the "Slice as is / Optimize for AJ…" prompt (the reason + what a redesign would do)."""
    if code and code in OPT_REASON:
        return OPT_REASON[code]
    if pattern:
        return OPT_REASON["PATTERN"]
    return OPT_REASON_DEFAULT


def optimize_action(code: Optional[str]) -> str:
    """What the optimizer would do about the reason (one plain sentence)."""
    return OPT_ACTION.get(code or "", OPT_ACTION_DEFAULT)


def coverage_sentence(coverage: Optional[float], largest_gap_um: Optional[float]) -> str:
    """The playback chip in plain words."""
    if coverage is None:
        return "Coverage not available in this build."
    if largest_gap_um and largest_gap_um > 0:
        return f"Covers {coverage:.1%} — gaps up to {largest_gap_um:,.0f} µm stay open."
    return f"Covers {coverage:.1%} — no gaps."


# --------------------------------------------------------------------------- #
# the rationale dropdown
# --------------------------------------------------------------------------- #
@dataclass
class Rationale:
    """What a "Why ▾" dropdown shows, in reading order."""
    heading: str
    rows: list = field(default_factory=list)       # [(key, value)] — the value in mono with its unit
    bullets: list = field(default_factory=list)    # short plain lines
    basis: list = field(default_factory=list)      # muted, last: formulas, [ASSUMED] / [VERIFY], sources

    def paragraphs(self) -> list[str]:
        """Every block of text the dropdown shows (tests: none over MAX_PARA_WORDS words)."""
        return [self.heading, *(f"{k}: {v}" for k, v in self.rows), *self.bullets, *self.basis]

    def text(self) -> str:
        return "\n".join(self.paragraphs())


_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’\-]*")
#: tokens that belong to a number (units, symbols of a "z = 1.0 µm" read-out) — excluded with the numbers
UNIT_TOKENS = {"µm", "µm²", "mm", "mm²", "mm³", "°", "%", "s", "min", "h", "×", "x", "z", "k", "n", "=", "mm/s",
               "µm/rev"}


def word_count(text: str, *, numbers: bool = False) -> int:
    """Words in `text` (the word budget): numbers, tokens with a digit and their units / symbols ("µm", "°", "z" of
    "z = 1.0 µm") are excluded unless `numbers`."""
    toks = re.split(r"\s+", str(text or "").strip())
    n = 0
    for t in toks:
        if not t:
            continue
        bare = t.strip(".,;:()[]·—–-…~")
        if any(ch.isdigit() for ch in t) or bare in UNIT_TOKENS:
            if numbers:
                n += 1
            continue
        if _WORD_RE.search(t):
            n += 1
    return n


def split_para(text: str, max_words: int = MAX_PARA_WORDS) -> list[str]:
    """A long line → short paragraphs (≤ max_words words each, numbers counted), split at sentence ends, then at
    '; ', ' — ', ', ' and finally between words.  Nothing is dropped; the pieces join back to the same words."""
    text = " ".join(str(text or "").split())
    if not text:
        return []
    if word_count(text, numbers=True) <= max_words:
        return [text]
    for sep_re in (r"(?<=[.!?])\s+(?=[A-Z(\[])", r"(?<=;)\s+", r"\s+(?=—\s)", r"(?<=,)\s+"):
        parts = [p for p in re.split(sep_re, text) if p.strip()]
        if len(parts) > 1:
            out: list[str] = []
            cur = ""
            for p in parts:
                cand = (cur + " " + p).strip() if cur else p
                if cur and word_count(cand, numbers=True) > max_words:
                    out.append(cur)
                    cur = p
                else:
                    cur = cand
            if cur:
                out.append(cur)
            res: list[str] = []
            for p in out:
                res += split_para(p, max_words) if word_count(p, numbers=True) > max_words else [p]
            return res
    words = text.split(" ")
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]


def _num(pattern: str, texts: Iterable[str], fn=max) -> Optional[float]:
    vals = []
    for t in texts:
        for m in re.finditer(pattern, str(t)):
            try:
                vals.append(float(m.group(1).replace(",", "")))
            except (ValueError, IndexError):
                pass
    return fn(vals) if vals else None


def _sev(v: Any) -> str:
    return str(getattr(v, "value", v)).lower()


def _ids(flags: Sequence, show: int = 3) -> Optional[str]:
    ids = list(dict.fromkeys(str(getattr(f, "feature_id", "") or "") for f in flags if getattr(f, "feature_id", None)))
    if not ids:
        return None
    return ", ".join(ids[:show]) + (f" and {len(ids) - show:,} more" if len(ids) > show else "")


def _runs_text(runs: Sequence[tuple[int, int]], show: int = 4) -> str:
    parts = [f"{a:,}" if a == b else f"{a:,}–{b:,}" for a, b in runs[:show]]
    more = len(runs) - show
    return ", ".join(parts) + (f" (+{more:,} more)" if more > 0 else "")


#: the words a check's message ends with when it judged a lean at a fitted preset's growth (`ProcessProfile.
#: lean_growth_text`): "judged at …", up to the end of its clause (a "(typical 3.6)" kept)
_GROWTH_RE = re.compile(r"judged at (?:[^;()]|\(typical [\d.]+\))*")


def growth_phrase(message: str) -> str:
    """The growth a flag's message says its lean was judged at ("judged at the low end of the preset's measured pillar
    growth, 2.9 µm per layer (typical 3.6)"), or "" when it names none (the layer height, as before)."""
    m = _GROWTH_RE.search(str(message or ""))
    return m.group(0).strip().rstrip(",;. ") if m else ""


def growth_assumed(profile: Any, kind: Optional[str] = "pillar") -> Optional[str]:
    """In plain words, the growth per layer the leans of `kind` are judged at when it is not the layer height (a fitted
    preset's growth range, or a growth margin): "2.9 µm per layer: the low end of the measured growth (typical 3.6 µm)".
    None at the layer height (every shipped preset without a margin).  `kind` None: a layer's section (the lowest)."""
    try:
        f = float(profile.lean_growth_factor(kind))
    except Exception:
        return None
    if f == 1.0:
        return None
    h = float(profile.layer_height_um)
    m = float(getattr(profile, "growth_margin", 0.0) or 0.0)
    kinds = ["pillar", "wall", "pad"] if kind is None else ["pad" if kind == "fill" else kind]
    lows = [le for le in (profile.growth_low_end(k) for k in kinds) if le is not None and le[0] < le[1]]
    less = f" less {m * 100:g} %" if m else ""
    if lows:
        low, typ = min(lows, key=lambda t: t[0] / t[1])
        return f"{h * f:.3g} µm per layer: the low end of the measured growth (typical {typ:.3g} µm){less}"
    return f"{h * f:.3g} µm per layer: the layer height{less}"


def allowed_step_um(profile: Any) -> Optional[float]:
    """The per-layer step the critical angle allows: layer height / tan(critical) (µm, ours) — with a fitted growth
    range, at the growth the checks judge it at (`ProcessProfile.lean_dz_mm`)."""
    try:
        dz = float(profile.layer_height_um)
        if hasattr(profile, "lean_dz_mm"):
            dz = float(profile.lean_dz_mm(dz, None))
        th = math.radians(float(profile.critical_angle_deg))
        return dz / math.tan(th) if th > 0 else None
    except Exception:
        return None


def clearance_limit(profile: Any, stack_layers: Optional[int] = None) -> str:
    """The clearance every CLEARANCE and CONVERGE check uses, in the flags' own words: the measured clearance grown with
    the stack's height, c(n) at the plan's `stack_layers` (`ProcessProfile.clearance_at_um`), with its layer count when
    it differs from the plain clearance — "133 µm clearance (at 120 layers)"; "75 µm clearance" otherwise or when the
    layer count is not given."""
    c0 = float(profile.clearance_um)
    if stack_layers is None or not hasattr(profile, "clearance_at_um"):
        return f"{c0:g} µm clearance"
    n = max(1, int(stack_layers))
    c = float(profile.clearance_at_um(n))
    return f"{c0:g} µm clearance" if abs(c - c0) < 1e-6 else f"{c:.0f} µm clearance (at {n} layers)"


def range_rationale(codes: Sequence[str], runs: Sequence[tuple[int, int]], severity: str, *, profile: Any = None,
                    flags: Sequence = (), z_um: Optional[tuple[float, float]] = None, n_layers: Optional[int] = None,
                    code_meaning: Optional[dict] = None, stack_layers: Optional[int] = None) -> Rationale:
    """The "Why ▾" dropdown of a range (or a group of ranges told by the same reason).

    `flags` = the plan's WARN / FAIL flags on those layers (their numbers fill the rows; their messages, split short,
    are the Basis); `code_meaning` = {code: meaning} (H.CODE_INFO) for the bullets; `stack_layers` = the plan's layer
    count, for the clearance the checks use (`clearance_limit`)."""
    sev = str(severity).lower()
    code = primary_code(codes) or ""
    lay = runs_label(runs)
    heading = f"Why {lay.lower()} {'fail' if sev == 'fail' else 'are flagged'}"
    if len(runs) == 1 and runs[0][0] == runs[0][1]:
        heading = f"Why {lay.lower()} {'fails' if sev == 'fail' else 'is flagged'}"
    rows: list[tuple[str, str]] = []
    n = n_layers if n_layers is not None else sum(b - a + 1 for a, b in runs)
    rows.append(("Where", f"k {_runs_text(runs)}"))
    if z_um is not None:
        rows.append(("Height", f"z {z_um[0]:,.1f}–{z_um[1]:,.1f} µm" if z_um[1] != z_um[0] else f"z {z_um[0]:,.1f} µm"))
    rows.append(("Layers", f"{int(n):,}"))
    named = [c for c in dict.fromkeys(str(c) for c in codes) if c not in INFO_CODES]
    rows.append(("Checks", ", ".join(named) or "—"))
    # v1.1 (S2): the Basis quotes the group's own checks — a STRUT_DROP flag is told by its own line, not another's
    msgs = [str(getattr(f, "message", "") or "") for f in flags
            if not named or str(getattr(f, "code", "")) in named]
    crit = getattr(profile, "critical_angle_deg", None) if profile is not None else None
    dz = getattr(profile, "layer_height_um", None) if profile is not None else None
    step = allowed_step_um(profile) if profile is not None else None
    by_code = {c: [f for f in flags if getattr(f, "code", "") == c] for c in named}
    if "ANGLE" in named:
        worst = _num(r"(\d+(?:\.\d+)?)° < critical", [getattr(f, "message", "") for f in by_code["ANGLE"]], min)
        if worst is not None:
            rows.append(("Leans", f"{worst:.1f}° from the substrate"))
    if "SUPPORT" in named:
        far = _num(r"≈\s?(\d+(?:\.\d+)?) µm beyond", [getattr(f, "message", "") for f in by_code["SUPPORT"]], max)
        if far is not None:
            rows.append(("Sticks out", f"{far:,.2f} µm past the layer below"))
    if "STEP" in named:
        big = _num(r"lateral step (\d+(?:\.\d+)?) µm", [getattr(f, "message", "") for f in by_code["STEP"]], max)
        if big is not None:
            rows.append(("Largest step", f"{big:,.2f} µm per drop"))
    if "CLEARANCE" in named:
        gap = _num(r"edge gap (-?\d+(?:\.\d+)?) µm", [getattr(f, "message", "") for f in by_code["CLEARANCE"]], min)
        if gap is not None:
            rows.append(("Closest gap", f"{gap:,.0f} µm edge to edge"))
    if "DROPPED" in named:
        area = _num(r"([\d,]+) µm²", [getattr(f, "message", "") for f in by_code["DROPPED"]], max)
        if area is not None:
            rows.append(("Not printed", f"{area:,.0f} µm² on the worst layer"))
    if code == STRUT_DROP:                                   # v1.1 (S2): the one drop and how much of the strut it covers
        sm = [str(getattr(f, "message", "") or "") for f in by_code.get(STRUT_DROP, [])]
        lo, hi = _num(_STRUT_COVER_RE.pattern, sm, min), _num(_STRUT_COVER_RE.pattern, sm, max)
        if lo is not None:
            rows.append(("Covered", f"{_pct_text(lo, hi)} of the section by its one drop"))
        drops = sorted({(float(m.group(1)), float(m.group(2))) for t in sm for m in _STRUT_DROP_RE.finditer(t)})
        if drops:
            a, b = drops[0], drops[-1]
            rows.append(("Drop", f"ArcR {a[0]:g} µm, a {a[1]:g} µm disc" if a == b else
                         f"ArcR {a[0]:g}–{b[0]:g} µm, {a[1]:g}–{b[1]:g} µm discs"))
    # the limit that applies
    kind = "pillar" if code == "ANGLE" else None        # a column's lean: the pillars' growth; a section: the lowest
    grown = growth_assumed(profile, kind) if profile is not None else None
    if grown and dz is not None and crit is not None and 0 < float(crit) < 90:
        step = float(profile.lean_dz_mm(float(dz), kind)) / math.tan(math.radians(float(crit)))
    if code in ("ANGLE", "SUPPORT", "OVERHANG") and crit is not None:
        lim = f"{float(crit):g}° from the substrate"
        if step is not None and dz is not None and code != "OVERHANG":
            lim += (f" = {step:.2f} µm per {float(dz):g} µm layer" if not grown else
                    f" = {step:.2f} µm per layer at the growth below")
        rows.append(("Limit", lim))
        if grown and code != "OVERHANG":                 # a fitted growth range (or a margin): which growth, in words
            rows.append(("Growth", grown))
    elif code == "STEP" and getattr(profile, "max_lean_step_um", None):
        rows.append(("Limit", f"{float(profile.max_lean_step_um):g} µm per drop (measured)"))
    elif code == "CLEARANCE" and profile is not None and getattr(profile, "clearance_um", None) is not None:
        rows.append(("Limit", clearance_limit(profile, stack_layers)))
    elif code in ("DROPPED", "GAP", "SUBTRACE") and profile is not None:
        rows.append(("Limit", f"{float(profile.min_trace_um):g} µm min trace"))
    elif code == STRUT_DROP:
        lim = _num(_STRUT_LIMIT_RE.pattern, msgs, max)
        if lim is not None:
            rows.append(("Limit", f"≥ {lim:g} % of the section covered [ASSUMED]"))
    who = _ids([f for f in flags if getattr(f, "code", "") == code])
    if who:
        rows.append(("Features", who))
    # bullets: what each check means, then what helps
    meaning = code_meaning or {}
    bullets = []
    for c in named[:4]:
        m = meaning.get(c)
        bullets.append(f"{c}: {m}." if m else f"{c}: {code_sentence(c, sev)}.")
    if code in CODE_HELP:
        bullets.append(CODE_HELP[code])
    bullets = [p for b in bullets for p in split_para(b)]
    # basis: the flags' own words (first few, deduplicated), split short
    basis: list[str] = []
    seen = set()
    for m in msgs:
        key = re.sub(r"[\d.,]+", "#", m)[:80]
        if not m or key in seen:
            continue
        seen.add(key)
        basis.append(m)
        if len(basis) >= 3:
            break
    if len(msgs) > len(basis):
        basis.append(f"{len(msgs):,} flags in all on these layers — the Flags tab lists every one.")
    if dz is not None:
        basis.append(f"Layer height {float(dz):g} µm [ASSUMED] — the user's estimate; every slope and step follows "
                     "from it (ours).")
    basis = [p for b in basis for p in split_para(b)]
    return Rationale(heading=heading, rows=rows, bullets=bullets, basis=basis)


def layer_rationale(k: int, *, severity: str, codes: Sequence[str], text: str = "", other: Sequence[str] = (),
                    z_um: Optional[float] = None, allowed_um: Optional[float] = None, dz_um: Optional[float] = None,
                    n_spots: int = 0, edge_fraction: float = 0.0, source: str = "", note: Optional[str] = None,
                    code_meaning: Optional[dict] = None, include_source: bool = True) -> Rationale:
    """The layer panel's "Why ▾" (the explanation of layer k: H.explain_for → LayerExplain), laid out for reading."""
    sev = str(severity).lower()
    rows = [("Layer", f"{int(k):,}")]
    if z_um is not None:
        rows.append(("Height", f"z {z_um:,.1f} µm"))
    named = [c for c in dict.fromkeys(str(c) for c in codes) if c not in INFO_CODES]
    if named:
        rows.append(("Checks", ", ".join(named)))
    if allowed_um:
        rows.append(("Allowed step", f"{allowed_um:.2f} µm per {dz_um or 0:g} µm layer"))
    if n_spots:
        rows.append(("Spots", f"{n_spots:,} along {edge_fraction:.1%} of the outline"))
    meaning = code_meaning or {}
    bullets = [p for c in named[:4] for p in split_para(f"{c}: {meaning.get(c) or code_sentence(c, sev)}.")]
    basis = []
    if source and include_source:
        basis.append(f"Source: {source} (ours).")
    if note:
        basis += split_para(str(note))
    heading = (f"Why layer {int(k):,} fails" if sev == "fail" else f"Why layer {int(k):,} is flagged")
    return Rationale(heading=heading, rows=rows, bullets=bullets, basis=basis)


# --------------------------------------------------------------------------- #
# ranges → groups told by one sentence each
# --------------------------------------------------------------------------- #
@dataclass
class RangeGroup:
    severity: str                 # "fail" | "warn"
    code: str                     # the primary code of the group
    codes: list                   # every WARN / FAIL code in the group's ranges
    runs: list                    # [(k0, k1)]
    z_um: Optional[tuple] = None  # (z0, z1) µm over the group
    n_layers: int = 0
    cover: Optional[tuple] = None  # v1.1 (S2) STRUT_DROP: (least, most) % of a section its drop covers on the run
    plural: bool = False           # v1.1 (S2) STRUT_DROP: some layer of the run has two or more such struts
    said: Optional[list] = None    # 1.9: the layers the sentence names, when a warning stands for a run (`said_runs`)

    @property
    def k0(self) -> int:
        return int(self.runs[0][0]) if self.runs else 0

    def sentence(self) -> str:
        if self.code == STRUT_DROP:
            lo, hi = self.cover or (None, None)
            return strut_drop_sentence(self.runs, lo, hi, plural=self.plural)
        return range_sentence([self.code], self.said or self.runs, self.severity)


def group_ranges(ranges: Sequence, flags: Sequence = (), *, max_groups: int = 8,
                 statuses: Sequence = ()) -> list[RangeGroup]:
    """FailureRanges → groups of ranges told by the same plain reason (severity, primary code), FAIL first, each group
    in layer order.  A range's reason is the primary code of ITS severity's flags on its layers (a FAIL layer's WARN
    codes — e.g. the per-layer OVERHANG — are not why it fails), else of its status codes.

    With `statuses` (v1.0), every range is first split by each layer's OWN status: a FAIL sentence names FAIL
    layers only, and the WARN layers inside a FAIL range get their own WARN sentence ("Layer 0: the surface faces down
    too steeply here.").  It is also split by each layer's own primary code (v1.1): a sentence names only the layers
    its reason is true of.

    v1.1 (S2): the STRUT_DROP WARN is never another range's reason and never hides behind one: it is left out of the
    grouping above (a layer it alone makes WARN is in no other group) and each of its runs of layers is a group of its
    own, with the share of the section covered (`strut_drop_runs`; from the statuses, without numbers, when no flag
    says it)."""
    by_k: dict[int, dict[str, set]] = {}
    strut_ks: set = set()
    for f in flags or ():
        k = getattr(f, "k", None)
        s_ = _sev(getattr(f, "severity", ""))
        if k is None or s_ not in ("fail", "warn") or getattr(f, "code", "") in INFO_CODES:
            continue
        if str(f.code) == STRUT_DROP:
            strut_ks.add(int(k))
            continue
        by_k.setdefault(int(k), {}).setdefault(s_, set()).add(str(f.code))
    st = {}
    z_at = {}
    sc_at: dict[int, tuple] = {}
    for x in statuses or ():
        st[int(x.k)] = _sev(getattr(x, "severity", "ok"))
        z_at[int(x.k)] = float(getattr(x, "z_mm", 0.0) or 0.0) * 1000.0
        codes_x = tuple(getattr(x, "codes", ()) or ())
        if STRUT_DROP in codes_x:
            strut_ks.add(int(x.k))
        sc_at[int(x.k)] = tuple(c for c in codes_x if c != STRUT_DROP)
    runs: list[tuple] = []                                 # (sev, k0, k1, z0, z1, status codes)
    for r in ranges or ():
        sev_r = _sev(getattr(r, "severity", "warn"))
        if sev_r not in ("fail", "warn"):
            continue
        k0, k1 = int(r.k0), int(r.k1)
        z0 = float(getattr(r, "z0_mm", 0.0) or 0.0) * 1000.0
        z1 = float(getattr(r, "z1_mm", 0.0) or 0.0) * 1000.0
        rcodes0 = tuple(getattr(r, "codes", ()) or ())
        rcodes = tuple(c for c in rcodes0 if c != STRUT_DROP)
        if not st:
            if STRUT_DROP in rcodes0 and not rcodes:
                if not flags:
                    strut_ks.update(range(k0, k1 + 1))
                continue                                   # told by its own STRUT_DROP group only
            runs.append((sev_r, k0, k1, z0, z1, rcodes))
            continue
        cur = None
        cur_pk = None
        for k in range(k0, k1 + 1):
            sk = st.get(k, sev_r)
            if sk not in ("fail", "warn"):
                sk = None
            kc = sc_at.get(k, rcodes)
            if sk is not None and k in strut_ks and not by_k.get(k, {}).get(sk) and \
                    not [c for c in kc if c not in INFO_CODES]:
                sk = None                                  # STRUT_DROP alone: its own group says it
            # the layer's OWN reason (parent, v1.1 follow-up): a reopened design's 7 CLEARANCE layers inside 205
            # stair-step OVERHANG layers named all 210 "two features sit so close" — a run is one reason
            pk = (primary_code(by_k.get(k, {}).get(sk, ())) or primary_code(kc)) if sk else None
            if cur is not None and (sk != cur[0] or k != cur[2] + 1 or pk != cur_pk):
                runs.append(cur)
                cur = None
            if sk is None:
                continue
            cur_pk = pk
            if cur is None:
                cur = (sk, k, k, z_at.get(k, z0), z_at.get(k, z0), tuple(kc))
            else:
                cur = (sk, cur[1], k, cur[3], z_at.get(k, z1), tuple(dict.fromkeys([*cur[5], *kc])))
        if cur is not None:
            runs.append(cur)
    groups: dict[tuple, RangeGroup] = {}
    for sev, k0, k1, z0, z1, rcodes in runs:
        own: set = set()
        for k in range(k0, k1 + 1):
            own |= by_k.get(k, {}).get(sev, set())
        codes = sorted(own, key=lambda c: CODE_PRIORITY.index(c) if c in CODE_PRIORITY else 99) or \
            [c for c in rcodes if c not in INFO_CODES]
        code = primary_code(codes) or "?"
        key = (sev, code)
        g = groups.get(key)
        if g is None:
            g = groups[key] = RangeGroup(severity=sev, code=code, codes=list(codes), runs=[], z_um=(z0, z1))
        else:
            g.codes = list(dict.fromkeys([*g.codes, *codes]))
            g.z_um = (min(g.z_um[0], z0), max(g.z_um[1], z1))
        g.runs.append((k0, k1))
        g.n_layers += k1 - k0 + 1
    out = list(groups.values())
    # v1.1 (S2): each run of STRUT_DROP layers is its own group, with its numbers (one sentence per run)
    sruns = strut_drop_runs(flags)
    if not sruns and strut_ks:
        for k in sorted(strut_ks):
            if sruns and k == sruns[-1].k1 + 1:
                sruns[-1].k1 = k
            else:
                sruns.append(StrutDropRun(k, k))
    for r in sruns:
        z0, z1 = z_at.get(r.k0), z_at.get(r.k1)
        out.append(RangeGroup(severity="warn", code=STRUT_DROP, codes=[STRUT_DROP], runs=r.runs,
                              z_um=(z0, z1) if z0 is not None and z1 is not None else None,
                              n_layers=r.k1 - r.k0 + 1, cover=(r.lo, r.hi) if r.lo is not None else None,
                              plural=r.plural))
    for g in out:                                          # 1.9: a warning that stands for a run names its layers
        if g.code in RUN_CODES and flags:
            said = said_runs(g.code, g.severity, g.runs, flags)
            if said != [tuple(r) for r in g.runs]:
                g.said = said
    out.sort(key=lambda g: (0 if g.severity == "fail" else 1, g.k0))
    return out[:max_groups] if max_groups else out


_LAYERS_ONE_RE = re.compile(r"\bLayers (\d[\d,]*)(?=\s*[:)])")
#: v1.1 (S2): the optimizer's sentence for a code it has no sentence of its own for (`optimize.candidates.diagnose`:
#: "Layers 44–51: strut_drop problem.") → the plain sentence, so no code reaches the optimizer pane
_OPT_STRUT_RE = re.compile(r"\b(Layers? \d[\d,]*(?:–\d[\d,]*)?): strut_drop problem\.")


def fix_layers(text: str) -> str:
    """"Layers 167: …" → "Layer 167: …" for a single layer in a sentence written elsewhere (v1.0); v1.1 (S2): the
    optimizer's fallback "Layers 44–51: strut_drop problem." → "Layers 44–51: a strut printed as one drop covers only
    part of its section — slow the print speed well down here."."""
    s = _OPT_STRUT_RE.sub(lambda m: f"{m.group(1)}: {CODE_PLAIN[STRUT_DROP][1]}.", str(text or ""))
    return _LAYERS_ONE_RE.sub(r"Layer \1", s)


def detail_sentence(detail: Optional[dict] = None) -> str:
    """A DETAIL reason (F1: an edge detail finer than one printed line) in ONE short warning sentence; its numbers go
    in the Why dropdown (`detail_rationale`)."""
    d = dict(detail or {})
    if d.get("N"):
        return "The scalloped edge is finer than one printed line — it prints as a smooth outline."
    return "A detail of the design is finer than one printed line — it prints smooth."


def detail_rationale(detail: Optional[dict], k0: int, k1: int) -> Rationale:
    """The Why dropdown of a DETAIL reason: the numbers of `contour.detail_reasons` (count, spacing, the printable
    period, the heights that keep some / all of them), the operator's own sentence in the Basis."""
    d = dict(detail or {})
    rows = [("Where", f"k {k0:,}–{k1:,}" if k1 != k0 else f"k {k0:,}")]
    if d.get("N"):
        rows.append(("Scallops", f"{int(d['N']):,}"))
    if d.get("period_um") is not None:
        rows.append(("Apart", f"{float(d['period_um']):,.1f} µm (crest to crest)"))
    if d.get("p_min_um") is not None:
        rows.append(("Printable", f"≥ {float(d['p_min_um']):,.1f} µm apart (2 lines + the clearance)"))
    if d.get("depth_um") is not None:
        rows.append(("Depth", f"{float(d['depth_um']):,.2f} µm"))
    if d.get("height_mm") is not None:
        rows.append(("At", f"{float(d['height_mm']) * 1000:,.0f} µm tall"))
    if d.get("count_min") and d.get("height_for_min_mm"):
        rows.append((f"Keep {int(d['count_min'])}", f"≈ {float(d['height_for_min_mm']) * 1000:,.0f} µm tall"))
    if d.get("N") and d.get("height_for_all_mm"):
        rows.append((f"Keep all {int(d['N'])}", f"≈ {float(d['height_for_all_mm']) * 1000:,.0f} µm tall"))
    bullets = ["Each scallop would be narrower than two printed lines with a gap, so the lines merge into one smooth "
               "edge — the shape prints, its scallops do not."]
    if d.get("printable_count"):
        bullets.append(f"At this size {int(d['printable_count'])} larger scallops would print — Optimize for AJ… "
                       "can redraw the edge with them (it never smooths them away).")
    else:
        keep = (f"; keeping {int(d['count_min'])} needs ≈ {float(d['height_for_min_mm']) * 1000:,.0f} µm tall"
                if d.get("count_min") and d.get("height_for_min_mm") else "")
        bullets.append(f"At this size no scallop prints{keep}.")
    basis = split_para(fix_layers(d.get("plain") or "")) + ["Source: optimize.contour.detail_reasons via "
                                                            "candidates.diagnose (ours)."]
    return Rationale(heading="Why the detail is lost", rows=rows, bullets=bullets, basis=basis)


# --------------------------------------------------------------------------- #
# v1.1 Phase 2: a lattice value the generator refuses, in plain words
# --------------------------------------------------------------------------- #
@dataclass
class LimitText:
    """A refused lattice value: one plain sentence, the nearest valid value (as the generator says it), the card field
    it belongs to (a `lattice_params` name, or None for the whole lattice) and the generator's own message."""
    text: str
    nearest: Optional[str] = None
    field: Optional[str] = None
    raw: str = ""

    def line(self) -> str:
        """"<sentence> Nearest valid: <value>." — the card's inline message."""
        if not self.nearest:
            return self.text
        n = re.sub(r"\bnx\b", "cells in x", self.nearest)
        n = re.sub(r"\bny\b", "cells in y", n)
        n = re.sub(r"\bnz\b", "tiers", n)
        return f"{self.text} Nearest valid: {n.rstrip('.')}."


_LIMIT_RULES: list = [
    # (pattern on the generator's message, field, plain sentence — {groups} filled from the match)
    (r"strut angle ([\d.]+)° is below the critical angle ([\d.]+)°", "strut_angle_deg",
     "Struts must lean at the critical angle ({1}°) or more — {0}° is shallower."),
    (r"strut angle ([\d.]+)° steps .* above the measured lean step ([\d.]+) µm", "strut_angle_deg",
     "At {0}° each drop would step further than the preset's measured lean step ({1} µm)."),
    (r"a 90° strut cannot span", "strut_angle_deg", "A 90° strut cannot reach the next node — use an angle below 90°."),
    (r"strut_angle_deg must be in \(0, 90\]", "strut_angle_deg",
     "The strut angle is measured from the substrate: above 0° and at most 90°."),
    (r"height ([\d.,]+) µm is too low for (\d+) tier\(s\) of [^:]+: each tier needs ≥ (\d+) layers \(([\d.,]+) µm\)",
     "height_um", "{0} µm is too low for {1} tier{s1}: each tier needs {3} µm for its struts to reach the next node "
                  "at the strut angle."),
    (r"height ([\d.,]+) µm is less than (?:two layers|one [\d.]+ µm layer|one rod set)", "height_um",
     "{0} µm is less than the lattice's first layers."),
    (r"layers (\d+) and height ([\d.,]+) µm disagree", "height_um", "The layers ({0}) and the height ({1} µm) disagree — "
                                                                   "give one of them."),
    (r"wall ([\d.,]+) µm is thinner than one printed trace \(([\d.,]+) µm line width", "wall_um",
     "A {0} µm wall is thinner than one printed line ({1} µm)."),
    (r"cell ([\d.,]+) µm leaves no opening inside ([\d.,]+) µm walls", "cell_um",
     "A {0} µm cell leaves no opening inside its {1} µm walls."),
    (r"grid does not cover the ([\d.,]+) µm trim circle", "nx",
     "The grid does not cover the {0} µm trim circle — the rim would stand apart from the cells."),
    (r"trim circle ([\d.,]+) µm across leaves nothing", "trim_dia_um",
     "A {0} µm trim circle leaves nothing of the lattice."),
    (r"^(cell_um|nx|ny|nz|strut_drops|pillar_drops|pad_layers|cap_layers|layers) must be ([^()]+) \(got", "{0}",
     "{0} must be {1}."),
    (r"would FAIL \((\d+) FAIL flag\(s\); first: (\w+)", None,
     "This lattice would fail its own self-check ({0} failing check(s), first {1}) — nothing is clamped."),
    (r"cap: the lattice has no top layer", "cap", "The cap needs a lattice top to grow from."),
]
#: card labels for the generator's keyword names in a plain sentence
_LIMIT_NAMES = {"cell_um": "The cell", "nx": "Cells in x", "ny": "Cells in y", "nz": "Tiers",
                "strut_drops": "Strut thickness", "pillar_drops": "Pillar thickness", "pad_layers": "Pad layers",
                "cap_layers": "Cap plate layers", "layers": "Layers"}


def lattice_limit_text(message: str) -> LimitText:
    """`lattice()` / `lattice_limits()` refused a value (their ValueError text): one plain sentence + the nearest valid
    value the generator names (never clamp silently — the card shows this and Generate waits)."""
    raw = str(message or "").strip()
    head, nearest = raw, None
    m = re.search(r"\s+—\s+nearest valid:\s*(.+)$", raw)
    if m:
        head, nearest = raw[:m.start()], m.group(1).strip()
    tail = ""
    if "would FAIL" in raw:
        m2 = re.search(r"—\s*change the parameters \(([^)]*)\)", raw)
        if m2:
            tail = " Try " + m2.group(1).replace(", no cap", ", or no cap") + "."
    for pat, fld, text in _LIMIT_RULES:
        mm = re.search(pat, raw)
        if mm:
            g = [x for x in mm.groups()]
            if fld == "{0}":
                fld = g[0]
                g[0] = _LIMIT_NAMES.get(g[0], g[0])
            s1 = "" if len(g) > 1 and g[1] == "1" else "s"
            return LimitText(text=text.format(*g, s1=s1) + tail, nearest=nearest, field=fld, raw=raw)
    head = re.sub(r"\s*\(Mike [^)]*\)", "", head).strip().rstrip(".")
    head = head[:1].upper() + head[1:]
    return LimitText(text=(head + ".") if head else "This value cannot be built.", nearest=nearest, raw=raw)


__all__ = ["honest_text", "CODE_PLAIN", "CODE_PRIORITY", "CODE_HELP", "OPT_REASON", "MAX_PARA_WORDS", "Rationale", "RangeGroup",
           "code_sentence", "primary_code", "runs_label", "range_sentence", "verdict_plain", "zero_height_sentence",
           "nothing_sentence", "no_layers_sentence", "pattern_sentence", "model_sentence", "ok_layer_sentence",
           "empty_layer_sentence", "coupon_sentence", "optimize_reason", "optimize_action", "coverage_sentence", "word_count",
           "split_para", "range_rationale", "layer_rationale", "group_ranges", "allowed_step_um", "VERDICT_CHIP",
           "fix_layers", "detail_sentence", "detail_rationale", "LimitText", "lattice_limit_text", "STRUT_DROP",
           "StrutDropRun", "strut_drop_runs", "strut_drop_sentence", "strut_drop_lines", "strut_drop_layer_sentence",
           "strut_drop_time_note"]
