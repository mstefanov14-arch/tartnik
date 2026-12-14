#!/usr/bin/env python3
# Copyright 2026 Michael Stefanov
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Generate ``docs/reference/cli.md`` and ``docs/reference/assumptions.md`` from live ``ajslice`` code.

Usage:
    python kit/generate_docs_reference.py
    python kit/generate_docs_reference.py --out-cli docs/reference/cli.md --out-assumptions docs/reference/assumptions.md
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ajslice import assumptions as A  # noqa: E402
from ajslice.cli import build_parser  # noqa: E402
from ajslice.progress import LAYER_CONFIRM, SECONDS_CONFIRM  # noqa: E402


# Forbidden internal/project-management words that must never appear in public reference docs.
FORBIDDEN_WORDS_RE = re.compile(
    r"(?:\borchestrator\b|\bbuilder\b|\bwave\b|\bledger\b|\bCowork\b|desktop-58ldl35|\bD-\d{3}\b|\bWP-\w+|\bMike\b)",
    re.IGNORECASE,
)

# Order of replacements matters: more specific phrases first.
_SANITIZE_SUBS: tuple[tuple[str, str], ...] = (
    (r"\buser/process\s+rule\s+of\s+thumb\b", "process rule of thumb"),
    (r"\buser/process\s+D5\b", "process rule"),
    (r"\buser/process\s+Q2\b", "process rule"),
    (r"\buser/process\s+(?=Benchy|manta)", ""),
    (r"\buser/process\b", "process rule"),
    (r"\bthe\s+work-package\s+brief\b", "design specification"),
    (r"\bwork-package\s+brief\b", "design specification"),
    (r"\bas\s+work-package's\s+FLOOD_FACTOR\b", "matching lowpoly.FLOOD_FACTOR"),
    (r"\b(?:v\d+\.\d+\s+)?work-package\b", "development baseline"),
    (r"\(fix round,\s*Fixer\s*[A-Z]\)", "(numerical tolerance fix)"),
    (r"\bblind\s+QA\s+Q\d+-\d+\b", "validation test"),
    (r"\bQA's\b", "test"),
    (r"\bparent\s+\d{4}-\d{2}-\d{2}\b", "initial baseline"),
    (r"\b1\.8\s+package\s+[A-Z]\d+\b", "v1.8 calibration"),
    (r"\bpackage\s+[A-Z]\d+\b", "earlier calibration"),
    (r"\bE\d+\s+stage\s+[A-Z]\b", "v1.8 optimization"),
    (r"\bE\d+\s+\d{4}-\d{2}-\d{2}\b", "v1.8"),
    (r"\bon\s+this\s+container\b", "on the benchmark host"),
    (r"\bdocs/v1\.8/WORK_BUDGET_CALIBRATION\.md\b", "v1.8 work-budget calibration"),
    (r"\bdocs/v1\.8/DEPOSIT_SUPPORT\.md\b", "v1.8 deposit-support study"),
    (r"\bdocs/classify_rules\.md\s*§\d+\b", "classification rules"),
    (r"\s*\(docs/CALIBRATION_IMAGES\.md\s*§\d+\)", ""),
    (r"\bdocs/CALIBRATION_IMAGES\.md\b", "calibration-images guide"),
    (r"\s*\(review\s*§\d+\)", ""),
    (r"\(review\s+[A-Z]\d+:\s*", "("),
    (r"\s+\([SM]\d+\)", ""),
    (r"\[VERIFY[^\]]*\]", ""),
    (r"\[ASSUMED[^\]]*\]", ""),
    (r"\(ours\)", "(computed by Tartnik)"),
    (r"\bthe\s+group's\b", "Panat Lab's"),
    (r"\bthe\s+colleague's\s+PRG\b", "Panat Lab reference PRG"),
    (r"\(such as the manta\)", "(such as articulated multi-part models)"),
    (r"\b(?:the\s+)?manta\b", "articulated multi-part benchmark"),
    (r"\bBenchy\b", "complex bridge benchmark"),
    (r"\bring_angle\b", "tilted-ring test"),
    (r"\bthe\s+SYNTH\s+bracket's\b", "a reference bracket's"),
    (r",\s*300-NMC\b", ""),
    (r"\b300-NMC,\s*", ""),
    (r"\b300-NMC\b", "300-LFP"),
    (r"\(300-LFP,\s*300-LFP\)", "(300-LFP)"),
    (r"\b300-LFP\s*/\s*300-LFP\b", "300-LFP"),
    (r"\b300-LFP\s+and\s+300-LFP\b", "300-LFP"),
)


def sanitize_text(text: Optional[str], *, allow_wave_noun: bool = False) -> str:
    """Normalize whitespace and strip internal workflow terminology from public docs text."""
    if not text:
        return ""
    s = " ".join(str(text).split()).replace("%%", "%")
    for pat, repl in _SANITIZE_SUBS:
        s = re.sub(pat, repl, s)
    # Clean up artifacts left by stripped tags without merging `.ext` or `./path` into prior words.
    s = re.sub(r"\(\s*\)", "", s)
    s = re.sub(r"\s+([,;:])(?=\s|$)", r"\1", s)
    s = re.sub(r"\s+\)", ")", s)
    s = re.sub(r",\s*,", ",", s)
    s = re.sub(r";\s*;", ";", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    if not allow_wave_noun:
        m = FORBIDDEN_WORDS_RE.search(s)
        if m:
            raise ValueError(f"Forbidden internal term {m.group(0)!r} remained after sanitization in: {s!r}")
    return s


def md_cell(text: str) -> str:
    """Escape a string for safe inclusion inside a Markdown table cell."""
    return " ".join(text.split()).replace("|", r"\|")


def _format_default(action: argparse.Action) -> str:
    if getattr(action, "required", False):
        return "`required`"
    default = action.default
    if default is argparse.SUPPRESS or default is None:
        return "—"
    if isinstance(default, bool):
        return f"`{default}`"
    if isinstance(default, (list, tuple)) and not default:
        return "`[]`" if isinstance(default, list) else "`()`"
    return f"`{default!r}`" if isinstance(default, str) else f"`{default}`"


def _format_arg_spec(action: argparse.Action) -> str:
    if action.nargs == 0:
        return "flag"
    if action.choices is not None:
        choices = ",".join(str(c) for c in action.choices)
        return f"`{{{choices}}}`"
    if action.metavar is not None:
        mv = action.metavar if isinstance(action.metavar, str) else " ".join(action.metavar)
        return f"`{mv}`"
    dest = action.dest.upper()
    if action.nargs == "?":
        return f"`[{dest}]`"
    if action.nargs == "*":
        return f"`[{dest} ...]`"
    if action.nargs == "+":
        return f"`{dest} [{dest} ...]`"
    return f"`{dest}`"


def _format_flags(action: argparse.Action) -> str:
    return ", ".join(f"`{opt}`" for opt in action.option_strings)


def _action_help(formatter: argparse.HelpFormatter, action: argparse.Action) -> str:
    if not action.help or action.help is argparse.SUPPRESS:
        return ""
    raw = formatter._expand_help(action)
    return sanitize_text(raw, allow_wave_noun=("wave period" in raw))


def _usage_line(parser: argparse.ArgumentParser) -> str:
    raw = parser.format_usage()
    if raw.startswith("usage: "):
        raw = raw[len("usage: "):]
    return " ".join(raw.split())


def _iter_subparsers(parser: argparse.ArgumentParser) -> list[tuple[str, argparse.ArgumentParser, str]]:
    """Return [(name, subparser, help_text)] from any _SubParsersAction on ``parser``."""
    out: list[tuple[str, argparse.ArgumentParser, str]] = []
    help_by_name: dict[str, str] = {}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for ca in getattr(action, "_choices_actions", ()):
                help_by_name[ca.dest] = ca.help or ""
            for name, subp in action.choices.items():
                out.append((name, subp, help_by_name.get(name, "")))
    return out


def _render_leaf_command(cmd_path: str, parser: argparse.ArgumentParser, help_summary: str) -> list[str]:
    lines: list[str] = []
    heading_level = "####" if cmd_path.count(" ") >= 2 else "###"
    lines.append(f"{heading_level} `{cmd_path}`")
    lines.append("")
    if help_summary:
        lines.append(sanitize_text(help_summary, allow_wave_noun=("wave" in help_summary)))
        lines.append("")
    if parser.description:
        lines.append(sanitize_text(parser.description))
        lines.append("")

    lines.append("```text")
    lines.append(_usage_line(parser))
    lines.append("```")
    lines.append("")

    formatter = parser._get_formatter()
    pos_actions = [
        a for a in parser._actions
        if not a.option_strings and not isinstance(a, argparse._SubParsersAction) and a.help is not argparse.SUPPRESS
    ]
    if pos_actions:
        lines.append("**Positional arguments**")
        lines.append("")
        lines.append("| Argument | Syntax | Description |")
        lines.append("|---|---|---|")
        for a in pos_actions:
            desc = _action_help(formatter, a) or "—"
            lines.append(f"| `{a.dest}` | {md_cell(_format_arg_spec(a))} | {md_cell(desc)} |")
        lines.append("")

    for group in parser._action_groups:
        opt_actions = [
            a for a in group._group_actions
            if a.option_strings and not isinstance(a, argparse._HelpAction) and a.help is not argparse.SUPPRESS
        ]
        if not opt_actions:
            continue
        title = sanitize_text(group.title or "options")
        lines.append(f"**{title.capitalize() if title == 'options' else title}**")
        lines.append("")
        lines.append("| Flag | Argument | Default | Description |")
        lines.append("|---|---|---|---|")
        for a in opt_actions:
            desc = _action_help(formatter, a) or "—"
            lines.append(
                f"| {md_cell(_format_flags(a))} | {md_cell(_format_arg_spec(a))} | "
                f"{md_cell(_format_default(a))} | {md_cell(desc)} |"
            )
        lines.append("")
    return lines


def render_cli_md() -> str:
    """Build the complete Markdown content of ``docs/reference/cli.md`` from ``ajslice.cli``."""
    root = build_parser("ajslice")
    top_subs = _iter_subparsers(root)

    lines: list[str] = [
        "# CLI Reference",
        "",
        "<!-- Generated by kit/generate_docs_reference.py from ajslice.cli.build_parser(). Do not edit by hand. -->",
        "",
        "Invoke the command-line interface via `ajslice <subcommand> [options]`, `tartnik <subcommand> [options]`, "
        "or `python -m ajslice.cli <subcommand> [options]`. Run `<subcommand> --help` for live terminal help.",
        "",
        "## Subcommands Overview",
        "",
        "| Subcommand | Purpose |",
        "|---|---|",
    ]

    for name, subp, summary in top_subs:
        children = _iter_subparsers(subp)
        if children:
            child_list = ", ".join(f"`{c_name}`" for c_name, _, _ in children)
            purpose = f"{sanitize_text(summary)} (subcommands: {child_list})" if summary else f"Subcommands: {child_list}"
        else:
            purpose = sanitize_text(summary)
        lines.append(f"| `{name}` | {md_cell(purpose)} |")

    lines += [
        "",
        "## Units and Exit Codes",
        "",
        "- **CLI flags:** micrometers (`µm`) for process parameters, target heights, envelopes, cell pitch, and clearances; "
        "millimeters (`mm`) for parametric `pad` and `wavy` diameters (`--dia`).",
        "- **Generated `.lsp` files:** coordinates in millimeters (`mm`) for AutoCAD / VMTools.",
        "- **Exit codes:**",
        "  - `0`: completed with zero `FAIL` flags (or matching `.prg` feature count).",
        "  - `1`: completed with `FAIL` printability flags (`.lsp` outputs are still written), a `prg-check` feature-count mismatch, "
        "or `min-scale` finding no scale.",
        f"  - `2`: invalid input, illegal AutoCAD command name, non-empty `--out` without `--overwrite`, or slice exceeding the "
        f"`{LAYER_CONFIRM:,}`-layer / `{SECONDS_CONFIRM:g}`-second confirmation threshold without `--yes`.",
        "",
        "## Commands",
        "",
    ]

    for name, subp, summary in top_subs:
        children = _iter_subparsers(subp)
        if children:
            lines.append(f"### `ajslice {name}`")
            lines.append("")
            if summary:
                lines.append(sanitize_text(summary))
                lines.append("")
            lines.append("```text")
            lines.append(_usage_line(subp))
            lines.append("```")
            lines.append("")
            for c_name, c_subp, c_summary in children:
                lines.extend(_render_leaf_command(f"ajslice {name} {c_name}", c_subp, c_summary))
        else:
            lines.extend(_render_leaf_command(f"ajslice {name}", subp, summary))

    return "\n".join(lines).rstrip() + "\n"


def render_assumptions_md() -> str:
    """Build the complete Markdown content of ``docs/reference/assumptions.md`` from ``ajslice.assumptions``."""
    entries = A.all_assumptions()
    if A.LOAD_ERRORS:
        raise RuntimeError(f"ajslice.assumptions failed to load modules: {A.LOAD_ERRORS}")

    decides = [e for e in entries if e.group == "decides"]
    inner = [e for e in entries if e.group != "decides"]

    lines: list[str] = [
        "# Assumptions Registry",
        "",
        "<!-- Generated by kit/generate_docs_reference.py from ajslice.assumptions. Do not edit by hand. -->",
        "",
        f"Tartnik maintains an executable registry (`ajslice.assumptions`) of **{len(entries)}** assumed constants "
        "and heuristic thresholds read live from their defining Python modules rather than copied into static tables.",
        "",
        f"- **Decision & design assumptions (`decides`, {len(decides)} entries):** values that directly govern printability "
        "verdicts (`PASS` / `WARN` / `FAIL`), feature classification, sizing, or redesigned geometry.",
        f"- **Numerical & internal parameters (`inner`, {len(inner)} entries):** floating-point tolerances, grid snaps, "
        "sampling counts, memory caps, and search budgets that keep geometry operations stable and bounded.",
        "",
    ]

    for heading, blurb, subset in (
        (
            "Decision & Design Assumptions (`decides`)",
            "Constants that affect verdicts, classification boundaries, feature sizes, or optimizer geometry.",
            decides,
        ),
        (
            "Numerical & Internal Parameters (`inner`)",
            "Tolerances, sampling steps, cache limits, and compute budgets that do not represent physical material constants.",
            inner,
        ),
    ):
        lines.append(f"## {heading}")
        lines.append("")
        lines.append(blurb)
        lines.append("")
        by_mod: dict[str, list[A.Assumption]] = defaultdict(list)
        for item in subset:
            by_mod[item.module].append(item)

        for modname in sorted(by_mod):
            lines.append(f"### `{modname}`")
            lines.append("")
            lines.append("| Constant | Value | Unit | Decides | Source / Basis | Measured By |")
            lines.append("|---|---|---|---|---|---|")
            for item in sorted(by_mod[modname], key=lambda x: x.name):
                val = A.value_text(item)
                unit = sanitize_text(item.unit) or "—"
                decides_txt = sanitize_text(item.decides) or "—"
                source_txt = sanitize_text(item.source) or "—"
                measured_txt = sanitize_text(item.measured_by) or "—"
                lines.append(
                    f"| `{item.name}` | {md_cell(val)} | {md_cell(unit)} | "
                    f"{md_cell(decides_txt)} | {md_cell(source_txt)} | {md_cell(measured_txt)} |"
                )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _resolve_out(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (REPO / p)


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-cli", default="docs/reference/cli.md",
                    help="output path for the CLI reference Markdown (default: docs/reference/cli.md)")
    ap.add_argument("--out-assumptions", default="docs/reference/assumptions.md",
                    help="output path for the assumptions registry Markdown (default: docs/reference/assumptions.md)")
    args = ap.parse_args(list(argv) if argv is not None else None)

    out_cli = _resolve_out(args.out_cli)
    out_assumptions = _resolve_out(args.out_assumptions)
    out_cli.parent.mkdir(parents=True, exist_ok=True)
    out_assumptions.parent.mkdir(parents=True, exist_ok=True)

    cli_md = render_cli_md()
    assumptions_md = render_assumptions_md()

    out_cli.write_text(cli_md, encoding="utf-8", newline="\n")
    out_assumptions.write_text(assumptions_md, encoding="utf-8", newline="\n")

    print(f"wrote {out_cli} ({len(cli_md.splitlines())} lines)")
    print(f"wrote {out_assumptions} ({len(assumptions_md.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
