"""
ajslice.echem.mathpanel — the equations behind the Echem tab with this design's numbers in them (v1.3, item 4; ours).

    rows = lines(info, cut=None, cell=None)      info = `design.describe(...)`, cut = `diffusion.diffusion_map(...)`,
                                                 cell = `unitcell.unit_cell(...)`

Each row is {"key", "label" (a short name), "html" (one line of rich text, the equation with the numbers, µm and SI
units), "tip" (what it means and where the numbers come from)}.  The text follows the app's rules: short labels, one
line per equation, the explanation in the tooltip, our estimates marked "est.".
"""
from __future__ import annotations

import math
from typing import Optional

MINUS = "−"


def sci(x: float, digits: int = 2) -> str:
    """3e-10 → '3.0 × 10<sup>−10</sup>' (rich text)."""
    if x is None or not math.isfinite(x):
        return "—"
    if x == 0:
        return "0"
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    return f"{m:.{max(1, digits - 1)}f} × 10<sup>{str(e).replace('-', MINUS)}</sup>"


def num(x: Optional[float], fmt: str = ".3f") -> str:
    if x is None:
        return "—"
    if isinstance(x, float) and not math.isfinite(x):
        return "∞"
    return format(float(x), fmt).replace("-", MINUS)


def _rate(c: float) -> str:
    return {0.5: "C/2", 0.25: "C/4", 0.1: "C/10", 0.2: "C/5"}.get(float(c), f"{float(c):g}C")


def _list(vals, fmt=".2f") -> str:
    return " / ".join(num(v, fmt) for v in vals)


def lines(info: dict, cut: Optional[dict] = None, cell: Optional[dict] = None) -> list[dict]:
    """The math panel's rows (see the module docstring)."""
    rows: list[dict] = []
    ew = float(info.get("eps_wall", 0.27))
    al = float(info.get("alpha", 1.5))
    D0 = float(info.get("D0", 3e-10))
    tiers = info.get("tiers") or []
    m = info.get("metrics")
    H = float(info.get("height_um") or 0.0)

    def add(key, label, html, tip):
        rows.append({"key": key, "label": label, "html": html, "tip": tip})

    # porosity per tier
    dens = [t.get("density") for t in tiers]
    if dens and all(d is not None for d in dens):
        por = [1.0 - d * (1.0 - ew) for d in dens]
        if len(dens) == 1:
            html = (f"<i>ε</i> = 1 {MINUS} <i>ρ̄</i> (1 {MINUS} <i>ε</i><sub>wall</sub>) = 1 {MINUS} {num(dens[0])} × "
                    f"(1 {MINUS} {num(ew, '.2f')}) = <b>{num(por[0])}</b>")
        else:
            html = (f"<i>ε</i><sub>k</sub> = 1 {MINUS} <i>ρ̄</i><sub>k</sub> (1 {MINUS} {num(ew, '.2f')}): "
                    f"<i>ρ̄</i> {_list(dens, '.3f')} → <b>{_list(por, '.3f')}</b>")
        add("porosity", "Porosity per tier", html,
            "ρ̄ is the share of each tier the printed lines fill (bottom tier first); ε_wall the porosity inside a "
            "printed line (FIB-SEM of the 120 µm wavy wall, 0.27 ± 0.04). The electrolyte fills the rest.")
    # transport per tier
    if m is not None:
        tr = m.get("tiers") or []
        dz = [float(t["Deff_ratio"]) for t in tr]
        taus = [float(t["tau_z"]) for t in tr]
        if info.get("cell") in ("pillars", "square", "hex", "wavy"):
            html = (f"<i>D</i><sub>eff</sub>/<i>D</i><sub>0</sub> = <i>ε</i><sub>ch</sub> / <i>τ</i>, <i>τ</i> = 1 "
                    f"(straight channels) → <b>{_list(dz, '.3f')}</b>")
            tip = ("Walls and pillars leave straight vertical channels: τ = 1 exactly, so D_eff / D0 is the channel "
                   "share 1 − ρ̄ (channels only; the walls' own pores add a little, see the battery line).")
        else:
            html = (f"<i>D</i><sub>eff</sub>/<i>D</i><sub>0</sub> (table) = <b>{_list(dz, '.3f')}</b>, "
                    f"<i>τ</i> = {_list(taus, '.3f')}")
            tip = ("From the TauFactor table of this cell at the tier's density and strut angle (voxelized unit cell, "
                   "channels only, est.). τ = ε D0 / D_eff (TauFactor's tortuosity factor).")
        add("transport", "Transport per tier", html, tip)
        if len(dz) > 1:
            hs = [float(t.get("height_um") or 0.0) for t in tiers]
            add("series", "Tiers in series",
                f"<i>D</i><sub>eff</sub>/<i>D</i><sub>0</sub> = <i>H</i> / Σ (<i>h</i><sub>k</sub> / "
                f"<i>D</i><sub>k</sub>) = <b>{num(m['values']['Deff_ratio'])}</b>",
                f"Through the thickness the tiers act in series (heights {_list(hs, '.0f')} µm, bottom first).")
        bw = ew ** al
        Bs = [d + rho * bw for d, rho in zip(dz, dens)] if dens and all(d is not None for d in dens) else []
        if Bs:
            add("walls", "With the walls' pores",
                f"<i>B</i> = <i>D</i><sub>z</sub> + <i>ρ̄</i> <i>ε</i><sub>wall</sub><sup>{num(al, '.1f')}</sup> = "
                f"{_list(dz, '.3f')} + {_list(dens, '.3f')} × {num(bw, '.3f')} = <b>{_list(Bs, '.3f')}</b>",
                "The battery check's transport per tier: the channels plus the electrolyte inside the printed lines "
                "in parallel (Bruggeman, an upper bound of that path).")
    # the cut
    if cut is not None and cut.get("deff_ratio") is not None:
        ch = cut.get("channels") or {}
        add("cut", "Diffusion map (cut)",
            f"<i>τ</i> = <i>ε D</i><sub>0</sub>/<i>D</i><sub>eff</sub> = {num(cut['eps'])} / "
            f"{num(cut['deff_ratio'])} = <b>{num(cut['tau'])}</b>; channels only {num(ch.get('tau'))}",
            "Solved on the vertical cut: c = 1 at the separator side, c = 0 at the collector, no flux through the "
            "sides; walls conduct at D0 ε_wall^α. A 2D cut lets the electrolyte move only in its plane, so a strut "
            "crossing the cut blocks it there.")
    if cell is not None and cell.get("tau") is not None:
        tab = (cell.get("table") or {}).get("tau")
        dev = cell.get("dev_tau")
        html = (f"<i>τ</i><sub>3D</sub> = {num(cell['eps'])} / {num(cell['deff_ratio'])} = <b>{num(cell['tau'])}</b>")
        if tab is not None and dev is not None:
            html += f"; table {num(tab)} ({'+' if dev >= 0 else MINUS}{abs(dev) * 100:.1f} %)"
        add("cell", "3D unit cell", html,
            f"One periodic {cell['cell']} cell at ρ̄ {cell['rho']:.3f}, {cell['angle_real']:.1f}°, "
            f"{cell['n']} × {cell['n']} × {cell['nh']} voxels, channels only (TauFactor's set-up: periodic sides).")
    # D_eff and H*
    deff_ratio, src = None, ""
    if m is not None:
        deff_ratio, src = float(m["values"]["Deff_ratio"]), "table"
    elif cut is not None and cut.get("deff_ratio"):
        deff_ratio, src = float(cut["deff_ratio"]), "cut"
    if deff_ratio is not None:
        deff = D0 * deff_ratio
        add("deff", "Effective diffusivity",
            f"<i>D</i><sub>eff</sub> = <i>D</i><sub>0</sub> × {num(deff_ratio)} = {sci(D0)} × {num(deff_ratio)} = "
            f"<b>{sci(deff)}</b> m² s<sup>{MINUS}1</sup>",
            "D0 = 3 × 10⁻¹⁰ m² s⁻¹ is an assumed electrolyte value (pending a measured one). "
            + ("D_eff / D0 from the table." if src == "table" else "D_eff / D0 from the diffusion map's cut."))
        rates = info.get("c_rates") or (0.5, 1, 2, 5)
        for c in rates:
            hs = math.sqrt(deff * 3600.0 / float(c)) * 1e6
            hh = H / hs if hs > 0 else float("nan")
            warn = " ⚠" if hh > 0.8 else ""
            add(f"hstar_{_rate(c)}", f"H* at {_rate(c)}",
                f"<i>H</i>* = √(<i>D</i><sub>eff</sub> · 3600 / {float(c):g}) = <b>{hs:,.0f} µm</b>; "
                f"<i>H</i>/<i>H</i>* = {num(H, '.0f')} / {hs:,.0f} = <b>{num(hh, '.2f')}</b>{warn}",
                "The thickness the electrolyte can feed at this C-rate (a scaling, ± 30 %, est.). Above 0.8 H* "
                "the bottom of the electrode may go unused at this rate; full use at 5C needs about 0.5 H*.")
    # grading and the clamp
    g = info.get("grade") or {}
    if g.get("tiers"):
        eps_t = [t["porosity"] for t in g["tiers"]]
        rho_t = [t["density"] for t in g["tiers"]]
        step = (eps_t[1] - eps_t[0]) * 100.0 if len(eps_t) > 1 else 0.0
        tip = ("The battery preset's tiers at this mean density (bottom first): porosity rising toward the separator "
               f"{step:.1f} points per tier, the mean kept, the bottom tier at ε ≥ 0.30; ρ̄ = (1 − ε) / (1 − ε_wall). "
               + " ".join(g.get("notes") or []))
        if min(rho_t) <= 0.0:
            need = (1.0 - (1.0 - step / 100.0 * (len(eps_t) - 1) / 2.0)) / (1.0 - ew) if step else 0.0
            add("grade", "Battery grade (preset)",
                f"<i>ε</i> = {_list(eps_t, '.3f')}: the top tier would be empty (needs <i>ρ̄</i> ≥ "
                f"{num(need, '.3f')})", tip)
        else:
            add("grade", "Battery grade (preset)",
                f"<i>ε</i> = {_list(eps_t, '.3f')} → <i>ρ̄</i> = <b>{_list(rho_t, '.3f')}</b>", tip)
            cl = g.get("clamped") or []
            add("clamp", "Self-supporting clamp",
                f"<i>ρ̄</i><sub>k</sub> ≤ <i>ρ̄</i><sub>k{MINUS}1</sub> → <b>{_list(cl, '.3f')}</b> "
                + ("(lowered)" if g.get("clamp_changed") else "(kept)"),
                "A tier may not be denser than the one below it, or its struts would hang over nothing "
                "(the overhang filter, forward pass). Density falling with height passes unchanged.")
    if g.get("own") and len(g["own"]) > 1:
        add("clamp_own", "This design's tiers",
            f"<i>ρ̄</i> = {_list(g['own'], '.3f')} → <b>{_list(g['own_clamped'], '.3f')}</b> "
            + ("(lowered)" if g.get("own_changed") else "(kept)"),
            "The self-supporting clamp on the design's own tier densities (bottom first).")
    return rows


def plain(rows: list[dict]) -> list[str]:
    """The rows as plain text lines (tests, a report)."""
    import re
    out = []
    for r in rows:
        t = re.sub(r"<sup>([^<]*)</sup>", r"^\1", r["html"])
        t = re.sub(r"<[^>]+>", "", t)
        out.append(f"{r['label']}: {t}")
    return out
