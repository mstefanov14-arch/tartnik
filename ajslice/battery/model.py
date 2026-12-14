"""
ajslice.battery.model — the built-in battery model check (v1.2): an LFP half-cell (Li-metal counter) in PyBaMM.

What it does: a DFN model of the printed positive electrode, built from per-tier thickness, porosity and electrolyte
transport efficiency B (see `tiers`), discharged at a set of C-rates:
* utilization = delivered capacity / theoretical capacity (Prada's c_max over the active-material share), energy,
  mean voltage;
* the critical thickness per C-rate: the electrode thickness (tier shares kept) at which utilization falls to 80 %,
  by bisection on thickness;
* the per-tier use at a chosen rate (share of each tier's capacity that was lithiated);
* the instant estimate H* = sqrt(D0 * B_eff * 3600 / C) next to it.

Model set-up (adapted from the R3 / C2 runs, which follow PyBaMM's own half-cell example):
* DFN with options {"working electrode": "positive", "calculate discharge energy": "true"}; Prada2013 positive
  electrode and electrolyte, Xu2019 lithium-metal exchange current; IDAKLU solver, rtol 1e-6, retried at looser
  tolerances and on a neighbouring mesh when the solver fails.
* Active material follows porosity: eps_AM(x) = f_AM * (1 - eps(x)), f_AM = 0.374 / (1 - 0.426) (Prada).
* **Transport efficiency varies with depth.**  PyBaMM's transport-efficiency submodels take one scalar exponent per
  electrode, so a small subclass of PyBaMM's ``Bruggeman`` submodel (below) multiplies each tier's porosity by a
  piecewise-constant "pore efficiency" B(x)/eps(x) taken from the tiers; the separator keeps its Bruggeman law.
  Verified: B = eps**1.5 reproduces the scalar-exponent runs to 1e-6.
* C-rate is on the cathode's theoretical capacity, Q_th = F c_max A f_AM L (1 - mean eps).

PyBaMM (BSD-3, https://github.com/pybamm-team/PyBaMM) is imported lazily and with telemetry off (`_env`).  Code adapted
from PyBaMM's half-cell example and submodels: Copyright (c) 2018-2024, the PyBaMM team, BSD-3-Clause.

All numbers are model results (ours), "model, not calibrated to your ink".

1.9 (row E5b): ``evaluate(..., chemistry=)`` names the positive electrode's parameter set (`battery.chemistry`, one data
file with each value's citation).  LFP (the default) runs exactly as before.  A set the maintainer has not marked
checked is refused (`chemistry.Unrunnable`, the tab's plain line); a checked set starts from its PyBaMM base set (its
OCP and exchange-current functions) with the data file's values over it, the same electrolyte law, separator and
lithium-metal counter electrode as LFP.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Optional

import numpy as np

from . import params as P
from .tiers import effective_transport

F = 96485.33212
EPS0, EAM0 = 0.426, 0.374  # Prada2013 positive electrode
F_AM = EAM0 / (1 - EPS0)
CMAX = 22806.0
AREA = 1e-4  # 1 cm2
DEFAULT_RATES = (0.1, 0.2, 0.5, 1.0, 2.0, 5.0)
CRIT_TARGET = 0.8
#: v1.3: time points of the c_e(z, t) / local-SOC profiles per C-rate (the Echem tab's animation)
PROFILE_FRAMES = 80


class Cancelled(Exception):
    """Raised inside `evaluate` when the cancel callback returns True."""


# --------------------------------------------------------------------------- #
# PyBaMM objects (lazy)
# --------------------------------------------------------------------------- #
_PB = None


def _pybamm():
    global _PB
    if _PB is None:
        from ._env import import_pybamm

        _PB = import_pybamm()
    return _PB


def _step(pb, zeta, name: str, cuts: list[float], N: int):
    e = pb.Parameter(f"Tier 1 {name}")
    for k in range(2, N + 1):
        e = e + (pb.Parameter(f"Tier {k} {name}") - pb.Parameter(f"Tier {k - 1} {name}")) * (zeta > cuts[k - 2])
    return e


def _model_class(pb):
    class TierBruggeman(pb.transport_efficiency.Bruggeman):
        """Bruggeman everywhere, except the positive electrode's electrolyte: eps * pore-efficiency(x)."""

        def get_coupled_variables(self, variables):
            variables = super().get_coupled_variables(variables)
            if self.component != "Electrolyte":
                return variables
            tor_dict = {}
            for d in self.options.whole_cell_domains:
                tk = variables[f"{d.split()[0].capitalize()} electrolyte transport efficiency"]
                if d == "positive electrode":
                    x = pb.standard_spatial_vars.x_p
                    tk = variables["Positive electrode porosity"] * pb.FunctionParameter(
                        "Positive electrode pore efficiency", {"Through-cell distance (x_p) [m]": x})
                tor_dict[d] = tk
            variables.update(self._get_standard_transport_efficiency_variables(tor_dict))
            return variables

    class HalfCell(pb.lithium_ion.DFN):
        def set_transport_efficiency_submodels(self):
            super().set_transport_efficiency_submodels()
            self.submodels["electrolyte transport efficiency"] = TierBruggeman(self.param, "Electrolyte", self.options)

    return HalfCell


class _Runner:
    """One built model for (tier shares, total thickness, parameters); re-solved with tier inputs and a C-rate.
    `chem` (1.9): None = LFP as before; else `chemistry.run_constants` of a set that may run."""

    def __init__(self, shares: list[float], L_um: float, vals: dict, nxp: Optional[int] = None, _alt_ok: bool = True,
                 chem: Optional[dict] = None):
        pb = _pybamm()
        self.pb, self.shares, self.L_um, self.vals, self._alt_ok = pb, shares, L_um, vals, _alt_ok
        self.chem = chem
        self.cmax = CMAX if chem is None else float(chem["c_max"])
        self.f_am = F_AM if chem is None else float(chem["f_am"])
        self.N = N = len(shares)
        self.nxp = int(nxp or vals["mesh_x"])
        cuts = list(np.cumsum(shares)[:-1])
        pv = self._params(cuts)
        self.model = _model_class(pb)(options={"working electrode": "positive", "calculate discharge energy": "true"})
        self.solver = pb.IDAKLUSolver(rtol=1e-6, atol=1e-8)
        pts = {"x_n": 10, "x_s": 10, "x_p": self.nxp, "r_n": 10, "r_p": int(vals["mesh_r"])}
        self.sim = pb.Simulation(self.model, parameter_values=pv, var_pts=pts, solver=self.solver)
        t0 = time.perf_counter()
        self.sim.build()
        self.build_time = time.perf_counter() - t0
        self._alt = None

    def _params(self, cuts):
        if self.chem is not None:
            return self._params_set(cuts)
        pb, v, N = self.pb, self.vals, self.N
        pv = pb.ParameterValues("Prada2013")
        xu = pb.ParameterValues("Xu2019")
        pv.update({k: xu[k] for k in ("Exchange-current density for lithium metal electrode [A.m-2]",
                                      "Lithium metal partial molar volume [m3.mol-1]")}, check_already_exists=False)
        shares = self.shares
        pv.update({
            "Electrode height [m]": 0.01, "Electrode width [m]": 0.01,
            "Lower voltage cut-off [V]": float(v["cutoff_V"]), "Upper voltage cut-off [V]": 4.3,
            "Open-circuit voltage at 0% SOC [V]": float(v["cutoff_V"]), "Open-circuit voltage at 100% SOC [V]": 4.2,
            "Separator thickness [m]": v["separator_um"] * 1e-6, "Separator porosity": v["separator_eps"],
            "Separator Bruggeman coefficient (electrolyte)": v["separator_b"],
            "Positive electrode thickness [m]": self.L_um * 1e-6,
            "Positive electrode Bruggeman coefficient (electrode)": v["solid_b"],
            "Positive electrode Bruggeman coefficient (electrolyte)": 1.5,  # unused: replaced by the pore efficiency
            "Positive particle radius [m]": v["particle_radius_nm"] * 1e-9,
            "Positive particle diffusivity [m2.s-1]": v["particle_D"],
            "Positive electrode conductivity [S.m-1]": v["solid_conductivity"],
            "Initial concentration in electrolyte [mol.m-3]": v["c_e0"],
        }, check_already_exists=False)
        if v["electrolyte"] == "Valoen":
            pv.update({"Electrolyte diffusivity [m2.s-1]": xu["Electrolyte diffusivity [m2.s-1]"],
                       "Electrolyte conductivity [S.m-1]": xu["Electrolyte conductivity [S.m-1]"],
                       "Cation transference number": 0.38}, check_already_exists=False)

        def zeta_of(x):  # 0 at the collector, 1 at the separator
            Ln = pb.Parameter("Negative electrode thickness [m]")
            Ls = pb.Parameter("Separator thickness [m]")
            Lp = pb.Parameter("Positive electrode thickness [m]")
            return (Ln + Ls + Lp - x) / Lp

        pv["Positive electrode porosity"] = lambda x, *a: _step(pb, zeta_of(x), "porosity", cuts, N)
        pv["Positive electrode active material volume fraction"] = lambda x, *a: F_AM * (1 - _step(pb, zeta_of(x), "porosity", cuts, N))
        pv["Positive electrode pore efficiency"] = lambda x, *a: _step(pb, zeta_of(x), "pe", cuts, N)

        def current(t):
            C = pb.Parameter("C-rate")
            Lp = pb.Parameter("Positive electrode thickness [m]")
            A = pb.Parameter("Electrode height [m]") * pb.Parameter("Electrode width [m]")
            eps_mean = sum(s * pb.Parameter(f"Tier {k + 1} porosity") for k, s in enumerate(shares))
            return C * F * pb.Parameter("Maximum concentration in positive electrode [mol.m-3]") * A * F_AM * Lp * (1 - eps_mean) / 3600

        pv["Current function [A]"] = current
        new = {f"Tier {k} porosity": "[input]" for k in range(1, N + 1)}
        new.update({f"Tier {k} pe": "[input]" for k in range(1, N + 1)})
        new["C-rate"] = "[input]"
        pv.update(new, check_already_exists=False)
        return pv

    def _params_set(self, cuts):
        """1.9 (E5b): a checked set — its PyBaMM base set (OCP, exchange current), the data file's values over it,
        then everything else as for LFP: the cell, the separator, the chosen electrolyte law (Prada's from the
        Prada2013 set, or Valoen's), the lithium-metal counter electrode (Xu2019), the tiers and the current."""
        pb, v, N, ch = self.pb, self.vals, self.N, self.chem
        pv = pb.ParameterValues(ch["base_set"])
        # the active surface follows the tiers' active fraction (a = 3 ε_AM / R), as for LFP: a base set's own fixed
        # surface-area ratio (Ai2020's) would not
        for k in ("Positive electrode surface area to volume ratio [m-1]",):
            if k in pv.keys():
                del pv[k]
        prada = pb.ParameterValues("Prada2013")
        xu = pb.ParameterValues("Xu2019")
        pv.update({k: xu[k] for k in ("Exchange-current density for lithium metal electrode [A.m-2]",
                                      "Lithium metal partial molar volume [m3.mol-1]")}, check_already_exists=False)
        user = v.get("_user_keys") or ()

        def pick(key, ch_key, scale=1.0):          # the panel's own value when the user edited it, else the set's
            return float(v[key]) * scale if key in user else float(ch[ch_key])

        lo = float(v["cutoff_V"]) if "cutoff_V" in user else float(ch["v_lower"])
        hi = float(ch["v_upper"])
        pv.update({
            "Electrode height [m]": 0.01, "Electrode width [m]": 0.01,
            "Lower voltage cut-off [V]": lo, "Upper voltage cut-off [V]": hi,
            "Open-circuit voltage at 0% SOC [V]": lo, "Open-circuit voltage at 100% SOC [V]": hi,
            "Separator thickness [m]": v["separator_um"] * 1e-6, "Separator porosity": v["separator_eps"],
            "Separator Bruggeman coefficient (electrolyte)": v["separator_b"],
            "Positive electrode thickness [m]": self.L_um * 1e-6,
            "Positive electrode Bruggeman coefficient (electrode)": pick("solid_b", "bruggeman_solid"),
            "Positive electrode Bruggeman coefficient (electrolyte)": 1.5,  # unused: replaced by the pore efficiency
            "Positive particle radius [m]": pick("particle_radius_nm", "particle_radius", 1e-9),
            "Positive particle diffusivity [m2.s-1]": pick("particle_D", "particle_D"),
            "Positive electrode conductivity [S.m-1]": pick("solid_conductivity", "solid_conductivity"),
            "Maximum concentration in positive electrode [mol.m-3]": self.cmax,
            "Initial concentration in positive electrode [mol.m-3]": float(ch["sto_start"]) * self.cmax,
            "Initial concentration in electrolyte [mol.m-3]": v["c_e0"],
        }, check_already_exists=False)
        src = xu if v["electrolyte"] == "Valoen" else prada
        pv.update({"Electrolyte diffusivity [m2.s-1]": src["Electrolyte diffusivity [m2.s-1]"],
                   "Electrolyte conductivity [S.m-1]": src["Electrolyte conductivity [S.m-1]"],
                   "Cation transference number": 0.38 if v["electrolyte"] == "Valoen" else
                   prada["Cation transference number"],
                   "Thermodynamic factor": 1.0}, check_already_exists=False)
        return self._tiers_and_current(pv, cuts)

    def _tiers_and_current(self, pv, cuts):
        """The tiers' porosity, active fraction and pore efficiency through the thickness, and the current at a
        C-rate of the theoretical capacity (the part `_params` and `_params_set` share)."""
        pb, N, shares, f_am = self.pb, self.N, self.shares, self.f_am

        def zeta_of(x):  # 0 at the collector, 1 at the separator
            Ln = pb.Parameter("Negative electrode thickness [m]")
            Ls = pb.Parameter("Separator thickness [m]")
            Lp = pb.Parameter("Positive electrode thickness [m]")
            return (Ln + Ls + Lp - x) / Lp

        pv["Positive electrode porosity"] = lambda x, *a: _step(pb, zeta_of(x), "porosity", cuts, N)
        pv["Positive electrode active material volume fraction"] = lambda x, *a: f_am * (1 - _step(pb, zeta_of(x), "porosity", cuts, N))
        pv["Positive electrode pore efficiency"] = lambda x, *a: _step(pb, zeta_of(x), "pe", cuts, N)

        def current(t):
            C = pb.Parameter("C-rate")
            Lp = pb.Parameter("Positive electrode thickness [m]")
            A = pb.Parameter("Electrode height [m]") * pb.Parameter("Electrode width [m]")
            eps_mean = sum(s * pb.Parameter(f"Tier {k + 1} porosity") for k, s in enumerate(shares))
            return C * F * pb.Parameter("Maximum concentration in positive electrode [mol.m-3]") * A * f_am * Lp * (1 - eps_mean) / 3600

        pv["Current function [A]"] = current
        new = {f"Tier {k} porosity": "[input]" for k in range(1, N + 1)}
        new.update({f"Tier {k} pe": "[input]" for k in range(1, N + 1)})
        new["C-rate"] = "[input]"
        pv.update(new, check_already_exists=False)
        return pv

    def run(self, eps: list[float], B: list[float], C: float) -> dict:
        pb = self.pb
        self._last_eps = [float(e) for e in eps]
        inputs = {f"Tier {k + 1} porosity": float(e) for k, e in enumerate(eps)}
        inputs.update({f"Tier {k + 1} pe": float(b) / float(e) for k, (b, e) in enumerate(zip(B, eps))})
        inputs["C-rate"] = float(C)
        tmax = 3600 * 1.6 / C
        t0 = time.perf_counter()
        sol, err = None, None
        for rt in (None, 1e-5, 1e-4):
            try:
                kw = {} if rt is None else {"solver": pb.IDAKLUSolver(rtol=rt, atol=rt * 1e-2)}
                sol = self.sim.solve(t_eval=[0, tmax], t_interp=np.linspace(0, tmax, 400), inputs=inputs, **kw)
                break
            except Exception as e:  # noqa: BLE001
                err = str(e)[:200]
        em = float(sum(s * e for s, e in zip(self.shares, eps)))
        Qth = F * self.cmax * self.f_am * (1 - em) * self.L_um * 1e-6 / 36000.0  # mAh/cm2
        if sol is None and err and "non-positive at initial conditions" in err:
            return dict(ok=True, dead=True, Q=0.0, E=0.0, Qth=Qth, util=0.0, Vavg=float("nan"), sol=None)
        if sol is None and self._alt_ok:
            if self._alt is None:
                self._alt = _Runner(self.shares, self.L_um, self.vals, nxp=self.nxp + 1, _alt_ok=False, chem=self.chem)
            return self._alt.run(eps, B, C)
        if sol is None:
            return dict(ok=False, err=err, Q=float("nan"), E=float("nan"), Qth=Qth, util=float("nan"), sol=None)
        Q = float(sol["Discharge capacity [A.h]"].entries[-1]) * 1e3 / (AREA * 1e4)
        E = float(sol["Discharge energy [W.h]"].entries[-1]) * 1e3 / (AREA * 1e4)
        return dict(ok=True, dead=False, Q=Q, E=E, Qth=Qth, util=Q / Qth, Vavg=E / Q if Q > 0 else float("nan"),
                    term=sol.termination, t=time.perf_counter() - t0, sol=sol, inputs=inputs)

    def _widths(self, name: str, n: int, length_m: float) -> np.ndarray:
        """Cell widths (m) of a domain's finite volumes (the mesh's edges; uniform when the mesh cannot be read)."""
        try:
            e = np.asarray(self.sim.mesh[name].edges, dtype=float)
            if e.size == n + 1:
                return np.diff(e)
        except Exception:  # noqa: BLE001
            pass
        return np.full(n, length_m / n)

    def profiles(self, sol, frames: int = PROFILE_FRAMES, inputs: Optional[dict] = None) -> dict:
        """v1.3: the electrolyte concentration c_e(z, t) and the local state of charge through the thickness
        over the discharge in `sol` — for the Echem tab's animated profile.

        z is measured from the current collector (0) up to the separator (L) and on through the separator (L … L +
        L_sep); the arrays are bottom first.  Local state of charge = 1 − (lithium gained / lithium the particle could
        still take), R-averaged over the particle: 1 at the start, 0 where the LFP is fully lithiated.  `frames`
        time points, evenly spaced over the discharge (ours).  A discharge that ended within a few of the solve's
        output steps (a high rate on a thick electrode) is solved once more on `frames` points up to its end, with the
        same `inputs`, so the animation has its frames."""
        nt0 = len(np.asarray(sol["Time [s]"].entries))
        if inputs is not None and nt0 < max(3, int(frames) // 2):
            t_end = float(np.asarray(sol["Time [s]"].entries)[-1])
            if t_end > 0:
                try:
                    sol = self.sim.solve(t_eval=[0, t_end], t_interp=np.linspace(0, t_end, int(frames)), inputs=inputs)
                except Exception:  # noqa: BLE001 - keep the coarse solution
                    pass
        ce = np.asarray(sol["Electrolyte concentration [mol.m-3]"].entries, dtype=float)       # (x_s + x_p, t)
        eps = np.asarray(sol["Porosity"].entries, dtype=float)
        sto = np.asarray(sol["R-averaged positive particle stoichiometry"].entries, dtype=float)  # (x_p, t)
        t = np.asarray(sol["Time [s]"].entries, dtype=float)
        V = np.asarray(sol["Voltage [V]"].entries, dtype=float)
        Q = np.asarray(sol["Discharge capacity [A.h]"].entries, dtype=float) * 1e3 / (AREA * 1e4)   # mAh/cm2
        n_p = sto.shape[0]
        n_s = ce.shape[0] - n_p
        Lp = self.L_um
        Ls = float(self.vals["separator_um"])
        w_s = self._widths("separator", n_s, Ls * 1e-6) * 1e6
        w_p = self._widths("positive electrode", n_p, Lp * 1e-6) * 1e6
        # z from the collector: the positive electrode runs separator -> collector in x, so it is reversed
        zp = Lp - (np.cumsum(w_p) - 0.5 * w_p)
        zs = Lp + Ls - (np.cumsum(w_s) - 0.5 * w_s)
        z = np.concatenate([zp[::-1], zs[::-1]])
        w = np.concatenate([w_p[::-1], w_s[::-1]])
        order = np.concatenate([np.arange(n_s, n_s + n_p)[::-1], np.arange(n_s)[::-1]])
        nt = t.size
        ks = np.unique(np.linspace(0, nt - 1, max(2, min(int(frames), nt))).round().astype(int))
        sto0 = sto[:, :1]
        room = np.maximum(1.0 - sto0, 1e-9)
        soc = np.clip(1.0 - (sto - sto0) / room, 0.0, 1.0)[::-1]                 # bottom first
        em = float(sum(s * e for s, e in zip(self.shares, self._last_eps))) if getattr(self, "_last_eps", None) else None
        Qth = F * self.cmax * self.f_am * (1 - em) * Lp * 1e-6 / 36000.0 if em is not None else None
        c0 = float(self.vals["c_e0"])
        salt = (eps[order] * ce[order] * w[:, None]).sum(axis=0)                 # mol m-3 · µm per area
        return dict(t_s=t[ks], z_um=z, width_um=w, region=np.array([0] * n_p + [1] * n_s, dtype=np.int8),
                    c_e=ce[order][:, ks].T, porosity=eps[order][:, 0], soc=soc[:, ks].T, z_soc_um=zp[::-1],
                    voltage=V[ks], capacity_mAh_cm2=Q[ks], utilization=(Q[ks] / Qth) if Qth else None,
                    c_e0=c0, thickness_um=Lp, separator_um=Ls, salt=salt[ks], salt_drift=float(
                        (salt.max() - salt.min()) / salt[0]) if salt[0] > 0 else 0.0, term=str(sol.termination))

    def tier_use(self, sol) -> list[float]:
        """Share of each tier's capacity lithiated by the end of the discharge (mean over the tier's nodes and the
        particle volume; ours)."""
        c = sol["Positive particle concentration [mol.m-3]"].entries  # (r, x, t)
        x = np.asarray(sol["x_p [m]"].entries)[:, 0]  # node centres, separator face -> collector
        nr = c.shape[0]
        w = np.linspace(0.5 / nr, 1 - 0.5 / nr, nr) ** 2
        sto = (c * w[:, None, None]).sum(axis=0) / w.sum() / self.cmax  # (x, t)
        gain = sto[:, -1] - sto[:, 0]
        z = (x.max() - x) / (x.max() - x.min())  # 0 at the collector
        edges = np.concatenate([[0.0], np.cumsum(self.shares)])
        out = []
        for k in range(self.N):
            m = (z >= edges[k] - 1e-9) & (z <= edges[k + 1] + 1e-9) if k == 0 else (z > edges[k]) & (z <= edges[k + 1] + 1e-9)
            out.append(float(gain[m].mean()) if m.any() else float("nan"))
        return out


def theoretical_mAh_cm2(tiers: list[dict], chemistry: Optional[str] = None) -> Optional[float]:
    """1.9 (E5): the model's loading before any solve — Q_th = F c_max f_AM (1 − ε̄) L in mAh cm⁻² (the same
    formula `_Runner.run` uses), for the set `chemistry` (None = LFP); None without tiers or without the set's values.
    No PyBaMM."""
    from . import chemistry as CH
    L = sum(float(t["thickness_um"]) for t in tiers or [])
    if L <= 0:
        return None
    em = sum(float(t["thickness_um"]) * float(t["porosity"]) for t in tiers) / L
    if not chemistry or chemistry == CH.DEFAULT:
        cmax, f_am = CMAX, F_AM
    else:
        rc = CH.run_constants(chemistry)
        if rc["c_max"] is None or rc["f_am"] is None:
            return None
        cmax, f_am = rc["c_max"], rc["f_am"]
    return F * cmax * f_am * (1 - em) * L * 1e-6 / 36000.0


# --------------------------------------------------------------------------- #
def critical_thickness(shares, eps, B, C, vals, hstar_um, cancel=None, target=CRIT_TARGET, iters=7,
                       cache: Optional[dict] = None, chem: Optional[dict] = None) -> tuple[float, str]:
    """Thickness (um) at which utilization falls to `target`, tier shares kept, by bisection on log thickness inside
    [0.4, 2.5] x H*.  Returns (value, flag) with flag '' (inside the bracket), '>' (still above the target at the top)
    or '<' (below the target at the bottom)."""
    def util_at(L):
        if cancel and cancel():
            raise Cancelled()
        r = _Runner(shares, float(L), vals, nxp=min(vals["mesh_x"], 40), chem=chem)
        return r.run(eps, B, C)["util"]

    lo, hi = max(20.0, 0.4 * hstar_um), max(60.0, 2.5 * hstar_um)
    if util_at(hi) >= target:
        return hi, ">"
    if util_at(lo) < target:
        return lo, "<"
    a, b = np.log(lo), np.log(hi)
    for _ in range(iters):
        mid = 0.5 * (a + b)
        if util_at(np.exp(mid)) >= target:
            a = mid
        else:
            b = mid
    return float(np.exp(0.5 * (a + b))), ""


def evaluate(tiers: list[dict], params: Optional[dict] = None, c_rates=DEFAULT_RATES, find_critical: bool = True,
             progress: Optional[Callable[[float, str], None]] = None, cancel: Optional[Callable[[], bool]] = None,
             tier_rate: float = 1.0, profiles: bool = True, chemistry: Optional[str] = None) -> dict:
    """Run the check on `tiers` (from `tiers.tiers_from_design` / `tiers.uniform_tiers`, bottom first).

    ``progress(fraction, text)`` is called between solves; ``cancel()`` returning True raises `Cancelled`.
    v1.3: ``profiles`` adds ``result["profiles"]`` = {C-rate: `_Runner.profiles`} — c_e(z, t) and the local
    state of charge through the thickness for every rate of the curve (from the same solves; no extra solve).
    1.9 (E5b): ``chemistry`` names the parameter set (`battery.chemistry`); None or "LFP" = as before.  A set that may
    not run raises `chemistry.Unrunnable` before PyBaMM is loaded.
    """
    from . import chemistry as CH
    T0 = time.perf_counter()
    name = chemistry or CH.DEFAULT
    CH.require_runnable(name)
    chem = None if name == CH.DEFAULT else CH.run_constants(name)
    vals = P.values(params)
    rvals = vals if chem is None else dict(vals, _user_keys=tuple(params or ()))
    rates = [float(c) for c in c_rates]
    L = sum(t["thickness_um"] for t in tiers)
    shares = [t["thickness_um"] / L for t in tiers]
    eps = [t["porosity"] for t in tiers]
    B = [t["B"] for t in tiers]
    steps = len(rates) + (len(rates) * 9 if find_critical else 0) + 1
    done = [0]

    def tick(text, n=1):
        done[0] += n
        if progress:
            progress(min(1.0, done[0] / steps), text)

    def chk():
        if cancel and cancel():
            raise Cancelled()

    chk()
    if progress:
        progress(0.0, "loading the battery model")
    runner = _Runner(shares, L, rvals, chem=chem)
    t_first = time.perf_counter() - T0
    curve = []
    for C in rates:
        chk()
        o = runner.run(eps, B, C)
        curve.append(o)
        tick(f"{C:g}C discharge")
    chosen = min(rates, key=lambda c: abs(c - tier_rate))
    sol = curve[rates.index(chosen)].get("sol")
    tier_use = runner.tier_use(sol) if sol is not None else [0.0] * len(tiers)
    prof = {}
    if profiles:
        for C, o in zip(rates, curve):
            if o.get("sol") is not None:
                try:
                    runner._last_eps = [float(e) for e in eps]
                    prof[C] = runner.profiles(o["sol"], inputs=o.get("inputs"))
                except Exception as exc:  # noqa: BLE001 - a variable the PyBaMM version names differently
                    prof[C] = {"error": f"{exc.__class__.__name__}: {exc}"}
    Beff = effective_transport(tiers)
    hstar = [float(np.sqrt(vals["d0_panel"] * Beff * 3600 / C) * 1e6) for C in rates]
    crit = None
    if find_critical:
        vals_c, flags = [], []
        for C, h in zip(rates, hstar):
            chk()
            v, fl = critical_thickness(shares, eps, B, C, rvals, h, cancel=cancel, chem=chem)
            vals_c.append(v)
            flags.append(fl)
            tick(f"critical thickness at {C:g}C", 9)
        crit = dict(target=CRIT_TARGET, c_rates=rates, thickness_um=vals_c, flags=flags)
    if progress:
        progress(1.0, "done")
    Qth = curve[0]["Qth"]
    return dict(
        label=P.LABEL,
        chemistry=name,
        c_rates=rates,
        utilization=[o["util"] for o in curve],
        capacity_mAh_cm2=[o["Q"] for o in curve],
        energy_mWh_cm2=[o["E"] for o in curve],
        mean_voltage=[o["Vavg"] for o in curve],
        theoretical_mAh_cm2=Qth,
        thickness_um=L,
        critical=crit,
        hstar_um=hstar,
        tier_use=dict(c_rate=chosen, use=tier_use, thickness_um=[t["thickness_um"] for t in tiers],
                      porosity=eps, B=B),
        runtime_s=time.perf_counter() - T0,
        first_solve_s=t_first,
        transport="per-tier B(x): piecewise-constant electrolyte transport efficiency through the thickness",
        params=P.as_table(vals),
        tiers=[{k: t.get(k) for k in ("index", "thickness_um", "rho", "porosity", "B", "cell_key", "note")} for t in tiers],
        notes=[n for n in (t.get("note") for t in tiers) if n],
        profiles=prof,
    )
