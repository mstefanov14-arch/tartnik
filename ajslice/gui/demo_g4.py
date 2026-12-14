"""
ajslice.gui.demo_g4 — headless screenshot states of v1.1 G4: the preset & ink library, the help viewer,
the print records (Log this print with its confirm step, the Prints tab) and the user guide's pictures.

SYNTHETIC only: the registry each demo uses is a temporary folder next to the screenshot's temporary settings, with
the prints.csv header and made-up TEST rows / inks named so; the models are the repository's synthetic fixtures or
generators.  Nothing here touches the user's app data, registry or models.
"""
from __future__ import annotations

from pathlib import Path

from .demo import FAIL_MODEL, load, pump, settle, slice_now

#: inks.csv's header (the staged registry, 2026-11-02) — the demo rows are TEST rows with made-up values
INKS_HEADER = ("ink_id,lab_name,prep_date,made_by,active_material,composition_wt,conductive_additive,binder,solvent,"
               "solids_loading_wt_pct,dispersant,mixing_protocol,viscosity_mPa_s,viscosity_shear_rate_1_s,"
               "particle_d50_um,notes")
TEST_INKS = ("TEST-INK-1-2026-11-02,TEST ink A (synthetic demo),2026-11-02,demo,TEST,90:5:5,,,,,,,,,,"
             "SYNTHETIC demo row - not a real ink",
             "TEST-INK-2-2026-11-02,TEST ink B (synthetic demo),2026-11-02,demo,TEST,,,,,,,,,,,"
             "SYNTHETIC demo row - not a real ink")


def shot_dir(win) -> Path:
    try:
        return Path(win.prefs.s.fileName()).parent
    except Exception:                                   # pragma: no cover
        import tempfile
        return Path(tempfile.mkdtemp(prefix="ajslice_shot_"))


def synthetic_registry(win, rows: int = 0) -> Path:
    """A temporary registry folder (prints.csv with the exact header, inks.csv with two TEST inks) set in Settings ›
    Records; `rows` TEST prints appended through records.append_print."""
    from .. import records as R
    reg = shot_dir(win) / "registry_SYNTHETIC"
    reg.mkdir(parents=True, exist_ok=True)
    pc = reg / "prints.csv"
    if not pc.exists():
        pc.write_bytes((",".join(R.PRINTS_HEADER) + "\n").encode())
    (reg / "inks.csv").write_text(INKS_HEADER + "\n" + "\n".join(TEST_INKS) + "\n", encoding="utf-8")
    win.records_settings.set_folder(str(reg))
    if rows:
        _test_prints(win, pc, rows)
    return reg


def _export_pad(win, name: str = "TEST_Pad") -> Path:
    """A generated pad exported (its .lsp + pending record) into the screenshot's folder."""
    from ..cli import write_pending_record
    from ..generators import pad_2d
    from ..lisp.emit import emit_lisp
    from ..model import ProcessProfile
    out = shot_dir(win) / "export_SYNTHETIC"
    out.mkdir(parents=True, exist_ok=True)
    prof = ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    plan = pad_2d(0.4, None, prof, layers=8)
    plan.name = name
    lsp = emit_lisp(plan, out).path
    return write_pending_record(plan, prof, [lsp], lsp)


def _test_prints(win, pc: Path, n: int) -> None:
    from .. import records as R
    pend = _export_pad(win)
    days = ["2026-10-29", "2026-10-30", "2026-10-30", "2026-11-01", "2026-11-02"]
    flows = [("40", "16"), ("45", "15"), ("40", "20"), ("38", "16"), ("42", "14")]
    for i in range(n):
        rec = R.load_pending(pend)
        R.apply_sets(rec, {"date": days[i % len(days)], "operator": "TEST", "ink_id": "TEST-INK-1-2026-11-02"
                           if i % 2 == 0 else "TEST-INK-2-2026-11-02", "atomizer": "PA",
                           "sheath_flow_sccm": flows[i % 5][0], "atomizer_flow_sccm": flows[i % 5][1],
                           "standoff_mm": "3", "stage_speed_mm_s": "0.25",
                           "notes": "SYNTHETIC demo row (made-up values)"})
        R.append_print(pc, rec, confirm=lambda _p: True)


def _user_preset(win):
    """The profile (300 at droplet 30 µm, layer 2 µm, critical 40°) saved as a user preset — in the screenshot's
    temporary app data."""
    lib = win.presets
    info = lib.latest("300-mine")
    if info is None:
        info = lib.duplicate(300, {"arc_diameter_um": 30.0, "layer_height_um": 2.0, "critical_angle_deg": 40.0,
                                   "clearance_um": 75.0}, family="300-mine",
                             label="Optomec AJ300, 300 um nozzle — mine (droplet 30, layer 2, critical 40)")
    win._g4_sync_presets()
    return info


def d_presets_diff(win) -> None:
    """Presets & inks: the built-in 300-LFP selected, diffed against a user preset (the app's usual values on preset 300)."""
    info = _user_preset(win)
    sh = win.open_presets()
    sh.refresh(select="300-LFP")
    sh.show_diff(info.id)
    pump(0.3)


def d_presets_user(win) -> None:
    """Presets & inks: the user preset selected — its values tagged yours / preset / assumed."""
    info = _user_preset(win)
    sh = win.open_presets()
    sh.refresh(select=info.id)
    pump(0.3)


def d_presets_inks(win) -> None:
    """Presets & inks › Inks (v1.1 fix round 2: one table): two TEST inks — A with made-up TEST values, B [MISSING];
    the synthetic registry's inks.csv ids are suggested in the ink_id cell."""
    synthetic_registry(win)
    win.inks.set_values("TEST-INK-1-2026-11-02", {"dried_density_g_cm3": 2.0, "solids_fraction": 0.5})
    if win.inks.row_index("TEST-INK-2-2026-11-02") is None:
        win.inks.add_row("TEST-INK-2-2026-11-02", name="TEST ink B (synthetic demo)")
    win.select_ink("TEST-INK-1-2026-11-02")
    sh = win.open_presets("inks")
    sh.refresh_inks()
    pump(0.3)


def d_presets_ink_form(win) -> None:
    """Presets & inks › Inks: the record form of a copy of the built-in 300-LFP ink — its class, its preset, and
    its fields in three groups (needed to slice / has a default — changes the output / used by the models only)."""
    sh = win.open_presets("inks")
    sh.refresh_inks()
    sh.select_builtin("300-LFP")
    sh.copy_ink_record("300-LFP")
    pump(0.3)


def d_help(win) -> None:
    """The help viewer at "7. Presets and inks" (its own window; the shot is that window)."""
    v = win.open_help("presets")
    v.resize(win.size())
    pump(0.5)
    v.open_at("presets")
    pump(0.3)
    win.grab = v.grab                                   # the screenshot is the help window itself


def _log_form(win, check: bool):
    synthetic_registry(win)
    pend = _export_pad(win)
    win.select_ink("TEST-INK-1-2026-11-02")
    sh = win.open_log(str(pend))
    f = sh.fields
    for k, v in (("date", "2026-11-02"), ("operator", "TEST"), ("area", "battery-printing"), ("atomizer", "PA"),
                 ("sheath_flow_sccm", "40"), ("atomizer_flow_sccm", "16"), ("standoff_mm", "3"),
                 ("stage_speed_mm_s", "0.25")):
        w = f[k]
        w.setCurrentText(v) if hasattr(w, "setCurrentText") else w.setText(v)
    sh.note.setText("SYNTHETIC demo (made-up values)")
    sh.n_bands.setValue(2)
    sh.add_band_rows()
    for r, res in ((0, "pass"), (1, "fail")):
        sh.outcome_tbl.cellWidget(r, 1).setCurrentText(res)
    sh.outcome_note.setText("TEST: top band overspray")
    pump(0.2)
    if check:
        sh.check_clicked()
    pump(0.3)
    return sh


def d_log_form(win) -> None:
    """Log this print: the form from a synthetic export's pending record — the flows typed, the focusing ratio shown
    (computed), the outcome per layer band; everything not typed stays empty."""
    _log_form(win, check=False)


def d_log_confirm(win) -> None:
    """Log this print at its confirm step: the exact row that will be appended (empty fields "(empty)")."""
    _log_form(win, check=True)


def d_prints_tab(win) -> None:
    """The Prints tab: five TEST prints in the synthetic registry, newest first, FR computed."""
    synthetic_registry(win, rows=5)
    win.open_prints()
    pump(0.3)


# --------------------------------------------------------------------------- #
# the user guide's pictures (docs/user_guide/)
# --------------------------------------------------------------------------- #
def d_guide_quick_start(win) -> None:
    """Quick start: the tilted cylinder sliced — its verdict, the layer panel, the strip."""
    load(win, FAIL_MODEL)
    slice_now(win)
    settle(win)


def d_guide_batch(win) -> None:
    """The Batch sheet with two synthetic models listed (not run)."""
    from .demo import OK_MODEL, TALL_MODEL
    sh = win.open_batch()
    sh.add_paths([str(OK_MODEL), str(TALL_MODEL)])
    pump(0.3)


def d_guide_records(win) -> None:
    _log_form(win, check=True)


G4_DEMOS = {"presets_diff": d_presets_diff, "presets_user": d_presets_user, "presets_inks": d_presets_inks,
            "presets_ink_form": d_presets_ink_form,
            "help": d_help, "log_form": d_log_form, "log_confirm": d_log_confirm, "prints_tab": d_prints_tab,
            "guide_quick_start": d_guide_quick_start, "guide_batch": d_guide_batch, "guide_records": d_guide_records}

__all__ = ["G4_DEMOS", "synthetic_registry", "shot_dir"]
