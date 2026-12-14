"""
v1.0 (builder B1): the parametric additions in the Structure card (docs/PLAN_v1.0.md §3 C, D, G6).

* pad: the spiral pitch "Auto (dense)" / "Group style · 100 µm" / a value, and the coverage chip;
* wavy wall: Trim at the circle (on);
* coupon: the v1.0 pad-pitch row (a field when calibration has it; the map is calibration's own PNG);
* joint coupon: builder B4's `ajslice.joint_coupon` (fields, sheet, map, fit) — hidden behind a clear message when absent.

Builder B2's / B4's core keywords are not merged yet: the "this build has it" paths are tested with monkeypatched
generators that take the frozen keywords, the "not in this build" paths with the code as it is.
"""
from __future__ import annotations

import csv
import io
import json
import sys
import types

import pytest

pytest.importorskip("PySide6")

from shapely.geometry import Polygon, box  # noqa: E402

from ajslice import calibration as CAL  # noqa: E402
from ajslice import generators as GEN  # noqa: E402
from ajslice.generators import pad_2d, pillar_grid, wavy_wall  # noqa: E402
from ajslice.gui import param_panel as PP  # noqa: E402
from ajslice.preview import coverage as COV  # noqa: E402
from ajslice.rules.constraints import run_all_checks  # noqa: E402
from ajslice.ui import _helpers as H  # noqa: E402

from .test_gui_app import pump, qapp, settle, wait, win  # noqa: E402,F401

#: work-package (2026-11-14; brief work-package, T-d, maintainer "Keep the plan" recorded date): one window for this module, reset
#: between tests, and the app's slices shared (test_gui_app.win, ajslice/tests/test_v17_t4.py)
SHARED_WINDOW = True
#: a window of its own: the fixture replaces ajslice.joint_coupon before the window is made
OWN_WINDOW = {"test_joint_coupon_generates_with_sheet_map_and_fit": "fake_joint is in place before the window"}


def generate(win, kind: str) -> None:
    win.set_source("param")
    win.struct_card.kind.set_current(kind, emit=True)
    pump(0.02)
    win.generate()
    settle(win)


# --------------------------------------------------------------------------- #
# the pad pitch
# --------------------------------------------------------------------------- #
def test_pad_pitch_modes_follow_this_build(win):
    card = win.struct_card
    modes = PP.pad_pitch_modes()
    assert modes["group"] and modes["value"]
    assert modes["auto"] == PP.generator_takes(pad_2d, "pitch")
    model = card.pitch_mode.model()
    item = model.item(card.pitch_mode.findData("auto"))
    assert item.isEnabled() == modes["auto"]
    if not modes["auto"]:
        assert "not in this build" in item.toolTip()
        assert card.pitch_mode.current() == "group"
    assert not card.pad_pitch.isEnabled()                        # the value field only in "Value"
    card.pitch_mode.set_current("value", emit=True)
    assert card.pad_pitch.isEnabled()
    card.pad_pitch.setText("60")
    card.pad_pitch.textEdited.emit("60")
    generate(win, "pad")
    ref = pad_2d(4.0, 1, win.settings.state().prof, pitch_mm=0.06, name="Pad_2D_4mm_x1")
    ref.cal_box_mm = None
    run_all_checks(ref)
    assert H.plan_to_json(win.ps.plan) == H.plan_to_json(ref)


@pytest.fixture
def v10_pad(monkeypatch):
    """A pad_2d with v1.0's frozen keyword `pitch` ("auto" | "group" | mm) — records what the app asked for."""
    calls = []
    real = GEN.pad_2d

    def pad(diameter_mm, passes, profile, pitch="group", step_deg=3.0, name=None, outline=True, pitch_mm=None):
        calls.append(pitch if pitch_mm is None else pitch_mm)
        pm = {"auto": 0.048, "group": 0.100}.get(pitch, pitch) if pitch_mm is None else pitch_mm
        return real(diameter_mm, passes, profile, pitch_mm=float(pm), step_deg=step_deg, name=name, outline=outline)
    monkeypatch.setattr(GEN, "pad_2d", pad)
    return calls


@pytest.fixture
def v10_cov(monkeypatch):
    def fake(plan, k, *, design=None):
        return COV.LayerCoverage(k=k, design=box(0, 0, 1, 1), deposited=box(0, 0, 1, 1), gaps=Polygon(),
                                 spill=Polygon(), overlap=Polygon(), coverage=1.0, largest_gap_um=0.0, gap_area_um2=0.0)
    monkeypatch.setattr(COV, "layer_coverage", fake)


def test_pad_auto_is_the_default_when_core_has_it(v10_pad, v10_cov, win):
    card = win.struct_card
    assert card.pitch_mode.current() == "auto"                  # the app follows the CLI default (dense)
    generate(win, "pad")
    assert v10_pad[-1] == "auto"
    assert card.pad_cov.isVisible() and card.pad_cov.text() == "Coverage 100.0% · no gaps"
    assert card.pad_cov.property("status") == "ok"
    card.pitch_mode.set_current("group", emit=True)
    assert not card.pad_cov.isVisible()                          # a chip of another pitch never stays
    generate(win, "pad")
    assert v10_pad[-1] == "group"


def test_pad_coverage_chip_says_when_there_is_no_coverage_model(monkeypatch, win):
    def nie(*a, **k):
        raise NotImplementedError("builder B2 implements preview.coverage")
    monkeypatch.setattr(COV, "layer_coverage", nie)
    win.set_source("param")
    win.struct_card.pitch_mode.set_current("group", emit=True)    # no auto-pitch prefix: the chip's own words
    generate(win, "pad")
    assert win.struct_card.pad_cov.text() == "Coverage not available in this build"
    assert win.struct_card.pad_cov.property("status") == "info"


# --------------------------------------------------------------------------- #
# wavy trim
# --------------------------------------------------------------------------- #
def test_wavy_trim_waits_for_core(win):
    cb = win.struct_card.wavy_trim
    assert cb.isChecked()
    assert cb.isEnabled() == PP.wavy_trim_available()
    if not cb.isEnabled():
        assert "not in this build" in cb.toolTip()


def test_wavy_trim_reaches_the_generator(monkeypatch, win):
    calls = []
    real = GEN.wavy_wall

    def wavy(diameter_mm, passes, profile, y_spacing_mm=0.175, x_step_mm=0.100, name=None, outline=True, trim=False):
        calls.append(trim)
        return real(diameter_mm, passes, profile, y_spacing_mm=y_spacing_mm, x_step_mm=x_step_mm, name=name,
                    outline=outline)
    monkeypatch.setattr(GEN, "wavy_wall", wavy)
    generate(win, "wavy")
    assert calls[-1] is True                                     # Trim at the circle: on
    win.struct_card.wavy_trim.setChecked(False)
    generate(win, "wavy")
    assert calls[-1] is False


# --------------------------------------------------------------------------- #
# the coupon's pitch row
# --------------------------------------------------------------------------- #
def test_coupon_pitch_row(win):
    """Coupon v1.0 (builder B2): the pad PITCH row Q (`pitch_um`) — a field with calibration's defaults, passed to
    `calibration.coupon`, its features and sheet rows in the coupon's files (the map is calibration's own PNG)."""
    key = PP.coupon_pitch_key()
    if key is None:
        pytest.skip("coupon v1.0 (the pitch row) is not in this build")
    card = win.struct_card
    assert key == "pitch_um" and card.cp_pitches is not None
    assert card.cp_pitches.text() == ", ".join(f"{v:g}" for v in CAL.DEFAULTS["pitch_um"])
    win.set_source("param")
    card.kind.set_current("coupon", emit=True)
    card.cp_pitches.setText("40, 60, 100")
    card.cp_pitches.textEdited.emit("40, 60, 100")
    generate(win, "coupon")
    prof = win.settings.state().prof
    plan, feats = CAL.coupon(prof, name="Calibration_Coupon", pitch_um=(40.0, 60.0, 100.0))
    run_all_checks(plan)
    assert H.plan_to_json(win.ps.plan) == H.plan_to_json(plan)
    q = sorted({f.id for f in feats if str(f.id).startswith("Q")})
    assert q and all(any(f"Q{v}" in fid for fid in q) for v in (40, 60, 100))
    assert win.struct_card.coupon["csv"] == CAL.sheet_csv(feats)
    assert ",dense," in win.struct_card.coupon["csv"]


def test_real_pad_chip_names_the_auto_pitch(win):
    if not PP.pad_pitch_modes()["auto"]:
        pytest.skip("dense pads (pitch auto) are not in this build")
    card = win.struct_card
    assert card.pitch_mode.current() == "auto"                   # the app's default = the CLI's
    generate(win, "pad")
    info = win.ps.plan.pad_pitch_info
    # v1.3 fix round (2026-11-07), pinned wording changed: the chip is one line at the card's width ("Pitch 46.8 µm ·
    # 100.0% covered"; the whole sentence is its tooltip). Was: .startswith(f"Auto pitch {…} µm · Coverage ")
    assert card.pad_cov.text().startswith(f"Pitch {info['pitch_mm'] * 1000:,.1f} µm · ")
    assert "Coverage " in card.pad_cov.toolTip()
    lc = COV.layer_coverage(win.ps.plan, 0)
    assert f"{lc.coverage:.1%}" in card.pad_cov.text()
    assert "auto pitch" in card.pad_cov.toolTip()
    card.pitch_mode.set_current("group", emit=True)
    generate(win, "pad")
    assert "largest gap" in card.pad_cov.text() and card.pad_cov.property("status") == "warn"


# --------------------------------------------------------------------------- #
# the joint coupon
# --------------------------------------------------------------------------- #
def test_joint_coupon_hidden_with_a_clear_message_when_absent(win):
    if PP.joint_module() is not None:
        pytest.skip("builder B4's joint coupon is merged")
    win.set_source("param")
    win.struct_card.kind.set_current("joint", emit=True)
    pump(0.05)
    card = win.struct_card
    assert card.joint_missing.isVisible() and "not in this build" in card.joint_missing._text.text()
    assert not card.jc_angles.isEnabled() and not card.coupon_box.isVisible()
    bar = win.inspector.action
    assert not bar.primary.isEnabled() and "not in this build" in bar.primary.toolTip()


@pytest.fixture
def fake_joint(monkeypatch):
    """A stand-in for builder B4's `ajslice.joint_coupon` (the frozen API: joint_coupon, joint_sheet_csv,
    joint_map_png, fit_joint) — a small real plan so the workspace and the checks run."""
    mod = types.ModuleType("ajslice.joint_coupon")
    calls = {}

    def joint_coupon(profile, *, angles_deg=(55, 60, 70, 80), gaps_um=(40, 60, 80, 100, 120), struts=(1, 2, 3),
                     name="Joint_Coupon"):
        calls["args"] = (tuple(angles_deg), tuple(gaps_um), tuple(struts))
        plan = pillar_grid(profile, 10, 0.5, 2, col_angles_deg=[float(a) for a in angles_deg], name=name)
        feats = [dict(feature_id=f"G{int(g)}", group="gap", design=g) for g in gaps_um]
        return plan, feats

    def joint_sheet_csv(feats):
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=["feature_id", "group", "design", "measure", "measured"],
                           lineterminator="\n")
        w.writeheader()
        for f in feats:
            w.writerow(dict(f, measure="open", measured=""))
        return buf.getvalue()

    def joint_map_png(plan, feats):
        from PySide6.QtCore import QBuffer, QByteArray, QIODevice
        from PySide6.QtGui import QImage
        img = QImage(40, 20, QImage.Format.Format_RGB32)
        img.fill(0x202020)
        ba = QByteArray()
        b = QBuffer(ba)
        b.open(QIODevice.OpenModeFlag.WriteOnly)
        img.save(b, "PNG")
        return bytes(ba.data())

    def fit_joint(rows):
        rows = list(csv.DictReader(io.StringIO(rows))) if isinstance(rows, str) else list(rows)
        open_gaps = [float(r["design"]) for r in rows if str(r.get("measured")).lower() == "yes"]
        return {"joint_min_gap_um": min(open_gaps) if open_gaps else None, "joint_max_span_um": 400.0}
    mod.joint_coupon, mod.joint_sheet_csv, mod.joint_map_png, mod.fit_joint = (joint_coupon, joint_sheet_csv,
                                                                               joint_map_png, fit_joint)
    monkeypatch.setitem(sys.modules, "ajslice.joint_coupon", mod)
    return calls


def test_joint_coupon_generates_with_sheet_map_and_fit(fake_joint, win, tmp_path):
    card = win.struct_card
    win.set_source("param")
    card.kind.set_current("joint", emit=True)
    pump(0.05)
    assert not card.joint_missing.isVisible() and card.jc_angles.isEnabled()
    assert card.jc_gaps.text() == "40, 60, 80, 100, 120"
    generate(win, "joint")
    assert fake_joint["args"] == ((55.0, 60.0, 70.0, 80.0), (40.0, 60.0, 80.0, 100.0, 120.0), (1, 2, 3))
    assert win.ps.plan.name == "Joint_Coupon" and win.ps.struct_kind == "joint"
    assert win.inspector.verdict.info_banner.isVisible()          # "The coupon is meant to fail in places."
    assert "joint coupon" in win.inspector.verdict.info_banner.toolTip()
    assert card.coupon_box.isVisible() and card.b_sheet.isEnabled() and card.b_map.isEnabled()
    card.b_sheet.click()
    assert win.dialogs.saved[-1].name == "Joint_Coupon_measurements.csv"
    card.b_map.click()
    assert win.dialogs.saved[-1].read_bytes()[:4] == b"\x89PNG"
    filled = card.coupon["csv"].replace("open,\n", "open,yes\n", 3)
    sheet = tmp_path / "filled.csv"
    sheet.write_text(filled)
    win.dialogs.opens.append(str(sheet))
    card.b_load.click()
    assert card.fit_sec.expanded() and card.b_fit.isEnabled()
    card.b_fit.click()
    lines, table, pid = card.fit_result()
    assert any("joint min gap: 40 µm" in ln for ln in lines)
    t = json.loads(table)
    assert t["presets"][pid]["joint_min_gap_um"] == 40.0 and t["presets"][pid]["joint_max_span_um"] == 400.0
    card.b_preset.click()
    assert win.dialogs.saved[-1].name == "my_nozzles.json"
    # back to the calibration coupon: the joint coupon's files never stay on its page
    card.kind.set_current("coupon", emit=True)
    assert card.coupon is None and not card.b_sheet.isEnabled()


# --------------------------------------------------------------------------- #
# v1.0 fix round (blind QA m2, p1)
# --------------------------------------------------------------------------- #
def test_joint_coupon_is_built_on_300_lfp_with_the_clis_layout_and_tongue(win, monkeypatch):
    """QA m2: like `gen joint-coupon` — 300-LFP by default (said on the page), Layout sweep / grid and Tongue layers
    reach the generator; each layout's print time is shown (ours)."""
    jc = PP.joint_module()
    if jc is None:
        pytest.skip("builder B4's joint coupon is not in this build")
    seen = []
    real = jc.joint_coupon

    def spy(profile, **kw):
        seen.append((str(profile.nozzle_um), dict(kw)))
        return real(profile, **dict(kw, layout="sweep"))           # the grid's real build is the estimate's job
    win.set_source("param")
    # v1.1 A2 (one active profile): the page is built on the HEADER's preset — 300-LFP is set there explicitly
    win.settings.set_nozzle("300-LFP")
    card = win.struct_card
    card.kind.set_current("joint", emit=True)
    pump(0.05)
    assert card.jc_preset.currentData() == "300-LFP"
    assert "300-LFP" in card.jc_note.text() and "header" in card.jc_note.text()
    assert card.jc_layout.currentData() == "sweep" and int(card.jc_tongue.value()) == jc.TONGUE_LAYERS
    est = card.joint_estimate_now()
    assert est.get("sweep", "").endswith("min") and est.get("grid", "").endswith("h"), est
    assert card.jc_time.isVisible() and est["sweep"] in card.jc_time.text() and "(est.)" in card.jc_time.text()  # v1.2 (item 8, 2026-11-05): was (ours)
    monkeypatch.setattr(jc, "joint_coupon", spy)
    card.jc_layout.setCurrentIndex(card.jc_layout.findData("grid"))
    card.jc_tongue.setValue(6)
    win.generate()
    settle(win)
    assert seen and seen[-1][0] == "300-LFP"
    assert seen[-1][1]["layout"] == "grid" and seen[-1][1]["tongue_layers"] == 6
    assert str(win.ps.plan.profile.nozzle_um) == "300-LFP" and win.ps.coupon["preset"] == "300-LFP"
    # the header's preset → the header's own profile (what you typed)
    hdr = str(win.settings.state().prof.nozzle_um)
    card.jc_preset.setCurrentIndex(card.jc_preset.findData(hdr))
    assert "values in the header" in card.jc_note.text()
    win.generate()
    settle(win)
    assert seen[-1][0] == hdr


def test_coupon_pitch_row_tooltip_says_largest(win):
    card = win.struct_card
    if card.cp_pitches is None:
        pytest.skip("no coupon pitch row in this build")
    assert "largest" in card.cp_pitches.toolTip() and "smallest" not in card.cp_pitches.toolTip()
