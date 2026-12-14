"""
1.9 rows E5 and E5b — the Echem tab's inputs and the battery check's parameter sets per chemistry.

* typed C-rates reach the run (the one place the tab hands a run its inputs, `EchemPage.run_inputs`) and the H* lines;
* the project and undo keep the tab's edits; the wall-porosity edit refreshes the map, the cell, the math and the tiers;
* the ink record names the set; an unchecked set is refused with its plain line, before PyBaMM loads;
* the LFP set gives the base's results on one design (numbers recorded from the base, `4d1b871`, with the pinned PyBaMM);
* every value of the parameter file carries a citation key that `docs/reference/echem-parameters.md` lists.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from ajslice.battery import chemistry as CH

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "reference" / "echem-parameters.md"
LFP_LABEL = ("Optomec AJ300, 300 um nozzle — LFP (typical ink; critical angle 55 deg [ASSUMED], gaps / widths borrowed "
             "from NMC)")


# --------------------------------------------------------------------------- #
# the data file and its document
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
def test_every_value_in_the_file_has_a_citation_key_the_document_lists():
    keys = CH.doc_keys(DOC.read_text(encoding="utf-8"))
    assert {"Prada2013", "Chen2020", "Ai2020", "Ramadass2004", "Xu2019", "Valoen2005"} <= keys
    for name in CH.names():
        for key, row in CH.iter_rows(name):
            assert key in CH.ROWS, (name, key)
            assert row.get("cite") in keys, (name, key, row.get("cite"))
            assert not row.get("via") or row["via"] in keys, (name, key, row.get("via"))
            if row.get("value") is not None:
                assert row.get("where"), (name, key)
    assert CH.citation_keys() <= keys
    # every DOI the document's key table gives is written once, and each set's rows are the same keys
    assert len(set(re.findall(r"10\.\d{4,5}/[^\s|`)]+", DOC.read_text(encoding="utf-8")))) >= 8
    assert len({tuple(r["key"] for r in s["rows"]) for s in CH.sets().values()}) == 1


@pytest.mark.tier0
def test_only_the_built_in_set_runs_until_the_maintainer_checks_one():
    s = CH.sets()
    assert s["LFP"]["builtin"] and not s["LFP"]["checked"]
    for name in ("NMC811", "LCO"):
        assert not s[name]["builtin"] and not s[name]["checked"]
        ok, line = CH.status(name)
        assert not ok and line == f"{name}: {CH.REFUSED}" and len(line) <= 100
        assert not CH.runnable(name)
    ok, line = CH.status("LFP")
    assert ok and "sources await your check" in line and len(line) <= 100


@pytest.mark.tier0
def test_lfp_rows_equal_the_values_the_check_runs_with():
    from ajslice.battery import model as BM
    from ajslice.battery import params as BP
    v = {k: CH.value("LFP", k) for k in CH.ROWS}
    d = BP.values()
    assert v["c_max"] == BM.CMAX and v["porosity_ref"] == BM.EPS0 and v["active_ref"] == BM.EAM0
    assert v["particle_radius"] * 1e9 == pytest.approx(d["particle_radius_nm"], rel=1e-12)
    assert (v["particle_D"], v["solid_conductivity"], v["bruggeman_solid"], v["v_lower"]) == \
        (d["particle_D"], d["solid_conductivity"], d["solid_b"], d["cutoff_V"])
    src = (ROOT / "ajslice" / "battery" / "model.py").read_text(encoding="utf-8")
    assert f'"Upper voltage cut-off [V]": {v["v_upper"]:g},' in src
    pytest.importorskip("pybamm")
    from pybamm.input.parameters.lithium_ion import Prada2013 as PM
    pv = PM.get_parameter_values()
    assert pv["Maximum concentration in positive electrode [mol.m-3]"] == v["c_max"]
    assert pv["Positive electrode porosity"] == v["porosity_ref"]
    assert pv["Positive electrode active material volume fraction"] == v["active_ref"]
    assert pv["Positive particle radius [m]"] == v["particle_radius"]
    assert pv["Positive particle diffusivity [m2.s-1]"] == v["particle_D"]
    assert pv["Positive electrode conductivity [S.m-1]"] == v["solid_conductivity"]
    assert pv["Positive electrode charge transfer coefficient"] == v["alpha_ct"]
    assert pv["Initial concentration in positive electrode [mol.m-3]"] == pytest.approx(v["sto_start"] * v["c_max"])
    assert pv["Positive electrode OCP [V]"].__name__ == CH.rows("LFP")["ocp"]["function"]


@pytest.mark.tier0
def test_the_ink_record_names_the_set():
    assert CH.from_text(LFP_LABEL) == "LFP"                     # LFP named first, NMC only later in the label
    assert CH.from_text("my NMC811 ink") == "NMC811" and CH.from_text("NCM-811 slurry") == "NMC811"
    assert CH.from_text("NMC, measured on a coupon") == CH.NMC_UNNAMED
    assert CH.from_text("LiCoO2 slurry") == "LCO" and CH.from_text("Optomec AJ300, 300 um nozzle") is None
    assert CH.resolve(CH.AUTO, "", "Optomec AJ300") == ("LFP", "none named")
    assert CH.resolve(CH.AUTO, "300-NMC") == (None, "unnamed NMC")
    assert CH.resolve("LCO", LFP_LABEL) == ("LCO", "picked")
    ok, line = CH.status(None, "unnamed NMC")
    assert not ok and "pick a set" in line
    from ajslice import inks as I
    recs = {r.ink_id: r for r in I.builtin_records()}
    entry = I.packaged_presets()
    got = {pid: CH.resolve(CH.AUTO, *CH.texts_of_record(r, entry[pid].get("label", "")))[0] for pid, r in recs.items()}
    assert got["300-LFP"] == "LFP" and got["300"] == "LFP" and ("300-NMC" not in got or got["300-NMC"] is None)


@pytest.mark.tier0
def test_an_unchecked_set_is_refused_before_pybamm_loads():
    from ajslice.battery import model as BM
    from ajslice.battery import tiers as BT
    from ajslice.battery import worker as BW
    t = BT.uniform_tiers(100.0, 0.4, n=2)
    for name in ("NMC811", "LCO"):
        with pytest.raises(CH.Unrunnable, match="awaiting your check"):
            BM.evaluate(t, {}, c_rates=(1.0,), find_critical=False, chemistry=name)
        with pytest.raises(CH.Unrunnable, match="awaiting your check"):
            BW.start(t, {}, c_rates=(1.0,), find_critical=False, chemistry=name)
    assert BM.theoretical_mAh_cm2(t) == pytest.approx(BM.F * BM.CMAX * BM.F_AM * 0.6 * 100e-6 / 36000.0)


# --------------------------------------------------------------------------- #
# the LFP set gives the base's results
# --------------------------------------------------------------------------- #
#: the base (`4d1b871`, PyBaMM 26.10.1.1): a two-tier slab 200 µm at porosity 0.4, mesh 30 / 10, the six default rates
BASE_SLAB = {"utilization": [0.994547929591965, 0.9935520647166315, 0.9904433002273405, 0.9852698042687142,
                             0.9748144476599637, 0.8603701582028324],
             "capacity_mAh_cm2": [4.753074142105831, 4.748314774108432, 4.7334575835515045, 4.70873277227436,
                                  4.658765260739813, 4.1118210896795615],
             "theoretical_mAh_cm2": 4.779130296974107}


def test_the_lfp_set_gives_the_base_results():
    pytest.importorskip("pybamm")
    from ajslice.battery import model as BM
    from ajslice.battery import tiers as BT
    t = BT.uniform_tiers(200.0, 0.4, n=2)
    a = BM.evaluate(t, {"mesh_x": 30, "mesh_r": 10}, c_rates=BM.DEFAULT_RATES, find_critical=False, profiles=False,
                    chemistry="LFP")
    b = BM.evaluate(t, {"mesh_x": 30, "mesh_r": 10}, c_rates=BM.DEFAULT_RATES, find_critical=False, profiles=False)
    assert a["chemistry"] == b["chemistry"] == "LFP"
    for k, ref in BASE_SLAB.items():
        assert a[k] == b[k]
        assert a[k] == pytest.approx(ref, rel=1e-6), k
    assert BM.theoretical_mAh_cm2(t) == pytest.approx(BASE_SLAB["theoretical_mAh_cm2"], rel=1e-12)


# --------------------------------------------------------------------------- #
# the page
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def lfp():
    from ajslice.model import ProcessProfile
    return ProcessProfile.from_nozzle("300-LFP")


@pytest.fixture(scope="module")
def node_plan(lfp):
    from ajslice import lattice as L
    return L.lattice("truss", lfp, cell_um=200.0, nx=2, ny=2, nz=1, cell="node", cell_shape="square")


@pytest.fixture
def page(app, node_plan, lfp):
    from ajslice.gui.echem_page import EchemPage
    p = EchemPage(gl=False)
    p.resize(1300, 1400)
    p.set_design(node_plan, lfp)
    p.refresh()
    assert p.wait_idle(120)
    yield p
    p.shutdown()


class _FakeJob:
    running = False


def _type(widget, text: str) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    widget.setFocus()
    widget.selectAll()
    QTest.keyClicks(widget, text)
    QTest.keyClick(widget, Qt.Key.Key_Return)


def test_typed_rates_reach_the_run(page, monkeypatch):
    from ajslice.gui import battery_panel as BPN
    from ajslice.gui import echem_page as EP
    assert page.state()["c_rates"] == EP.DEFAULT_RATES and page.state()["battery_ready"]
    _type(page.rates, "0.5, 2C, C/4")
    assert page.state()["c_rates"] == (0.25, 0.5, 2.0)
    assert {"hstar_C/4", "hstar_C/2", "hstar_2C"} <= set(page.state()["math"])
    assert not any(k in page.state()["math"] for k in ("hstar_C/10", "hstar_5C"))
    _type(page.rates, "0, x")                                   # refused: the field turns red, the rates stand
    assert page.rates.property("invalid") == "true" and page.state()["c_rates"] == (0.25, 0.5, 2.0)
    got = {}

    def fake_start(tiers, params=None, **kw):
        got.update(kw, params=params, tiers=tiers)
        return _FakeJob()

    monkeypatch.setattr(BPN.BW, "start", fake_start)
    page.battery.btn.click()
    assert got["c_rates"] == (0.25, 0.5, 2.0) and got["chemistry"] == "LFP" and got["tiers"] == page.battery.tiers
    assert page.run_inputs()["c_rates"] == got["c_rates"]


def test_the_page_refuses_an_unchecked_set(page, monkeypatch):
    from ajslice.gui import battery_panel as BPN
    from ajslice.gui import echem_page as EP
    calls = []
    monkeypatch.setattr(BPN.BW, "start", lambda *a, **k: calls.append(k) or _FakeJob())
    page.set_ink({"name": "my ink"}, ["my NMC811 ink"])
    st = page.state()
    assert st["chemistry"] == "NMC811" and st["params_line"] == f"NMC811: {CH.REFUSED}"
    assert not page.battery.btn.isEnabled() and page.battery.status.text() == EP.BLOCKED     # not the line twice
    page.battery._toggle()
    assert calls == []
    page.material.setCurrentIndex(page.material.findData("LFP"))      # the user picks LFP: it runs as before
    assert page.state()["chemistry"] == "LFP" and page.battery.btn.isEnabled()
    page.battery.btn.click()
    assert calls and calls[-1]["chemistry"] == "LFP"
    page.material.setCurrentIndex(page.material.findData(CH.AUTO))
    page.set_ink({}, [])
    assert page.state()["chemistry"] == "LFP" and page.run_inputs()["how"] == "ink"   # the preset's label: LFP


def test_the_wall_porosity_edit_refreshes(page):
    from PySide6.QtCore import Qt
    from ajslice.gui import echem_page as EP
    eps0, tiers0 = page.cut["eps"], [t["porosity"] for t in page.battery.tiers]
    page.battery.result = {"c_rates": [1.0]}                     # a result on screen: it becomes "earlier"
    _type(page.eps_wall, "0.4")
    assert page.wait_idle(120)
    assert page.info["eps_wall"] == pytest.approx(0.4) and page.cut["eps_wall"] == pytest.approx(0.4)
    assert page.cut["eps"] > eps0 and all(a > b for a, b in zip([t["porosity"] for t in page.battery.tiers], tiers0))
    assert page.run_inputs()["params"]["eps_wall"] == pytest.approx(0.4)
    assert page.battery.status.text() == EP.STALE
    # the parameter table's row is the same value, and an edit there moves the header's field
    row = next(i for i in range(page.battery.ptable.rowCount())
               if page.battery.ptable.item(i, 1).data(Qt.ItemDataRole.UserRole) == "eps_wall")
    assert float(page.battery.ptable.item(row, 1).text()) == pytest.approx(0.4)
    page.battery.ptable.item(row, 1).setText("0.2")
    assert page.wait_idle(120)
    assert page.eps_wall.value() == pytest.approx(0.2) and page.info["eps_wall"] == pytest.approx(0.2)


def test_the_lines_say_the_law_the_set_and_the_loading(page):
    from ajslice.battery import model as BM
    from ajslice.gui import echem_page as EP
    for w in (page.params_line, page.electrolyte_line, page.loading_line):
        assert 0 < len(w.text()) <= 100 and "[" not in w.text(), w.text()
    assert "Prada 2013" in page.electrolyte_line.text() and "Valøen 2005" in page.electrolyte_line.text()
    assert "doi 10.1149/1.1872737" in page.electrolyte_line.toolTip()
    line, _tip = EP.electrolyte_line("Valoen", 1000.0)
    assert line.startswith("Electrolyte: Valøen 2005")
    fake = {"profiles": {2.0: {"c_e": [[1200.0, 1200.0], [60.0, 1800.0]], "c_e0": 1200.0}}}
    line, tip = EP.electrolyte_line("Prada", 1200.0, fake)
    assert "last run: cₑ 5–150 % of its start (2C)" in line and len(line) <= 100
    q = BM.theoretical_mAh_cm2(page.battery.tiers, "LFP")
    assert f"model {q:.3g} mAh cm⁻²" in page.loading_line.text() and "needs its dried density" in \
        page.loading_line.text()
    page.set_ink({"dried_density_g_cm3": 2.0, "solids_fraction": 0.5, "active_fraction": 0.9})   # test inputs only
    assert page.wait_idle(120)
    assert re.search(r"Loading: ink [\d.]+ mg cm⁻² \(active [\d.]+\) · model", page.loading_line.text())
    for lab in ("Material", "C-rates"):
        assert len(lab.split()) <= 6


def test_the_project_and_undo_keep_the_edits(app, tmp_path, monkeypatch):
    from ajslice.gui.echem_page import DEFAULT_RATES, EchemPage
    from .test_gui_app import _build_win, _close_win, wait
    w = _build_win(tmp_path, monkeypatch)
    try:
        w.settings.echem_row.box.setChecked(True)
        page = w.ws.echem_page()
        assert page.state()["c_rates"] == DEFAULT_RATES and w.echem_capture() is None
        _type(page.rates, "1, 3")
        page.material.setCurrentIndex(page.material.findData("LCO"))
        assert w.undo.stack.undo_text() and page.state()["chemistry"] == "LCO"
        w.do_undo()
        assert page.state()["chemistry"] != "LCO" and page.state()["c_rates"] == (1.0, 3.0)
        w.do_undo()
        assert page.state()["c_rates"] == DEFAULT_RATES
        w.do_redo()
        assert page.state()["c_rates"] == (1.0, 3.0)
        cap = w.echem_capture()
        assert cap["c_rates"] == [1.0, 3.0] and cap["material"] == "auto"
        assert w.save_project_as()
        proj = w.project_path
        import zipfile
        with zipfile.ZipFile(proj) as z:
            data = json.loads(z.read("project.json"))
        assert data["echem"]["c_rates"] == [1.0, 3.0]
        page.apply_echem_state(None)
        assert page.state()["c_rates"] == DEFAULT_RATES
        w.open_project(proj)
        assert wait(lambda: not w._g3_loading and page.state()["c_rates"] == (1.0, 3.0), 60)
        assert w.echem_capture() == cap and EchemPage.default_state()["c_rates"] == list(DEFAULT_RATES)
    finally:
        w.dialogs.ask = lambda *a, **k: "discard"
        _close_win(w)
