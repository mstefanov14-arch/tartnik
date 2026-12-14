"""v1.2 (parent): the High surface area build score panel and the battery check on the lattice card."""
import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _page(app, family, preset):
    from ajslice.gui import lattice_page as LP
    from ajslice.model import ProcessProfile
    page = LP.LatticePage()
    page.set_family(family)
    page.set_profile(ProcessProfile.from_nozzle("300-LFP"))
    page.hsa_box.setChecked(True)
    page.hsa_preset.setCurrentIndex(page.hsa_preset.findData(preset))
    app.processEvents()
    page._refresh_score()
    return page


def _texts(w):
    from PySide6.QtWidgets import QLabel
    return " ".join(x.text() for x in w.findChildren(QLabel))


def test_score_panel_shows_computed_numbers_and_no_c_rate_in_general(app):
    page = _page(app, "truss", "general")
    assert page.score.isVisible() or not page.score.isHidden()
    t = _texts(page.score)
    assert "Surface area per volume" in t and "Tortuosity" in t
    assert "C/2" not in t and "1C" not in t
    assert page.battery_btn.isHidden()
    page.deleteLater()


def test_battery_preset_offers_the_battery_check_with_a_design(app):
    page = _page(app, "truss", "battery")
    assert not page.battery_btn.isHidden()
    d = page.battery_design()
    assert d is not None and d["tiers"] and all(t["thickness_um"] > 0 for t in d["tiers"])
    from ajslice.battery import tiers as BT
    tiers = BT.tiers_from_design(d, page._prof, 0.27)
    assert len(tiers) == len(d["tiers"])
    page.deleteLater()


def test_toggle_off_hides_everything(app):
    page = _page(app, "truss", "battery")
    page.hsa_box.setChecked(False)
    app.processEvents()
    page._refresh_score()
    assert page.score.isHidden() and page.battery_btn.isHidden()
    page.deleteLater()
