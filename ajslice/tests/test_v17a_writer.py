"""The writer cuts a large command into parts; a file saved under another name carries that name as its command.

1.7a A7.  AutoCAD refused one command function of 84,468 calls at load ("; error: bad
argument value: does not fit in word: 65536"); the same drawing cut into functions of at most 6,000
calls loaded.  Every check here READS THE WRITTEN TEXT BACK with its own parser (strings and `;` comments respected),
never the emitter's own lists: the drawing steps of a cut file, read in the order AutoCAD runs them, equal those of the
same plan written as one function (the limit raised for the comparison).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import re
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from ajslice.generators import pad_2d, pillar_grid, wavy_wall
from ajslice.lisp import emit as E
from ajslice.lisp.bands import emit_bands, make_bands
from ajslice.lisp.emit import command_name, count_entities, emit_lisp, header_predicted_features
from ajslice.model import ProcessProfile

LIMIT = 6000
PRESETS = ("300", "300-LFP", "300-NMC")


# --------------------------------------------------------------------------- #
# an independent reader of the written .lsp
# --------------------------------------------------------------------------- #
def _items(text: str) -> list[tuple[str, str]]:
    """Top-level items of `text` in order: ("form", text) or ("comment", line); strings (with \\ escapes) and `;`
    comments respected."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
        elif c == ";":
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(("comment", text[i:j].strip()))
            i = j
        elif c == "(":
            depth, j, in_str = 0, i, False
            while j < n:
                ch = text[j]
                if in_str:
                    if ch == "\\":
                        j += 2
                        continue
                    if ch == '"':
                        in_str = False
                elif ch == '"':
                    in_str = True
                elif ch == ";":
                    k = text.find("\n", j)
                    j = n if k < 0 else k
                    continue
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            assert depth == 0, "unbalanced parentheses"
            out.append(("form", text[i:j + 1]))
            i = j + 1
        else:
            raise AssertionError(f"text outside a form at {i}: {text[i:i + 30]!r}")
    return out


def _calls(form: str) -> int:
    """Opening parentheses of code in one form (a character scan, not the emitter's regular expression)."""
    n, i, in_str, L = 0, 0, False, len(form)
    while i < L:
        ch = form[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == ";":
            k = form.find("\n", i)
            i = L if k < 0 else k
            continue
        elif ch == "(":
            n += 1
        i += 1
    return n


def _norm(form: str) -> str:
    return re.sub(r"\s+", " ", form).strip()


def read_lsp(text: str) -> dict:
    """{name: (items of its body, calls of the whole defun)} for every top-level defun, and the file's command."""
    defs: dict = {}
    for kind, f in _items(text):
        if kind != "form":
            continue
        m = re.match(r"\(defun\s+(\S+)\s+\(([^)]*)\)", f)
        assert m, "a top-level form that is not a defun: " + f[:60]
        assert m.group(1) not in defs, "function defined twice: " + m.group(1)
        defs[m.group(1)] = (_items(f[m.end():-1]), _calls(f))
    cmds = [k for k in defs if k.startswith("c:")]
    assert len(cmds) == 1, cmds
    return {"defs": defs, "command": cmds[0]}


def drawing_steps(text: str) -> tuple[list, list[str]]:
    """The command's steps (forms and comments, whitespace collapsed) in the order AutoCAD runs them, a call of a
    part `(<name>-part-NNN)` replaced by that part's own steps; and the parts it called, in order."""
    r = read_lsp(text)
    defs, cmd = r["defs"], r["command"]
    steps, used = [], []
    for kind, f in defs[cmd][0]:
        m = re.fullmatch(r"\((\S+-part-\d+)\)", _norm(f)) if kind == "form" else None
        if m and m.group(1) in defs:
            used.append(m.group(1))
            steps += [(k, _norm(g)) for k, g in defs[m.group(1)][0]]
        else:
            steps.append((kind, _norm(f)))
    return steps, used


def unsplit(monkeypatch, fn, *a, **k):
    """`fn` with the limit out of reach: the same plan written as ONE function (as 1.7.0 wrote every file)."""
    with monkeypatch.context() as m:
        m.setattr(E, "MAX_CALLS_PER_FUNCTION", 10 ** 12)
        return fn(*a, **k)


def assert_same_drawing(cut: str, whole: str, limit: int = LIMIT) -> dict:
    """The cut file draws exactly what the one-function file draws; no function is over `limit` except one that holds
    a single step larger than the limit on its own, named in the header.  Returns what was found (ours)."""
    s_cut, used = drawing_steps(cut)
    s_whole, used_whole = drawing_steps(whole)
    assert not used_whole and "-part-" not in whole
    assert s_cut == s_whole                                       # same entities, layer switches, comments, order
    r = read_lsp(cut)
    defs, cmd = r["defs"], r["command"]
    name = cmd[2:]
    parts = [k for k in defs if k not in (cmd, "el-make-layer")]
    assert used == sorted(used) == sorted(parts) and len(set(used)) == len(used)     # each part once, in order
    assert used == [f"{name}-part-{i:03d}" for i in range(1, len(used) + 1)]
    assert read_lsp(whole)["defs"]["el-make-layer"] == defs["el-make-layer"]
    big = []
    for k, (items, calls) in defs.items():
        if calls > limit:
            forms = [f for kind, f in items if kind == "form"]
            assert k in parts and len(forms) == 1, f"{k} holds {calls} calls in {len(forms)} forms"
            big.append(k)
    for k in big:
        assert k in cut.split("(defun ", 1)[0]                    # named in the header
    assert defs[cmd][1] <= limit
    head = cut.split("(defun ", 1)[0]
    if used:
        assert f"is written as {len(used)} parts it calls in order" in re.sub(r"\s*;\s+", " ", head)
    assert count_entities(cut) == count_entities(whole)
    assert header_predicted_features(cut) == header_predicted_features(whole)
    assert command_name(cut) == command_name(whole)
    return {"parts": len(used), "largest": max(c for _, c in defs.values()), "oversize": big,
            "unsplit_calls": max(c for _, c in read_lsp(whole)["defs"].values())}


def _prof(nozzle: str) -> ProcessProfile:
    return ProcessProfile.from_nozzle(int(nozzle) if nozzle.isdigit() else nozzle)


# --------------------------------------------------------------------------- #
# N: the 1.6.0 critical-angle sweep (8 x 5 pillars, 250 layers = 10,000 arcs)
# --------------------------------------------------------------------------- #
def _sweep_plan(name="CriticalAngle_Sweep"):
    prof = ProcessProfile.from_nozzle("300-LFP", arc_diameter_um=30, layer_height_um=2.0, critical_angle_deg=55)
    return pillar_grid(prof, layers=250, cell_gap_mm=0.5, rows=5, col_angles_deg=[90, 80, 70, 60, 50, 40, 30, 20],
                       name=name)


def test_sweep_is_cut_into_parts_that_draw_the_same(tmp_path, monkeypatch):
    plan = _sweep_plan()
    cut = emit_lisp(plan, tmp_path / "cut")
    whole = unsplit(monkeypatch, emit_lisp, plan, tmp_path / "whole")
    text = cut.path.read_text(encoding="ascii")
    assert text == cut.text and text.isascii()
    found = assert_same_drawing(text, whole.text)
    assert count_entities(text)["Arc"] == 10000 == cut.predicted_features == whole.predicted_features
    assert found["unsplit_calls"] > 80000                         # one function of ~89,000 calls before (ours)
    assert found["parts"] == 15 and found["largest"] <= LIMIT and not found["oversize"]
    assert "c:CriticalAngle_Sweep" in read_lsp(text)["defs"]
    assert text.count("(defun c:") == 1


def test_sweep_bands_are_cut_and_keep_their_names(tmp_path, monkeypatch):
    plan = _sweep_plan()
    bands = make_bands(plan, n_bands=2)
    cut = emit_bands(plan, tmp_path / "cut", bands)
    whole = unsplit(monkeypatch, emit_bands, plan, tmp_path / "whole", bands)
    for i, (c, w) in enumerate(zip(cut, whole), 1):
        assert c.path.name == f"CriticalAngle_Sweep_B{i}.lsp"
        assert command_name(c.text) == f"CriticalAngle_Sweep_B{i}"
        found = assert_same_drawing(c.text, w.text)
        assert found["parts"] > 1 and found["largest"] <= LIMIT
        assert f"(defun CriticalAngle_Sweep_B{i}-part-001 " in c.text
        assert ">>> SCAN SPEED" in c.text.rsplit("(defun c:", 1)[1]      # the band's closing lines stay in the command
    assert cut.runsheet == whole.runsheet


# --------------------------------------------------------------------------- #
# N: every generator at the three presets
# --------------------------------------------------------------------------- #
def _coupon(prof):
    from ajslice.calibration import coupon
    return coupon(prof)[0]


def _joint_coupon(prof):
    from ajslice.joint_coupon import joint_coupon
    return joint_coupon(prof)[0]


FIXTURES = {
    "pad_copies": lambda p: pad_2d(4, 8, p, rotate_deg=0),
    "pad_layers": lambda p: pad_2d(4, None, p, layers=3),
    "wavy": lambda p: wavy_wall(4, 20, p),
    "grid": lambda p: pillar_grid(p, layers=200, cell_gap_mm=0.5, rows=4, col_angles_deg=[90, 80, 70, 60, 50]),
    "coupon": _coupon,
    "joint_coupon": _joint_coupon,
}


@pytest.mark.parametrize("nozzle", PRESETS)
@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_every_generator_draws_the_same_when_cut(fixture, nozzle, tmp_path, monkeypatch):
    plan = FIXTURES[fixture](_prof(nozzle))
    cut = emit_lisp(plan, tmp_path / "cut")
    whole = unsplit(monkeypatch, emit_lisp, plan, tmp_path / "whole")
    found = assert_same_drawing(cut.text, whole.text)
    if found["unsplit_calls"] <= LIMIT:
        assert cut.text == whole.text                             # under the limit: the file as before, byte for byte
    else:
        assert found["parts"] >= 2
    assert cut.predicted_features == whole.predicted_features == plan.predicted_features()


def test_a_step_larger_than_the_limit_stays_whole_and_is_named(tmp_path, monkeypatch):
    """A 3-degree pad spiral is one polyline of thousands of vertices: one entity is one feature, never cut."""
    plan = pad_2d(4, None, _prof("300"), layers=3)
    cut = emit_lisp(plan, tmp_path / "cut")
    whole = unsplit(monkeypatch, emit_lisp, plan, tmp_path / "whole")
    found = assert_same_drawing(cut.text, whole.text)
    assert len(found["oversize"]) == 3                            # one spiral a layer (ours)
    head = re.sub(r"\s*;\s+", " ", cut.text.split("(defun ", 1)[0])
    assert "LARGER THAN 6,000 CALLS, kept whole" in head and "3 step(s)" in head
    assert "polyline of" in head and "on FILL" in head


def test_small_file_is_one_function_byte_for_byte(tmp_path, monkeypatch):
    plan = pillar_grid(_prof("300"), layers=20, cell_gap_mm=0.5, rows=2, col_angles_deg=[90, 70])
    a = emit_lisp(plan, tmp_path / "a")
    b = unsplit(monkeypatch, emit_lisp, plan, tmp_path / "b")
    assert a.text == b.text
    assert "-part-" not in a.text and "FUNCTIONS:" not in a.text
    assert [k for k in read_lsp(a.text)["defs"]] == ["el-make-layer", "c:PILLAR_GRID"]
    assert E.split_command([([" (a)"], "")], "X") is None


def test_the_limit_cuts_anywhere_and_copy_passes_stay_together(tmp_path, monkeypatch):
    """With a tiny limit every layer switch, comment and entity still runs in the same order; the selection of the
    copy passes and its copies stay in one function."""
    plan = pad_2d(1, 8, _prof("300-NMC"), step_deg=30, rotate_deg=0)
    whole = unsplit(monkeypatch, emit_lisp, plan, tmp_path / "whole")
    monkeypatch.setattr(E, "MAX_CALLS_PER_FUNCTION", 40)
    cut = emit_lisp(plan, tmp_path / "cut")
    found = assert_same_drawing(cut.text, whole.text, limit=40)
    assert found["parts"] > 3
    defs = read_lsp(cut.text)["defs"]
    holder = [k for k, (items, _) in defs.items() if any("(setq ss (ssget" in f for _, f in items)]
    assert len(holder) == 1 and any("(repeat 7" in f for _, f in defs[holder[0]][0])
    assert count_entities(cut.text)["copies"] == 7


def test_count_calls_agrees_with_the_reader():
    s = '  (princ "a (b) ; c") ; (not code)\n  (entmake (list (cons 0 "Arc")))'
    assert E.count_calls(s) == _calls(s) == 4


# --------------------------------------------------------------------------- #
# N: the slice path and the CLI paths
# --------------------------------------------------------------------------- #
SYNTH = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_v160"


def test_a_sliced_model_draws_the_same_when_cut(tmp_path, monkeypatch):
    from ajslice.pipeline import slice_stl
    res = slice_stl(SYNTH / "SYNTH_v160_tube400_4.stl", _prof("300-NMC"), target_height_mm=0.3)
    cut = emit_lisp(res.plan, tmp_path / "cut", slice_report=res.summary())
    whole = unsplit(monkeypatch, emit_lisp, res.plan, tmp_path / "whole", slice_report=res.summary())
    found = assert_same_drawing(cut.text, whole.text)
    assert found["parts"] >= 2 and found["unsplit_calls"] > LIMIT


@pytest.mark.parametrize("args", [["gen", "coupon"], ["gen", "joint-coupon"],
                                  ["gen", "lattice", "--kind", "cellular", "--cell", "300"],
                                  ["gen", "grid", "--angles", "90,70", "--rows", "8", "--layers", "200", "--bands", "2"]])
def test_cli_writers_go_through_the_cut(args, tmp_path, monkeypatch):
    from ajslice.cli import main
    assert main(args + ["--nozzle", "300", "--out", str(tmp_path / "cut")]) == 0
    with monkeypatch.context() as m:
        m.setattr(E, "MAX_CALLS_PER_FUNCTION", 10 ** 12)
        assert main(args + ["--nozzle", "300", "--out", str(tmp_path / "whole")]) == 0
    files = sorted((tmp_path / "cut").glob("*.lsp"))
    assert files
    for f in files:
        cut, whole = f.read_text(encoding="ascii"), (tmp_path / "whole" / f.name).read_text(encoding="ascii")
        assert command_name(cut) == f.stem
        found = assert_same_drawing(cut, whole)
        assert found["parts"] >= 2 or cut == whole


def test_no_module_writes_autolisp_outside_the_writer():
    """Every path that writes a .lsp (slice, bands, gen, coupons, optimizer designs, the apps) calls `emit_lisp`: no
    other module holds AutoLISP code of its own."""
    root = Path(E.__file__).resolve().parents[1]
    hits = [str(p.relative_to(root)) for p in root.rglob("*.py")
            if "tests" not in p.parts and p.name != "emit.py" and "(defun " in p.read_text(encoding="utf-8")]
    assert hits == []


# --------------------------------------------------------------------------- #
# O: the name typed at Save is the command
# --------------------------------------------------------------------------- #
def _named(text: str) -> dict:
    r = read_lsp(text)
    return {"command": r["command"], "parts": sorted(k for k in r["defs"] if "-part-" in k),
            "closing": re.findall(r'\(princ "\\n(\S+) complete', text),
            "label": re.findall(r'\(cons 1 "(\S+) \|', text), "end": re.findall(r"; End of (\S+)\.lsp", text),
            "head": re.findall(r"^; (\S+)\.lsp\r?$", text, re.M)}


def test_two_saves_under_two_names_give_two_commands():
    from ajslice.gui.export import lsp_for_stem
    from ajslice.ui import _helpers as H
    plan = _sweep_plan()
    summary = H.minimal_summary(plan)
    a = lsp_for_stem(plan, summary, "Sweep_Godzilla").decode("ascii")
    b = lsp_for_stem(plan, summary, "Sweep_Norm").decode("ascii")
    na, nb = _named(a), _named(b)
    for n, stem in ((na, "Sweep_Godzilla"), (nb, "Sweep_Norm")):
        assert n["command"] == f"c:{stem}" and n["closing"] == n["label"] == n["end"] == n["head"] == [stem]
        assert len(n["parts"]) == 15 and all(p.startswith(stem + "-part-") for p in n["parts"])
    assert not set(na["parts"]) & set(nb["parts"])                # both can sit in one AutoCAD session
    assert "CriticalAngle_Sweep" not in a and "CriticalAngle_Sweep" not in b
    strip = lambda t, s: [(k, f.replace(s, "<N>")) for k, f in drawing_steps(t)[0]]
    assert strip(a, "Sweep_Godzilla") == strip(b, "Sweep_Norm")    # and they draw the same thing
    assert plan.name == "CriticalAngle_Sweep"                    # the plan on screen keeps its own name
    same = lsp_for_stem(plan, summary, plan.name)
    assert same == H.build_exports(plan, summary).lsp            # the export's own bytes for its own name


def test_an_illegal_name_is_refused_with_the_legal_form():
    from ajslice.gui.export import name_refusal
    assert name_refusal("Sweep_ok") is None
    why, legal = name_refusal("2 sweep")
    assert "letters/digits/underscore" in why and legal == "M_2_sweep"
    assert name_refusal("CriticalAngle_Sweep Norm")[1] == "CriticalAngle_Sweep_Norm"
    long = "A" * 46
    assert name_refusal(long) is None and name_refusal(long, n_bands=4) is not None       # A..._B4 is 50 chars
    assert len(name_refusal(long, n_bands=4)[1] + "_B4") <= 48


class _Dialogs:
    def __init__(self, tmp: Path, answers: list[str]):
        self.tmp, self.answers, self.starts = tmp, list(answers), []

    def save_path(self, title, start, filt):
        self.starts.append(Path(start).name)
        return str(self.tmp / self.answers.pop(0)) if self.answers else None


def _window(tmp: Path, answers: list[str]):
    toasts = []
    w = SimpleNamespace(dialogs=_Dialogs(tmp, answers), _start_dir=lambda kind: str(tmp),
                        prefs=SimpleNamespace(set_last_dir=lambda *a: None),
                        toast=lambda kind, msg, **k: toasts.append((kind, msg)))
    return w, toasts


def _sheet(plan):
    from ajslice.gui.export import ExportSheet
    from ajslice.ui import _helpers as H
    s = SimpleNamespace(plan=plan, summary=H.minimal_summary(plan), _band_args=(2, "", "", True, False))
    s.lsp_renamed = lambda stem: ExportSheet.lsp_renamed(s, stem)
    s.zip_renamed = lambda stem: ExportSheet.zip_renamed(s, stem)
    return s


def test_gui_save_under_another_name_writes_that_command(tmp_path):
    from ajslice.gui.window import MainWindow
    plan = pillar_grid(_prof("300"), layers=20, cell_gap_mm=0.5, rows=2, col_angles_deg=[90, 70], name="Grid_A")
    sh = _sheet(plan)
    data = sh.lsp_renamed("Grid_A")[0]
    w, toasts = _window(tmp_path, ["Grid_Other.lsp"])
    p = MainWindow.save_bytes(w, data, "Grid_A.lsp", "AutoLISP (*.lsp)", "export", rename=sh.lsp_renamed)
    assert p == tmp_path / "Grid_Other.lsp" and command_name(p.read_text()) == "Grid_Other"
    assert _named(p.read_text())["closing"] == ["Grid_Other"] and "Grid_A" not in p.read_text()
    w, toasts = _window(tmp_path, ["Grid_A.lsp"])                   # the same name: the bytes as they are
    p = MainWindow.save_bytes(w, data, "Grid_A.lsp", "AutoLISP (*.lsp)", "export", rename=sh.lsp_renamed)
    assert p.read_bytes() == data


def test_gui_refuses_an_illegal_name_and_offers_the_legal_form(tmp_path):
    from ajslice.gui.window import MainWindow
    plan = pillar_grid(_prof("300"), layers=20, cell_gap_mm=0.5, rows=2, col_angles_deg=[90, 70], name="Grid_A")
    sh = _sheet(plan)
    data = sh.lsp_renamed("Grid_A")[0]
    w, toasts = _window(tmp_path, ["my grid.lsp", "my_grid.lsp"])
    p = MainWindow.save_bytes(w, data, "Grid_A.lsp", "AutoLISP (*.lsp)", "export", rename=sh.lsp_renamed)
    assert w.dialogs.starts == ["Grid_A.lsp", "my_grid.lsp"]      # the dialog opens again with the legal form
    assert toasts[0][0] == "fail" and "my grid.lsp not saved" in toasts[0][1] and "Try my_grid.lsp" in toasts[0][1]
    assert not (tmp_path / "my grid.lsp").exists()
    assert p == tmp_path / "my_grid.lsp" and command_name(p.read_text()) == "my_grid"
    w, toasts = _window(tmp_path, ["2 grid.lsp", "3 grid.lsp"])     # refused twice: nothing written
    assert MainWindow.save_bytes(w, data, "Grid_A.lsp", "AutoLISP (*.lsp)", "export", rename=sh.lsp_renamed) is None
    assert [k for k, _ in toasts] == ["fail", "fail"] and not list(tmp_path.glob("[23] grid.lsp"))


def test_gui_band_zip_saved_under_another_name_holds_that_name(tmp_path):
    from ajslice.gui.window import MainWindow
    plan = pillar_grid(_prof("300"), layers=40, cell_gap_mm=0.5, rows=2, col_angles_deg=[90, 70], name="Grid_A")
    sh = _sheet(plan)
    data, why, _ = sh.zip_renamed("Grid_A_bands")
    assert data and not why
    w, toasts = _window(tmp_path, ["Other_bands.zip"])
    p = MainWindow.save_bytes(w, data, "Grid_A_bands.zip", "ZIP (*.zip)", "export", rename=sh.zip_renamed)
    with zipfile.ZipFile(p) as zf:
        lsps = sorted(n for n in zf.namelist() if n.endswith(".lsp"))
        assert lsps == ["Other_B1.lsp", "Other_B2.lsp"]
        for n in lsps:
            assert command_name(zf.read(n).decode("ascii")) == Path(n).stem
        assert "Grid_A" not in " ".join(zf.namelist())


def test_gui_library_copy_of_a_lsp_keeps_its_command(tmp_path):
    from ajslice.gui.window import MainWindow
    plan = pillar_grid(_prof("300"), layers=20, cell_gap_mm=0.5, rows=2, col_angles_deg=[90, 70], name="Grid_A")
    src = emit_lisp(plan, tmp_path / "lib").path
    out = tmp_path / "out"
    out.mkdir()
    w, toasts = _window(out, ["Renamed.lsp", "Grid_A.lsp"])
    w.save_bytes = lambda *a, **k: MainWindow.save_bytes(w, *a, **k)
    MainWindow._lib_save_copy(w, src)
    assert toasts[0][0] == "fail" and "command is Grid_A" in toasts[0][1]
    assert not (out / "Renamed.lsp").exists() and (out / "Grid_A.lsp").read_bytes() == src.read_bytes()


def test_cli_refuses_an_illegal_name_with_the_legal_form(tmp_path, capsys):
    from ajslice.cli import main
    assert main(["gen", "grid", "--angles", "90", "--rows", "1", "--layers", "5", "--name", "2 bad",
                 "--out", str(tmp_path / "x")]) == 2
    err = capsys.readouterr().err
    assert "must not start with a digit" in err and "try --name M_2_bad" in err
    assert not (tmp_path / "x").exists()
    assert main(["gen", "grid", "--angles", "90", "--rows", "1", "--layers", "5", "--name", "Other",
                 "--out", str(tmp_path / "y")]) == 0
    assert command_name((tmp_path / "y" / "Other.lsp").read_text()) == "Other"


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_export_sheet_save_under_another_name_and_its_print_record(qapp, tmp_path):
    """The Export sheet's *Save .lsp* through the window's Save: the file, its command and its pending print record
    carry the name typed in the dialog."""
    import json
    import time
    from PySide6.QtWidgets import QApplication, QWidget
    from ajslice.gui.export import ExportSheet
    from ajslice.gui.tasks import Background
    from ajslice.gui.window import MainWindow
    from ajslice.ui import _helpers as H
    plan = _sweep_plan("Sweep_A")
    w, toasts = _window(tmp_path, ["Sweep_B.lsp"])
    host = QWidget()
    bg = Background(host)
    sh = ExportSheet(host, plan=plan, summary=H.minimal_summary(plan), statuses=[], key="k", bg=bg,
                     save_bytes=lambda *a, **k: MainWindow.save_bytes(w, *a, **k), save_folder=lambda *a, **k: None,
                     pick_folder=lambda *a: None, toast=lambda *a, **k: None, last_frames_dir=str(tmp_path))
    t0 = time.time()
    while sh.bundle is None and time.time() - t0 < 120:
        QApplication.processEvents()
        time.sleep(0.02)
    assert sh.bundle is not None and command_name(sh.bundle.lsp.decode("ascii")) == "Sweep_A"
    sh._save_one("lsp")
    out = tmp_path / "Sweep_B.lsp"
    text = out.read_text(encoding="ascii")
    assert command_name(text) == "Sweep_B" and "Sweep_A" not in text
    assert all(p.startswith("Sweep_B-part-") for p in _named(text)["parts"]) and len(_named(text)["parts"]) == 15
    rec = json.loads((tmp_path / "Sweep_B.print_record.json").read_text(encoding="utf-8"))
    assert "Sweep_B" in json.dumps(rec) and "Sweep_A" not in json.dumps(rec) and plan.name == "Sweep_A"
    bg.wait_idle(120)
    bg.shutdown()
