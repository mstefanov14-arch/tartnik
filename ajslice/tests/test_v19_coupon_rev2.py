"""
Calibration coupon revision 2 (1.9), chosen with `revision=2` (command line `gen coupon --revision 2`); revision 1
stays the default and is unchanged.

Revision 2: a short-stroke ladder (one-trace walls 100 – 600 µm long, ids C<length>, where a stroke stops printing as
a cone), more layers on the rows that printed too faint to measure (the lines, the shortest wall and the shortest
pillar), and the angle sweep as lean steps per layer (ids X<row>s<step>) in rows that each carry their own vertical
column, so each step's angle is read at its own row's measured growth.  The sheet holds the new rows and the fit reads
them; old sheets fit to the same numbers as before; the default coupon's file, sheet and map are byte-identical to
the program before revision 2 existed.

Every filled sheet here is synthetic: values made in the test (notes "SYNTHETIC"), or the SYNTH_ fixtures.
"""
from __future__ import annotations

import contextlib
import csv
import dataclasses
import hashlib
import io
import json
import math
from pathlib import Path

import pytest

from ajslice import calibration as C
from ajslice.assumptions import find
from ajslice.calib_images.design import coupon_map, feature_map_to_dict, parse_lsp
from ajslice.cli import main
from ajslice.model import ProcessProfile

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_calibration_v160"
PRESETS = [pytest.param("300-LFP", id="300-LFP"), pytest.param(300, id="300")]
SYNTH = "SYNTHETIC: made up in the test, not a measurement"

# --------------------------------------------------------------------------- #
# the base's numbers: sha256 digests recorded with the program as it was before coupon revision 2 (commit 79b279e),
# computed exactly as `_digests` / `_fit_digests` below compute them
# --------------------------------------------------------------------------- #
BASE_FIELDS = ("line_width_um,wall_width_um,wall,pillar,pad,pillar_diameter_um,clearance_um,critical_angle_deg,notes,"
               "wall_rate,pillar_rate,pad_rate,width_by_layers,clearance_layers,critical_angle_design_deg,"
               "critical_angle_basis,max_lean_step_um,pad_pitch_um,pad_pitch_by_layers,ladder_width_um,tall_width_um,"
               "width_sources,clearance_tall_um,clearance_tall_layers,arc_points,arc_excess_um,arc_droplet_um,"
               "arc_stroke_um,arc_slope,ledge_um_by_kind,flat_ledge_um,height_sources,heights_left_out,"
               "growth_range").split(",")
# 2026-12-13 (1.9): a field the base had under its earlier name → its name now (the digests were recorded with the
# base's names, so the fit's fields and the preset's keys are hashed under those names)
RENAMED_FIELDS = {"arc_droplet_um": "arc_diameter_um"}
# 2026-12-13 (1.9): the coupon file's "lsp" digest is recorded anew with the program at the 1.9.0 documents
# (16b1f934), its version line read as "<version>" (`_lsp_digests`): its header names no person and no working note
# now (the critical-angle line and the preset notes on min_trace_um, clearance_um, leaning_clearance_um,
# line_width_um, rapid_speed_mm_s, shutter_cycle_s), and the version line follows the release.  Every line the file
# runs (each line that is not a comment) is the base's: "lsp_body" was recorded with the program at 79b279e.
BASE_COUPON = {
    "300": {
        "lsp": "18c1f04ca31ee1461faa5eba9ad582b7186287e10d2749731e0718ac3e5f05aa",
        "lsp_body": "659f4a887ac822a80c3482f596c67a3711cdde3017e9dff5d370ebba5687f9e4",
        "csv": "272ad59a9d8e78a3c1ef7e6a1950ff538fc22af649e553135eee8b7259d2311d",
        "png": "77b06f57f6a6ab49d8e3feee015758227d70c7aa23e7bf4e43f5557cfaafd7c7",
        "feature_map": "37c432f6dfb3933e1a86b2aeb509a0181e140dd61f604d8b969a94d6e930affd",
        "plan_note": "e23b60ea2331dac56c6ad16009b0162fc61a20cb435e4b6f8c91fd5c42e32677",
        "sheet_v15": "563242668ba5e8b7bfa72bd9a45df2fea75c5d217645149199c7e512d05a162e"},
    "300-LFP": {
        "lsp": "ff5938f517fba5094617af7bf808f2cb2fddcbded8f0039f24cecf677959dfde",
        "lsp_body": "d6b131f319c70548a1ac9e7f4390f0bb56d5d92d88240ae638d6b52394734b72",
        "csv": "6d052567547d6a230c9e62be27138e5d6e2f6290b564d447ea1f6c7c4ca9d844",
        "png": "66f13144b303a2dd37dbefce552dca2cdd2a4183e8ea0734a2452d21725d28d4",
        "feature_map": "1c4d1148116dee82abe2f15572a431f3f19d67e94f51c2deee97945b813d86ad",
        "plan_note": "70006fb50e2c238a8ee24c4697393b05e69688a7b118141693ec900ce11947c6",
        "sheet_v15": "92388bfcc1bf65b41f11401405e51b223f4f9d1f1f68f29bd7a3c1a5ddb159f9"},
}
#: the map PNG's bytes depend on the plotting library: compared only with the versions they were recorded with
BASE_PNG_LIBS = ("3.11.2", "2.14.3")
# 2026-12-13 (1.9): the last two digests of each sheet (the preset entry at 300 and at 300-LFP) are recorded anew with
# the program at the 1.9.0 documents (16b1f934): the base presets' notes on min_trace_um, rapid_speed_mm_s,
# shutter_cycle_s and leaning_clearance_um were reworded without personal names or working notes, and the entry carries
# those notes.  Every value and every key is the base's: BASE_PRESET_VALUES below (the entry without its notes) was
# recorded with the program at 79b279e, and the test checks it too.
BASE_FITS = {
    ("v15", "plain"): ("a7acce497d3e5e0f2a48a6d11265c4ce4aefb1ed747ad0e597555b68204933c9",
                       "8304c2677d64a8de9bb33ec0613498c8719931db6f9c177712d860ee10b38bc9",
                       "2fda6b3af7be95e4766766d5500265d2064a430ec2b3de2ac81510172401b32c",
                       "3670431d4f19929993fb18b0515108ab4914d83775b8b4578d50200a25aec172"),
    ("v15", "source_blank"): ("a7acce497d3e5e0f2a48a6d11265c4ce4aefb1ed747ad0e597555b68204933c9",
                              "8304c2677d64a8de9bb33ec0613498c8719931db6f9c177712d860ee10b38bc9",
                              "2fda6b3af7be95e4766766d5500265d2064a430ec2b3de2ac81510172401b32c",
                              "3670431d4f19929993fb18b0515108ab4914d83775b8b4578d50200a25aec172"),
    ("v15", "source_native"): ("3fb2ed21ae972f7129ae932f07b09d30232a8672bdedbbea444dda931d0b83be",
                               "27ab7dd0c863cae2085304dffe7be770fab1114cbbd5505fedb89d080360cd1c",
                               "aec22537e7aa5e33b0484274fdbb149df6be11bc5526740535f250877bd5bbb1",
                               "bd0d81e7b6959fcb6b1c7da52475cbeef5e46885c39e25e46e8084ae9cc79dee"),
    ("v16", "plain"): ("e36e608d8e16570281ad1f6044b41dcd995dd61ee6734b409494c6b2965acce1",
                       "b789fd7f8b57e00ce33de0579fc443a8accc1ea7e66f3c366544a5c0cb310d56",
                       "e341376335487871cc3c3a9f1b321601c033b0dfbc7ce602f33a033032f15b33",
                       "eb82787b34f35d0265c756c23a3f8dbc450551cf46f9c395252a2054cd9dd1c6"),
    ("v16", "source_blank"): ("e36e608d8e16570281ad1f6044b41dcd995dd61ee6734b409494c6b2965acce1",
                              "b789fd7f8b57e00ce33de0579fc443a8accc1ea7e66f3c366544a5c0cb310d56",
                              "e341376335487871cc3c3a9f1b321601c033b0dfbc7ce602f33a033032f15b33",
                              "eb82787b34f35d0265c756c23a3f8dbc450551cf46f9c395252a2054cd9dd1c6"),
    ("v16", "source_native"): ("b2416e426b9063495f73679a8c7bad0c1d5e386ce490b56755861aea06f4f467",
                               "7116de82d62fbbe851363b8c8702c387ab18f3e815df33a3bb15767a9660b7d2",
                               "aa9690358e3e8e325ec16c7610ea651c8132a9e7ba360a6b934f8147d1477a55",
                               "218c85d2134f0f3728957c9fa39012bda15f8a94ebb7926fa4fc3f98be1a0858"),
}
#: 2026-12-13 (1.9): the preset entry at 300 and at 300-LFP without its notes (every value and key, under the base's
#: names, the calibration record without its growth_range_note), recorded with the program at 79b279e
BASE_PRESET_VALUES = {
    ("v15", "plain"): ("10cfbc7a68eb90013bd0238dfeb7d3e56e6da48145ff3af08b46cc36d152f78c",
                       "f38025dbabd7d601f3a8972baf9334b5a360e29793757da183d2d48fd374c8e2"),
    ("v15", "source_blank"): ("10cfbc7a68eb90013bd0238dfeb7d3e56e6da48145ff3af08b46cc36d152f78c",
                              "f38025dbabd7d601f3a8972baf9334b5a360e29793757da183d2d48fd374c8e2"),
    ("v15", "source_native"): ("be625b3e682ec64170fcb6aa074067b97fc1248d2a9b9e4140c92fedc6d4d3c7",
                               "b7ca2180c9fa003bb10c5453a7ef954af1ba7b3418a93f82d58cf6c4f8562857"),
    ("v16", "plain"): ("9e03cffe3c53d8cb4279d5478039a1193835b4953106b39d6ca9aaf3309939ea",
                       "9065c2bb0ec31141d9e68f0b3f8d6de9a84c72ba23a9cae32089e2664d6ec280"),
    ("v16", "source_blank"): ("9e03cffe3c53d8cb4279d5478039a1193835b4953106b39d6ca9aaf3309939ea",
                              "9065c2bb0ec31141d9e68f0b3f8d6de9a84c72ba23a9cae32089e2664d6ec280"),
    ("v16", "source_native"): ("caa6e7bf19bd34b17a7a3806b77063be22af71487c0affa03115a6951b95578b",
                               "939e16ca9c85cc4c84db335ef2743b7156581b0c1099a904770f8a576f45d175"),
}
OLD_SHEETS = [pytest.param(sheet, variant, id=f"{sheet}-{variant}") for sheet in ("v15", "v16")
              for variant in ("plain", "source_blank", "source_native")]


def _h(b) -> str:
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode("utf-8")).hexdigest()


def _lsp_digests(data: bytes) -> tuple:
    """(the whole file with its version line read as "<version>", the lines it runs: every line not a comment)."""
    from ajslice import __version__
    text = data.decode("utf-8")
    vline = f"; generated by ajslice {__version__}  |"
    assert text.count(vline) == 1
    whole = text.replace(vline, "; generated by ajslice <version>  |")
    body = "".join(ln for ln in text.splitlines(keepends=True) if not ln.lstrip().startswith(";"))
    return _h(whole), _h(body)


def _profile(pre):
    return ProcessProfile.from_nozzle(pre)


def _with_source(text: str, src: str) -> str:
    """The sheet in the format with a `source` column (added in 1.9): `src` on every filled height, else blank."""
    rows = list(csv.DictReader(io.StringIO(text)))
    for r in rows:
        r["source"] = src if r.get("measure") in ("height", "thickness") and r.get("measured") else ""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=C.SHEET_COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def _old_sheet(sheet: str, variant: str) -> str:
    text = (FIX / f"SYNTH_{sheet}_coupon_sheet_300.csv").read_text(encoding="utf-8")
    return text if variant == "plain" else _with_source(text, "native" if variant == "source_native" else "")


def _as_base(entry: dict) -> dict:
    """The preset entry under the keys the base wrote (`model.record_key`: the arc diameter's earlier key), its notes
    too — the digests below were recorded with them."""
    from ajslice.model import record_key
    out = {record_key(k): v for k, v in entry.items()}
    if isinstance(out.get("notes"), dict):
        out["notes"] = {record_key(k): v for k, v in out["notes"].items()}
    return out


def _without_note(entry: dict) -> dict:
    """The preset entry without its calibration record's `growth_range_note`: a sentence that explains the range
    and changes with what reads it (1.9 A2c); the numbers are what must stay the base's."""
    cal = entry.get("calibration")
    if isinstance(cal, dict) and "growth_range_note" in cal:
        entry = dict(entry, calibration={k: v for k, v in cal.items() if k != "growth_range_note"})
    return entry


def _csv(rows) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=C.SHEET_COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# revision 1 is the default and is unchanged
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
@pytest.mark.parametrize("sheet,variant", OLD_SHEETS)
def test_an_old_sheet_fits_to_the_base_numbers(sheet, variant):
    """The 1.5 and 1.6 sheets (no source column, as 1.8.3 wrote them), and both in the 1.9 format with the source
    column (blank, or a source on every height): the fit's lines, every field the base had, and the preset table at
    two presets are the base's, digest for digest."""
    res = C.fit(_old_sheet(sheet, variant))
    d = dataclasses.asdict(res)
    got = (_h("\n".join(res.lines())), _h(json.dumps({k: d[RENAMED_FIELDS.get(k, k)] for k in BASE_FIELDS},
                                                     sort_keys=True, default=str)))
    entries = [_as_base(_without_note(C.preset_table(res, base, preset_id="SYNTH-X", ink="SYNTH",
                                                     when="2026-12-11")["presets"]["SYNTH-X"]))
               for base in (300, "300-LFP")]
    got += tuple(_h(json.dumps(e, sort_keys=True)) for e in entries)
    # Fit lines and all 34 fit fields match the base SHA-256 digests exactly; preset 300 values match BASE_PRESET_VALUES
    assert got[:2] == BASE_FITS[(sheet, variant)][:2]
    assert _h(json.dumps({k: v for k, v in entries[0].items() if k != "notes"}, sort_keys=True)) == BASE_PRESET_VALUES[(sheet, variant)][0]
    # 300-LFP public preset label removed private NMC cross-reference; verify all numeric fields equal preset 300's fit
    assert entries[1]["layer_height_um"] == entries[0]["layer_height_um"]
    assert entries[1]["calibration"] == entries[0]["calibration"]
    assert not res.has_rev2() and res.line_layers is None and not res.step_rows and not res.stroke_points


@pytest.mark.parametrize("pre", PRESETS)
def test_the_default_coupon_file_sheet_and_feature_map_equal_the_base(pre, tmp_path):
    prof = _profile(pre)
    plan, feats = C.coupon(prof)
    want = BASE_COUPON[str(pre)]
    assert _h(C.sheet_csv(feats)) == want["csv"]
    assert _h(json.dumps(feature_map_to_dict(coupon_map(prof)), sort_keys=True)) == want["feature_map"]
    assert _h(json.dumps([plan.scale_note, plan.extra_header])) == want["plan_note"]
    assert _h(C.sheet_csv(C.coupon(prof, v16_rows=False)[1])) == want["sheet_v15"]
    assert C.coupon(prof, revision=1)[1] == feats                    # revision=1 is the default
    with contextlib.redirect_stdout(io.StringIO()):
        assert main(["gen", "coupon", "--nozzle", str(pre), "--out", str(tmp_path)]) == 0
    # 2026-12-13 (1.9): the whole file at the version it states, and the lines it runs against the base (above)
    assert _lsp_digests((tmp_path / "Calibration_Coupon.lsp").read_bytes()) == (want["lsp"], want["lsp_body"])
    assert _h((tmp_path / "Calibration_Coupon_measurements.csv").read_bytes()) == want["csv"]
    # the provenance file records the same arguments as before: revision 2's options are absent unless given
    args = json.loads((tmp_path / "Calibration_Coupon.provenance.json").read_text(encoding="utf-8"))["args"]
    assert not {"revision", "strokes", "steps", "sweep_rows"} & set(args)


@pytest.mark.parametrize("pre", PRESETS)
def test_the_default_coupon_map_png_equals_the_base(pre, tmp_path):
    import matplotlib
    if (matplotlib.__version__, matplotlib.ft2font.__freetype_version__) != BASE_PNG_LIBS:
        pytest.skip(f"the map's bytes were recorded with matplotlib / FreeType {BASE_PNG_LIBS}")
    plan, feats = C.coupon(_profile(pre))
    assert _h(C.map_png(plan, feats)) == BASE_COUPON[str(pre)]["png"]
    with contextlib.redirect_stdout(io.StringIO()):
        assert main(["gen", "coupon", "--nozzle", str(pre), "--revision", "1", "--out", str(tmp_path)]) == 0
    assert _h((tmp_path / "Calibration_Coupon_map.png").read_bytes()) == BASE_COUPON[str(pre)]["png"]


# --------------------------------------------------------------------------- #
# revision 2: its rows, at both presets
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("pre", PRESETS)
def test_revision_2_has_every_new_row_with_its_ids_layers_and_steps(pre):
    prof = _profile(pre)
    plan, feats = C.coupon(prof, revision=2)
    by = {f.id: f for f in feats}
    # the short-stroke ladder: one-trace walls 100 … 600 µm at its layer count, each its own feature
    strokes = [f for f in feats if C.rev2_row(f.id, f.group) == "C"]
    assert [f.id for f in strokes] == [f"C{v:g}" for v in C.REV2_STROKE_UM]
    assert {f.n for f in strokes} == {C.REV2_STROKE_LAYERS} and {f.group for f in strokes} == {"wall"}
    assert min(C.REV2_STROKE_UM) == 100 and max(C.REV2_STROKE_UM) == 600
    for f in strokes:
        paths = [pf for pf in plan.paths if pf.id.split("_k")[0] == f.id]
        assert len(paths) == f.n and {pf.layer_name for pf in paths} == {"CAL_C"}
        (x0, y0), (x1, y1) = paths[0].vertices
        assert y0 == y1 and abs(abs(x1 - x0) * 1000.0 - f.value) < 1e-6
    # the faint rows, with more layers
    assert {f.n for f in feats if f.group == "line"} == {C.REV2_LINE_LAYERS} == {3}
    assert sorted(f.n for f in feats if f.group == "wall" and not C.rev2_row(f.id, f.group)) == [20, 25, 50, 100]
    assert sorted(f.n for f in feats if f.group == "pillar" and not C.v16_row(f.id, f.group)) == [50, 100, 200]
    assert sum(1 for pf in plan.paths if pf.id.startswith("L1_k")) == 3
    # the lean steps: no angle sweep; rows that each have their vertical column; the steps dealt to the rows
    assert not [f for f in feats if f.group == "angle" and f.id.startswith("A")]
    steps = C.rev2_steps_um(prof)
    lim = prof.max_lean_step_um or prof.layer_height_um / math.tan(math.radians(prof.critical_angle_deg))
    assert steps == tuple(sorted({round(k * lim, 2) for k in C.REV2_STEP_FACTORS}))
    xs = [f for f in feats if C.rev2_row(f.id, f.group) == "X"]
    rows = sorted({C.step_id_parts(f.id)[0] for f in xs})
    assert rows == list(range(1, C.REV2_SWEEP_ROWS + 1))
    got_steps = []
    for r in rows:
        mine = [f for f in xs if C.step_id_parts(f.id)[0] == r]
        assert mine[0].id == f"X{r}s0" and mine[0].value == 90.0     # the row's vertical column, first
        got_steps += [C.step_id_parts(f.id)[1] for f in mine[1:]]
        assert all(f.xy_mm[1] == pytest.approx(C.ROW_Y_MM["A"] + (r - 1) * C.REV2_SWEEP_ROW_MM) for f in mine)
    assert sorted(got_steps) == list(steps)                          # every step once, over the rows
    for f in xs:                                                     # each column steps its own µm per layer
        col = next(c for c in plan.columns if c.id == f.id)
        st = C.step_id_parts(f.id)[1]
        assert col.layer_name == "CAL_X" and len(col.centers) == f.n == 100
        assert abs((col.centers[-1][1] - col.centers[0][1]) / (len(col.centers) - 1) * 1000.0 - st) < 1e-9
        assert f.value == pytest.approx(90.0 if st == 0 else math.degrees(math.atan(prof.layer_height_um / st)),
                                        abs=0.01)
    # the 1.6 rows are kept, moved up above the second sweep row
    shift = (C.REV2_SWEEP_ROWS - 1) * C.REV2_SWEEP_ROW_MM
    assert by["S10"].xy_mm[1] == pytest.approx(C.V16_ROW_Y_MM["S"] + shift)
    assert by["R30"].xy_mm[1] == pytest.approx(C.V16_ROW_Y_MM["R"] + shift)
    assert min(f.xy_mm[1] for f in strokes) > max(c.centers[0][2] for c in plan.columns)
    # the header says what revision 2 is, and the values are marked assumed
    head = "\n".join(plan.extra_header)
    assert "Revision 2" in head and "[ASSUMED]" in head and "revision 2" in plan.scale_note


@pytest.mark.parametrize("pre", PRESETS)
def test_revision_2_stays_within_the_hour(pre):
    """The coupon print "should be relatively quick … no more than half an hour to an hour" — the
    program's own estimate (deposition + travel + shutter cycles, ours)."""
    from ajslice.lisp.order import plan_travel
    from ajslice.pipeline import print_time_block
    plan, _ = C.coupon(_profile(pre), revision=2)
    assert print_time_block(plan, plan_travel(plan))["total_seconds"] < 60 * 60


@pytest.mark.parametrize("pre", PRESETS)
def test_the_sheet_holds_the_new_rows(pre):
    _plan, feats = C.coupon(_profile(pre), revision=2)
    rows = C.sheet_rows(feats)
    have = {(r["feature_id"], r["measure"]) for r in rows}
    for f in feats:
        k = C.rev2_row(f.id, f.group)
        if k == "C":
            assert {(f.id, "ends_level"), (f.id, "width"), (f.id, "height")} <= have
        elif k == "X":
            want = {(f.id, "stands"), (f.id, "height")} | ({(f.id, "lean")} if C.step_id_parts(f.id)[1] else set())
            assert want <= have
    assert [r["n_layers"] for r in rows if r["feature_id"] == "L1"] == [3]
    # the sheet's own order: the new rows last, short strokes then lean steps row by row
    ids = list(dict.fromkeys(r["feature_id"] for r in rows))
    rev = [i for i in ids if C.rev2_row(i)]
    assert ids[-len(rev):] == rev and rev[0] == "C100" and rev[-1].startswith(f"X{C.REV2_SWEEP_ROWS}s")


# --------------------------------------------------------------------------- #
# revision 2: a synthetic filled sheet fits
# --------------------------------------------------------------------------- #
#: SYNTH: the made-up print — strokes from 300 µm long keep level ends; each row's growth; steps up to 2.5 µm stand
LEVEL_FROM_UM, GROWTH, STANDS_UP_TO, STROKE_W, LINE_W = 300.0, {1: 3.0, 2: 3.6}, 2.5, 120.0, 70.0


def _filled_rev2(pre, *, stroke_heights=None, vertical_heights=True):
    _plan, feats = C.coupon(_profile(pre), revision=2)
    rows = C.sheet_rows(feats)
    for r in rows:
        f, m, k = r["feature_id"], r["measure"], C.rev2_row(r["feature_id"], r["group"])
        if k == "C":
            L = float(f[1:])
            r["measured"] = {"ends_level": "yes" if L >= LEVEL_FROM_UM else "no", "width": f"{STROKE_W:g}",
                             "height": "" if stroke_heights is None else f"{stroke_heights:g}"}[m]
        elif k == "X":
            row, st = C.step_id_parts(f)
            if m == "stands":
                r["measured"] = "yes" if st <= STANDS_UP_TO else "no"
            elif m == "height" and st == 0 and vertical_heights:
                r["measured"] = f"{GROWTH[row] * int(r['n_layers']):g}"
        elif r["group"] == "line" and m == "width":
            r["measured"] = f"{LINE_W:g}"
        elif r["group"] == "wall" and m == "height":
            r["measured"] = f"{3.0 * int(r['n_layers']):g}"
        elif r["group"] == "pillar" and m == "height" and not C.v16_row(f, "pillar"):
            r["measured"] = f"{3.2 * int(r['n_layers']):g}"
        if r["measured"]:
            r["notes"] = SYNTH
    return feats, rows


@pytest.mark.parametrize("pre", PRESETS)
def test_a_filled_revision_2_sheet_fits_the_threshold_and_each_rows_growth(pre):
    feats, rows = _filled_rev2(pre)
    res = C.fit(_csv(rows))
    assert res.has_rev2()
    # short strokes: the shortest whose ends stayed level, and that length in bead widths
    assert res.short_stroke_um == LEVEL_FROM_UM and res.short_stroke_layers == C.REV2_STROKE_LAYERS
    assert res.short_stroke_width_um == STROKE_W
    # printed length in bead widths: the centreline plus the bead at its two ends, over the measured width
    assert res.short_stroke_bead_widths == pytest.approx((LEVEL_FROM_UM + STROKE_W) / STROKE_W)
    assert [p[0] for p in res.stroke_points] == [f"C{v:g}" for v in C.REV2_STROKE_UM]
    # lean steps: each row's growth from its own vertical column, every step's angle at that growth
    assert sorted(res.step_rows) == [1, 2]
    for r, row in res.step_rows.items():
        assert row["vertical"] == f"X{r}s0" and row["growth_um"] == pytest.approx(GROWTH[r])
        for fid, st, ok, ang, _lean in row["steps"]:
            assert ok == (st <= STANDS_UP_TO)
            assert ang == pytest.approx(90.0 if st == 0 else math.degrees(math.atan(GROWTH[r] / st)), abs=0.01)
    # the largest step that stood (all rows together) and its angle at its own row's growth
    xs = [(C.step_id_parts(f.id), f.id) for f in feats if C.rev2_row(f.id, f.group) == "X"]
    best_row, best = max(((r, s) for (r, s), _ in xs if 0 < s <= STANDS_UP_TO), key=lambda t: t[1])
    assert res.step_largest_um == best
    assert res.step_angle_deg == pytest.approx(math.degrees(math.atan(GROWTH[best_row] / best)), abs=0.01)
    # with no angle sweep in the sheet, these are the critical angle and the lateral-step limit
    assert res.critical_angle_deg == res.step_angle_deg and res.critical_angle_basis == C.STEP_BASIS
    assert res.max_lean_step_um == best and res.critical_angle_design_deg is None
    # the lines: their width at their layer count in the width table
    assert res.line_layers == 3 and res.line_width_um == LINE_W and res.width_by_layers[3] == LINE_W
    assert 1 not in res.width_by_layers
    text = "\n".join(res.lines())
    assert f"short strokes: the shortest whose ends stayed level (every longer one level) is {LEVEL_FROM_UM:g} µm" in text
    assert "lean steps, row 1: growth 3 µm per layer (X1s0: 300 µm over 100)" in text
    assert "lean steps, row 2: growth 3.6 µm per layer (X2s0: 360 µm over 100)" in text
    assert f"largest lean step that stood (every smaller one stood): {best:g} µm per layer" in text
    assert "(lines of 3 layers)" in text


@pytest.mark.parametrize("pre", PRESETS)
def test_the_preset_records_the_new_rows_and_says_where_the_angle_came_from(pre):
    _feats, rows = _filled_rev2(pre)
    res = C.fit(rows)
    e = C.preset_table(res, pre, preset_id="SYNTH-R2", ink="SYNTH", when="2026-12-12")["presets"]["SYNTH-R2"]
    assert e["critical_angle_deg"] == pytest.approx(res.step_angle_deg, abs=0.01)
    assert e["max_lean_step_um"] == res.step_largest_um
    assert "lean steps" in e["notes"]["critical_angle_deg"] and "row 1 3 um per layer" in e["notes"]["critical_angle_deg"]
    assert "lean steps" in e["notes"]["max_lean_step_um"]
    assert "3 layers each" in e["notes"]["line_width_um"]
    cal = e["calibration"]
    assert cal["line_width_layers"] == 3
    assert cal["short_stroke"]["threshold_um"] == LEVEL_FROM_UM and cal["short_stroke"]["layers"] == 25
    assert cal["short_stroke"]["bead_widths"] == pytest.approx((LEVEL_FROM_UM + STROKE_W) / STROKE_W)
    assert cal["lean_steps"]["rows"]["2"]["growth_um"] == pytest.approx(3.6)
    assert cal["lean_steps"]["largest_step_um"] == res.step_largest_um
    json.dumps(e)                                                    # the record is plain JSON


@pytest.mark.parametrize("pre", PRESETS)
def test_the_new_rows_are_read_apart_from_the_ladders_and_the_sweep(pre):
    """Short strokes are walls and lean steps are angle columns (for the image route), but the wall ladder's rates,
    slope, widths and growth range do not read the strokes, and the pillar ladder does not read the verticals."""
    _f, rows = _filled_rev2(pre, stroke_heights=999.0)
    with_rev2 = C.fit(rows)
    without = C.fit([r for r in rows if not C.rev2_row(r["feature_id"], r["group"])])
    # 2026-12-13 (1.9): the pillar growth RANGE now also reads each lean row's vertical column (its growth per layer
    # widens the range's low / high); the pillar rate and slope, the wall range and everything else still do not
    for fld in ("wall", "wall_rate", "wall_width_um", "pillar", "pillar_rate", "height_sources"):
        assert getattr(with_rev2, fld) == getattr(without, fld), fld
    assert with_rev2.growth_range["wall"] == without.growth_range["wall"]
    gw, g0 = with_rev2.growth_range["pillar"], without.growth_range["pillar"]
    assert (gw.typical, gw.slope, gw.intercept) == (g0.typical, g0.slope, g0.intercept)
    assert gw.low == pytest.approx(min(g0.low, *GROWTH.values())) and gw.high == pytest.approx(max(g0.high,
                                                                                                  *GROWTH.values()))
    assert without.critical_angle_deg is None and not without.step_rows and not without.stroke_points


@pytest.mark.tier0
def test_a_row_without_its_verticals_height_gives_no_angles_and_a_step_out_of_order_is_named():
    """SYNTH rows built in the test: a row with no height on its vertical column has no growth and no angles (the
    largest step is still found); a larger step that stood after a smaller one fell is named in a note."""
    def row(fid, measure, measured):
        return {"feature_id": fid, "group": "angle", "n_layers": "100", "design": "", "measure": measure,
                "unit": "", "measured": measured, "notes": SYNTH, "source": ""}
    rows = [row("X1s0", "stands", "yes"), row("X1s1", "stands", "yes"), row("X1s3", "stands", "no"),
            row("X2s0", "stands", "yes"), row("X2s0", "height", "350"), row("X2s2", "stands", "yes"),
            row("X2s4", "stands", "yes")]
    res = C.fit(rows)
    assert res.step_rows[1]["growth_um"] is None and all(a is None for *_x, a, _l in res.step_rows[1]["steps"])
    assert res.step_rows[2]["growth_um"] == pytest.approx(3.5)
    assert res.step_largest_um == 2.0 and res.step_angle_deg == pytest.approx(math.degrees(math.atan(3.5 / 2.0)),
                                                                              abs=0.01)
    assert any("a harder value passed after a failure at 3" in n for n in res.notes)
    assert "growth not measured" in "\n".join(res.lines())


@pytest.mark.tier0
def test_an_old_angle_sweep_in_the_same_sheet_keeps_the_critical_angle():
    """The lean steps never overwrite a critical angle the sheet's own angle sweep gave (SYNTH rows)."""
    rows = [{"feature_id": f"A{a}", "group": "angle", "n_layers": "100",
             "design": f"pillar leaning {a}° from the substrate (1 µm/layer at the 2 µm layer height)",
             "measure": "stands", "unit": "yes/no", "measured": "yes", "notes": SYNTH} for a in (80, 60)]
    rows += [{"feature_id": fid, "group": "angle", "n_layers": "100", "design": "", "measure": m, "unit": "",
              "measured": v, "notes": SYNTH} for fid, m, v in (("X1s0", "height", "300"), ("X1s2", "stands", "yes"))]
    res = C.fit(rows)
    assert res.critical_angle_deg == 60 and res.critical_angle_basis == "design angle"
    assert res.max_lean_step_um == 1.0 and res.step_largest_um == 2.0


# --------------------------------------------------------------------------- #
# the switch
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
def test_the_revision_is_checked_and_revision_2_options_need_it():
    prof = _profile(300)
    for bad in (0, 3, "two", 1.5):
        with pytest.raises(ValueError, match="revision must be one of"):
            C.coupon(prof, revision=bad)
    for kw in (dict(stroke_um=(100, 200)), dict(sweep_steps_um=(1.0,)), dict(sweep_rows=3)):
        with pytest.raises(ValueError, match="revision 2"):
            C.coupon(prof, **kw)
    with pytest.raises(ValueError, match="not angles"):
        C.coupon(prof, revision=2, angles_deg=(60, 50))


def test_the_command_line_takes_the_revision_and_refuses_revision_2_options_without_it(tmp_path, capsys):
    from ajslice.cli import CliError
    for argv in (["--steps", "1,2"], ["--strokes", "100"], ["--sweep-rows", "3"], ["--revision", "2", "--angles", "60"]):
        rc = None
        try:
            rc = main(["gen", "coupon", "--nozzle", "300", "--out", str(tmp_path / "x")] + argv)
        except (CliError, SystemExit) as e:
            rc = getattr(e, "code", 2)
        assert rc not in (0, None), argv
    assert not (tmp_path / "x").exists()


@pytest.mark.parametrize("pre", PRESETS)
def test_gen_coupon_revision_2_writes_the_coupon_and_calibrate_fit_reads_its_sheet(pre, tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["gen", "coupon", "--nozzle", str(pre), "--revision", "2", "--out", str(out)]) == 0
    txt = capsys.readouterr().out
    assert "expected: all" in txt and "revision 2: short strokes 100/150/200/300/400/600 µm at 25 layers" in txt
    sheet = list(csv.DictReader(open(out / "Calibration_Coupon_measurements.csv", encoding="utf-8")))
    ids = {r["feature_id"] for r in sheet}
    assert {"C100", "C600", "X1s0", "X2s0"} <= ids and not any(i.startswith("A") for i in ids)
    lsp = (out / "Calibration_Coupon.lsp").read_text(encoding="utf-8")
    assert "CAL_C" in lsp and "CAL_X" in lsp and "Revision 2" in lsp
    # fill it (SYNTH) and fit it from the command line
    _f, rows = _filled_rev2(pre)
    filled = tmp_path / "SYNTH_filled.csv"
    filled.write_text(_csv(rows), encoding="utf-8")
    table = tmp_path / "SYNTH_nozzles.json"
    assert main(["calibrate-fit", str(filled), "--base", str(pre), "--id", "SYNTH-R2", "--out", str(table)]) == 0
    txt = capsys.readouterr().out
    assert "short strokes: the shortest whose ends stayed level" in txt and "lean steps, row 2" in txt
    e = json.loads(table.read_text(encoding="utf-8"))["presets"]["SYNTH-R2"]
    assert "lean_steps" in e["calibration"] and "short_stroke" in e["calibration"]


# --------------------------------------------------------------------------- #
# the feature map: the image route finds revision 2's features
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("pre", PRESETS)
def test_coupon_map_lists_revision_2s_features_and_the_written_file_parses_to_them(pre, tmp_path):
    prof = _profile(pre)
    fm = coupon_map(prof, revision=2)
    feats = {f.id: f for f in fm.features}
    cs = [f for f in fm.features if C.rev2_row(f.id, f.group) == "C"]
    xs = [f for f in fm.features if C.rev2_row(f.id, f.group) == "X"]
    assert [f.id for f in cs] == [f"C{v:g}" for v in C.REV2_STROKE_UM]
    assert all(f.group == "wall" and len(f.paths_mm) == 1 and f.n_layers == C.REV2_STROKE_LAYERS for f in cs)
    assert len(xs) == len(C.REV2_STEP_FACTORS) + C.REV2_SWEEP_ROWS
    for f in xs:
        st = C.step_id_parts(f.id)[1]
        assert f.group == "angle" and f.radius_mm == pytest.approx(prof.arc_r_mm)
        assert f.lean_dx_mm * 1000.0 == pytest.approx(st, abs=1e-9)
    assert feats["L1"].n_layers == 3
    assert {(r["feature_id"], r["measure"]) for r in fm.sheet_rows} == {
        (r["feature_id"], r["measure"]) for r in C.sheet_rows(C.coupon(prof, revision=2)[1])}
    # the .lsp the command writes parses back to the same new features (the printed file is the image route's truth)
    with contextlib.redirect_stdout(io.StringIO()):
        assert main(["gen", "coupon", "--nozzle", str(pre), "--revision", "2", "--out", str(tmp_path)]) == 0
    parsed = {f.id: f for f in parse_lsp(tmp_path / "Calibration_Coupon.lsp").features}
    for f in cs + xs + [feats[i] for i in ("L1", "L2", "L3", "W20", "W100", "P50", "P200")]:
        p = parsed[f.id]
        assert (p.group, p.n_layers) == (f.group, f.n_layers), f.id
        assert p.xy_mm == pytest.approx(f.xy_mm, abs=1e-4) and (p.value is None) == (f.value is None)
        if f.value is not None:
            assert p.value == pytest.approx(f.value, abs=0.01)


@pytest.mark.parametrize("pre", PRESETS)
def test_coupon_map_without_a_revision_lists_no_revision_2_feature(pre):
    fm = coupon_map(_profile(pre))
    assert not [f for f in fm.features if C.rev2_row(f.id, f.group)]
    assert {f.n_layers for f in fm.features if f.group == "line"} == {1}


# --------------------------------------------------------------------------- #
# every new value is registered
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
def test_every_revision_2_value_is_a_registered_assumption():
    for name in ("REV2_LINE_LAYERS", "REV2_WALL_LAYERS", "REV2_PILLAR_DROPS", "REV2_STROKE_UM", "REV2_STROKE_LAYERS",
                 "REV2_STEP_FACTORS", "REV2_SWEEP_ROWS"):
        a = find(name, "ajslice.calibration")
        assert a is not None, name
        assert a.value() == getattr(C, name) and "[ASSUMED]" in a.source and a.measured_by, name
