"""
Check 1 — install as a lab-mate would: copy the repository's tracked files (my blind tests excluded, so
the README's `python -m pytest -q` does not recurse into this file), fresh venv, `pip install -r
requirements.txt`, follow the README literally (test suite, the CLI quick start), then `pip install .` in a second
fresh venv and run the console script from outside the tree.
2026-11-30 (1.8.1): the README's `streamlit run ajslice/ui/app.py` step and its test went with the browser app
(D-166 item 2; docs/v1.8/RETIRED_TESTS.md).

Opt-in (needs PyPI or a pip cache, ~10 min): AJSLICE_BLIND_INSTALL=1 python3 -m pytest ajslice/tests/blind
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from . import _bt

if not os.environ.get("AJSLICE_BLIND_INSTALL"):
    pytest.skip("fresh-venv install check is opt-in: set AJSLICE_BLIND_INSTALL=1", allow_module_level=True)

B = _bt.SCRATCH / "b01"
CLONE = B / "ajslice"            # "cd ajslice   # the folder with this README"
HOME = B / "home"


def bash(cmd: str, cwd: Path, timeout: int = 1500, **kw):
    env = dict(os.environ, HOME=str(HOME))
    env.pop("PYTHONPATH", None)
    env.pop("VIRTUAL_ENV", None)
    p = subprocess.run(["bash", "-c", cmd], cwd=str(cwd), capture_output=True, text=True, timeout=timeout,
                       env=env, **kw)
    return _bt.Run(p.returncode, p.stdout, p.stderr)


@pytest.fixture(scope="module")
def clone():
    shutil.rmtree(B, ignore_errors=True)
    HOME.mkdir(parents=True)
    files = subprocess.run(["git", "ls-files"], cwd=_bt.REPO, capture_output=True, text=True).stdout.split()
    for f in files:
        if f.startswith("ajslice/tests/blind/"):
            continue
        dst = CLONE / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(_bt.REPO / f, dst)
    _bt.write_mesh(_bt.tilted_cylinder(60, h_um=400), CLONE / "part.stl")
    return CLONE


@pytest.fixture(scope="module")
def venv(clone):
    r = bash("python3 -m venv .venv && source .venv/bin/activate && python -m pip install -q -r requirements.txt",
             clone)
    assert r.rc == 0, f"pip install -r requirements.txt failed:\n{r.err[-3000:]}"
    return clone / ".venv"


def test_readme_says_where_to_cd(clone):
    """README: 'cd ajslice   # the folder with this README'.  The repository root also CONTAINS a folder
    named ajslice/ (the package); a lab-mate already in the clone who types `cd ajslice` lands in the package
    and every later step fails.  The step is only unambiguous if the README names the repo root."""
    # Parent revision (fix round, 2026-10-23): the original check ran `cd ajslice && test -f README.md`, which
    # tests the filesystem, not the README, so no README wording could pass it. It now checks the README text:
    # every `cd` into the clone must name the repository root, and the README must warn about the package folder.
    text = (clone / "README.md").read_text(encoding="utf-8")
    bare = [ln for ln in text.splitlines()
            if ln.strip().startswith("cd ajslice") and "root" not in ln.lower() and "#" not in ln]
    assert not bare, f"bare `cd ajslice` without naming the repository root: {bare}"
    assert "repository root" in text.lower() and "package" in text.lower(), \
        "README must say to work from the repository root, not the ajslice/ package folder"


def test_readme_pytest_step(venv, clone):
    r = bash("source .venv/bin/activate && python -m pytest -q -p no:cacheprovider", clone, timeout=2400)
    assert r.rc == 0, r.out[-3000:]
    # pyproject's addopts "-q" + the README's "-q" = -qq: dots only; every dot is a pass
    dots = sum(ln.split(" [")[0].count(".") for ln in r.out.splitlines() if ln.rstrip().endswith("%]"))
    assert dots > 100 and "F" not in r.out.split("\n\n")[0] and "failed" not in r.out, r.out[-2000:]


def test_readme_cli_quick_start(venv, clone):
    """Every command of the README 'CLI quick start' block, verbatim (part.stl = my 60° strut)."""
    readme = (clone / "README.md").read_text(encoding="utf-8")
    block = readme.split("## CLI quick start")[1].split("```bash")[1].split("```")[0]
    cmds = []
    cur = ""
    for ln in block.splitlines():
        s = ln.split("#")[0].rstrip() if not ln.lstrip().startswith("#") else ""
        if not s.strip():
            continue
        cur += s.rstrip("\\") + " "
        if not s.endswith("\\"):
            cmds.append(cur.strip())
            cur = ""
    assert len(cmds) == 7, cmds
    results = {}
    for c in cmds:
        r = bash("source .venv/bin/activate && " + c, clone)
        results[c.split()[3] + " " + (c.split()[4] if len(c.split()) > 4 else "")] = r
        assert "Traceback" not in r.both, (c, r.both)
        if "prg-check" in c:
            # the README's example file part_B1.prg only exists after a VMTools run: a clean error is right
            assert r.rc == 2 and "no such .prg" in r.err
        elif "slice" in c:
            assert r.rc in (0, 1), (c, r.both)
        else:
            assert r.rc == 0, (c, r.both)
    lib = clone / "library" / "sliced" / "part" / "v01"
    assert (lib / "part.lsp").is_file() and (lib / "part_summary.json").is_file()
    for i in range(1, 5):
        assert (lib / f"part_B{i}.lsp").is_file()
    assert (clone / "out" / "grid" / "CriticalAngle_Sweep_B4.lsp").is_file()


def test_pip_install_dot_and_console_script_outside_tree(clone, tmp_path):
    r = bash(f"python3 -m venv {B/'venv_pkg'} && {B/'venv_pkg'}/bin/python -m pip install -q .", clone)
    assert r.rc == 0, r.err[-3000:]
    exe = B / "venv_pkg" / "bin" / "ajslice"
    assert exe.is_file()
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    shutil.copy2(clone / "part.stl", outside / "part.stl")
    h = bash(f"{exe} --help", outside)
    assert h.rc == 0 and "slice" in h.out
    s = bash(f"{exe} slice part.stl --nozzle 150 --droplet 30 --layer 2 --crit 40 --bands 2 --summary-json "
             f"--out o", outside)
    assert s.rc == 0, s.both                        # the preset table (package data) must ship in the wheel
    assert (outside / "o" / "part.lsp").is_file() and (outside / "o" / "part_runsheet.md").is_file()
    site = bash(f"{B/'venv_pkg'}/bin/python -c 'import ajslice,sys;print(ajslice.__file__)'", outside)
    assert str(B / "venv_pkg") in site.out, "the console script must run the INSTALLED package"


def test_console_script_prog_name(clone):
    """`ajslice --help` should show the command the user typed (it prints 'python3 -m ajslice.cli')."""
    exe = B / "venv_pkg" / "bin" / "ajslice"
    if not exe.is_file():
        pytest.skip("pip install . did not run")
    h = bash(f"{exe} --help", clone)
    assert h.out.startswith("usage: ajslice"), h.out.splitlines()[0]
