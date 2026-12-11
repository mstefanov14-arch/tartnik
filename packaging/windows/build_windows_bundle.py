r"""
Build the portable Windows x64 package of ajslice (v0.5.3; v0.5.4 adds brotli for the font test; v0.8: the Qt desktop app,
no Streamlit) — run on any OS with Python 3 and internet (PyPI + GitHub).

    python3 packaging/windows/build_windows_bundle.py --out dist/ajslice_windows_v0.5.4 [--ref v0.5.4] [--cache DIR] [--zip]

Steps:
  1. CPython for Windows x64 from astral-sh/python-build-standalone (`install_only`), checked against the release's
     SHA256SUMS; the debug symbols (*.pdb) are left out.
  2. The libraries as win_amd64 wheels from PyPI, pinned to the versions the test suite ran against (`PINS`), installed
     with pip's cross-platform `--target … --platform win_amd64 --python-version 3.13 --only-binary=:all:` into the
     bundled site-packages; then slimmed (each library's own test suite, Jupyter files, C headers / stubs, Streamlit's
     agent templates — none are imported at run time).
  3. The ajslice source of `--ref` (git archive; screenshots left out) as app\.
  4. The launchers Tartnik.exe (the desktop app; v1.2 item 8: Tartnik is the display name) / ajslice-cli.exe
     cross-compiled from launcher.c with Zig (`pip install ziglang`), each with the Tartnik icon and a version
     resource (launcher.rc, compiled by zig's own resource compiler), the .cmd fallbacks, selftest.cmd and
     README_WINDOWS.txt.
  5. The Visual C++ runtime (msvcp140*.dll, concrt140.dll) next to python.exe, from PyPI's `msvc-runtime` wheel
     (Microsoft's redistributable files): rtree's spatialindex DLLs import msvcp140.dll and do not bundle it.
  6. No precompiled bytecode (Python writes __pycache__ on first start), then optionally a ZIP.
  v1.1 (module):
  7. app\ajslice\_build_info.json (version, build date, git commit / ref — the About sheet reads it),
     LICENSE and THIRD_PARTY_NOTICES.md copied to the bundle root, and THIRD_PARTY_NOTICES.txt at the bundle root:
     every bundled distribution's licence from its own metadata (appinfo.third_party on the bundled site-packages),
     the Qt / PySide6 LGPL notice, the ffmpeg executable's own licence strings (read from its bytes), and the
     LGPL / GPL texts fetched from gnu.org (the PySide6 wheel ships none; an offline build says so).
  8. --installer: the per-user NSIS installer Tartnik_setup_<version>.exe (installer.nsi; makensis 3 on PATH or
     --makensis); --from-bundle DIR wraps an existing bundle without rebuilding it (the portable ZIP stays).
  9. --sign: signtool on the launchers and the installer, ONLY when AJSLICE_SIGNTOOL + AJSLICE_SIGN_DLIB +
     AJSLICE_SIGN_METADATA are set (Azure Artifact Signing); otherwise skipped with a note — never
     required.  Unsigned, Windows SmartScreen asks once: More info -> Run anyway.
  10. app\docs\USER_GUIDE.pdf: the user guide (docs/USER_GUIDE.md + its pictures) as a PDF, written from the packaged
     source with the build machine's PySide6 (`python -m ajslice.gui.help --pdf`, Qt offscreen); without PySide6 here
     it is skipped with a note (the app's help window reads the markdown itself).  In the ZIP and the installer.

    python3 packaging/windows/build_windows_bundle.py --out dist/ajslice_windows_v1.1.0 --ref v1.1.0 --version 1.1.0 \
        --zip --installer
    python3 packaging/windows/build_windows_bundle.py --from-bundle dist/ajslice_windows_v1.1.0 --version 1.1.0 --installer
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PBS_TAG = "20261026"
PY_VERSION = "3.13.18"
PY_ASSET = f"cpython-{PY_VERSION}+{PBS_TAG}-x86_64-pc-windows-msvc-install_only.tar.gz"
PY_URL = f"https://github.com/astral-sh/python-build-standalone/releases/download/{PBS_TAG}/{PY_ASSET}"
SUMS_URL = f"https://github.com/astral-sh/python-build-standalone/releases/download/{PBS_TAG}/SHA256SUMS"
#: the versions the full test suite passed with (Linux, Python 3.13, 2026-10-26; brotli: fontTools reads the .woff2
#: fonts in test_ui_theme — missing from v0.5.3, 2026-10-28); colorama / tzdata are Windows-only
#: dependencies pip would skip when resolving from a Linux host (markers are evaluated on the host)
#: v0.8 (process rule: "a stand alone executable, not opening a streamhost"): the desktop app is Qt (PySide6 Widgets +
#: pyqtgraph / PyOpenGL); Streamlit, pandas and pyarrow are no longer bundled (the Streamlit app stays in the source;
#: its tests skip without it)
PINS = ["numpy==2.5.3", "scipy==1.18.1", "trimesh==5.1.1", "shapely==2.2.0", "rtree==1.4.1", "networkx==3.7",
        "ezdxf==1.4.5", "matplotlib==3.11.2", "pillow==12.3.0", "plotly==7.1.0",
        "PySide6-Essentials==6.12.0", "shiboken6==6.12.0", "pyqtgraph==0.14.0", "PyOpenGL==3.1.10",
        # v1.0 optimizer (win_amd64 cp313 wheels checked 2026-10-31)
        "scikit-image==0.26.0", "imageio==2.38.1", "tifffile==2026.10.15", "lazy_loader==0.6",
        "fast-simplification==0.2.0", "manifold3d==3.5.4",
        # v1.1 Save as video (win_amd64 wheel with ffmpeg checked 2026-11-02)
        "imageio-ffmpeg==0.6.0",
        # v1.2 battery model check (win_amd64 cp313 / pure-Python wheels checked 2026-11-05, module)
        "pybamm==26.10.1.1", "pybammsolvers==0.11.1", "casadi==3.8.1", "pandas==3.1.1", "xarray==2026.9.0",
        "sympy==1.14.0", "mpmath==1.3.0", "black==26.10.1", "pooch==1.9.0", "anytree==2.13.0",
        "platformdirs==4.14.5", "posthog==7.84.0", "python-dateutil==4.0.0",
        "fonttools==4.66.1", "pytest==9.1.1", "brotli==1.2.1",
        # v1.3.0 (2026-11-08, ours): the one-image calibration reads an Excel height export with openpyxl
        # (calib_images.heightdata) — left out of 1.2's bundle, where a .xlsx raised ImportError; pure-Python wheels
        "openpyxl==3.1.5", "et-xmlfile==2.0.0",
        "colorama", "tzdata"]
#: Qt parts a Widgets app never loads (design tools, QML, translations, build metadata) — and Qt's software OpenGL
#: (opengl32sw.dll): PyOpenGL drives the system opengl32.dll and cannot use a context Qt made through the software DLL,
#: so without real OpenGL the 3D views show their fallback message instead of failing later
QT_SLIM_DIRS = ("translations", "qml", "metatypes", "typesystems", "include", "doc", "glue", "scripts")
QT_SLIM_FILES = ("opengl32sw.dll",)
QT_SLIM_GLOBS = ("*.exe", "Qt6Designer*.dll", "QtDesigner*.pyd", "Qt6Quick*.dll", "QtQuick*.pyd", "Qt6Qml*.dll",
                 "QtQml*.pyd", "Qt6Pdf*.dll", "QtPdf*.pyd", "Qt6Help*.dll", "QtHelp*.pyd", "Qt6UiTools*.dll",
                 "QtUiTools*.pyd", "Qt6Lottie*.dll", "Qt6Labs*.dll", "QtLabs*.pyd", "pyside6qml*.dll")
#: QtTest stays: the GUI tests drive widgets with it.  Plugins that need a removed module or a database client:
QT_SLIM_PLUGINS = ("qmltooling", "designer", "sqldrivers", "vectorimageformats", "imageformats/qpdf.dll",
                   "platforminputcontexts/qtvirtualkeyboardplugin.dll")
SLIM_DIRS = ("tests",)
SLIM_TOP = ("share", "bin")
SLIM_SUFFIXES = (".h", ".hpp", ".lib", ".pxd", ".pyx")  # keep .pyi: scikit-image 0.26 uses lazy_loader.attach_stub at runtime

CMD_COMMON = r"""@echo off
setlocal
set "HERE=%~dp0"
set "PYTHONHOME="
set "PYTHONPATH=%HERE%app"
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
"""
CMD_APP = CMD_COMMON + r"""if not defined AJSLICE_LIBRARY set "AJSLICE_LIBRARY=%HERE%library"
if not exist "%AJSLICE_LIBRARY%" mkdir "%AJSLICE_LIBRARY%"
cd /d "%HERE%"
echo Starting Tartnik, the desktop app (this console shows its messages; close the app window to stop) ...
"%HERE%python\python.exe" -m ajslice.gui %*
if errorlevel 1 pause
"""
CMD_CLI = CMD_COMMON + r""""%HERE%python\python.exe" -m ajslice.cli %*
"""
#: `selftest.cmd quick` (1.7.0): the fast tier as `kit/suite.sh fast` selects it — one process from the source folder
#: (pyproject's testpaths and addopts), `-m tier0` — plus the JUnit file; the test runs exactly these arguments
QUICK_JUNIT = "selftest_quick_report.xml"
QUICK_PYTEST_ARGS = ("-p", "no:cacheprovider", "-W", "ignore::DeprecationWarning",
                     "-W", "ignore:record_property is incompatible:pytest.PytestWarning", "-rfEX", "-m", "tier0")
#: `selftest.cmd quick`: one slice of a fixture the bundle carries, through the command line (preset 300 with its
#: values given), into a folder under %TEMP%; `--out` and `--overwrite` are added by the .cmd (and by the test)
QUICK_SLICE_ARGS = ("slice", "fixtures/synthetic/SYNTH_wall_w100_l1000_h100.stl", "--nozzle", "300", "--crit", "40",
                    "--layer", "2", "--droplet", "30")
QUICK_SLICE_DIR = "tartnik_selftest_quick"
#: the one last line of quick mode
QUICK_PASS = "SELFTEST QUICK: PASS"
QUICK_FAIL = "SELFTEST QUICK: FAIL"


def _cmd_args(args) -> str:
    """Arguments for a .cmd line: quoted where they hold a space."""
    return " ".join(f'"{a}"' if " " in a else a for a in args)


CMD_TEST = CMD_COMMON + r"""cd /d "%HERE%app"
if /i "%~1"=="quick" goto quick
echo Battery model check (one tiny solve) ...
"%HERE%python\python.exe" -m ajslice.battery --selftest
echo Running the ajslice test suite with this bundle (this takes a while) ...
"%HERE%python\python.exe" -m pytest -q -p no:cacheprovider -o addopts= -rfE --tb=short --junitxml="%HERE%selftest_report.xml" ajslice\tests
echo.
echo Done. Report: %HERE%selftest_report.xml
pause
goto :eof
:quick
set "FAILED="
echo Quick self-test: battery check, the fast tests, one slice ...
echo [1/3] Battery model check (one tiny solve) ...
"%HERE%python\python.exe" -m ajslice.battery --selftest
if errorlevel 1 set "FAILED=%FAILED% battery-check"
echo [2/3] The fast tests ...
"%HERE%python\python.exe" -m pytest @PYTEST_ARGS@ --junitxml="%HERE%@JUNIT@"
if errorlevel 1 set "FAILED=%FAILED% fast-tests"
echo [3/3] One slice of a test shape ...
"%HERE%python\python.exe" -m ajslice.cli @SLICE_ARGS@ --out "%TEMP%\@SLICE_DIR@" --overwrite
if errorlevel 1 set "FAILED=%FAILED% slice"
echo Report: %HERE%@JUNIT@
if defined FAILED (
  echo @FAIL@ -%FAILED%
  exit /b 1
)
echo @PASS@
exit /b 0
""".replace("@PYTEST_ARGS@", _cmd_args(QUICK_PYTEST_ARGS)).replace("@SLICE_ARGS@", _cmd_args(QUICK_SLICE_ARGS)) \
   .replace("@SLICE_DIR@", QUICK_SLICE_DIR).replace("@JUNIT@", QUICK_JUNIT).replace("@FAIL@", QUICK_FAIL) \
   .replace("@PASS@", QUICK_PASS)


def _get(url: str, dest: Path) -> Path:
    if not dest.exists():
        print(f"download {url}")
        with urllib.request.urlopen(url, timeout=600) as r, open(dest, "wb") as fh:
            shutil.copyfileobj(r, fh)
    return dest


def python_runtime(cache: Path, out: Path) -> None:
    tgz = _get(PY_URL, cache / PY_ASSET)
    sums = _get(SUMS_URL, cache / f"SHA256SUMS-{PBS_TAG}").read_text()
    want = next(line.split()[0] for line in sums.splitlines() if line.endswith(PY_ASSET))
    got = hashlib.sha256(tgz.read_bytes()).hexdigest()
    if got != want:
        raise SystemExit(f"checksum mismatch for {PY_ASSET}: {got} != {want}")
    with tarfile.open(tgz) as tf:
        members = [m for m in tf.getmembers() if not m.name.endswith(".pdb")]
        tf.extractall(out, members=members, filter="data")


def libraries(cache: Path, site: Path) -> None:
    flags = ["--platform", "win_amd64", "--python-version", "3.13", "--implementation", "cp", "--abi", "cp313",
             "--only-binary=:all:"]
    wheels = cache / "wheels"
    wheels.mkdir(exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--dest", str(wheels), *flags, *PINS], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(wheels),
                    "--target", str(site), *flags, *PINS], check=True)
    for top in SLIM_TOP:
        shutil.rmtree(site / top, ignore_errors=True)
    qt = site / "PySide6"
    for d in QT_SLIM_DIRS:
        shutil.rmtree(qt / d, ignore_errors=True)
    for name in QT_SLIM_FILES:
        (qt / name).unlink(missing_ok=True)
    for g in QT_SLIM_GLOBS:
        for f in qt.glob(g):
            f.unlink()
    for pl in QT_SLIM_PLUGINS:
        t = qt / "plugins" / pl
        shutil.rmtree(t, ignore_errors=True) if t.is_dir() else t.unlink(missing_ok=True)
    for pat in ("*.vc9.dll", "*.vc10.dll"):                     # GLUT / GLE for the 2008 / 2010 CRTs (unused)
        for f in (site / "OpenGL" / "DLLS").glob(pat):
            f.unlink()
    shutil.rmtree(site / "pyqtgraph" / "examples", ignore_errors=True)
    for d in sorted(site.rglob("*"), reverse=True):
        if d.is_dir() and d.name in SLIM_DIRS:
            shutil.rmtree(d, ignore_errors=True)
    for f in site.rglob("*"):
        if f.is_file() and f.suffix in SLIM_SUFFIXES:
            f.unlink()


def vc_runtime(cache: Path, py: Path) -> list[str]:
    """msvcp140*.dll / concrt140.dll from the `msvc-runtime` wheel → next to python.exe (the loader looks there)."""
    d = cache / "msvc"
    d.mkdir(exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "--dest", str(d), "--platform",
                    "win_amd64", "--python-version", "3.13", "--only-binary=:all:", "msvc-runtime"], check=True)
    whl = sorted(d.glob("msvc_runtime-*.whl"))[-1]
    got = []
    with zipfile.ZipFile(whl) as z:
        for n in z.namelist():
            base = n.rsplit("/", 1)[-1]
            if "/data/" in n and "/Scripts/" not in n and (base.startswith("msvcp140") or base == "concrt140.dll"):
                (py / base).write_bytes(z.read(n))
                got.append(base)
    return got


#: what the bundle leaves out of the packed source (paths in the archive); `selftest.cmd quick`'s test packs the same
APP_EXCLUDE = ("docs/screenshots/",)


def app_source(ref: str, out: Path) -> str:
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", ref + "^{commit}"], check=True, capture_output=True,
                            text=True).stdout.strip()
    arch = out.parent / "_src.tar"
    subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", "-o", str(arch), ref], check=True)
    with tarfile.open(arch) as tf:
        members = [m for m in tf.getmembers() if not m.name.startswith(APP_EXCLUDE)]
        tf.extractall(out, members=members, filter="data")
    arch.unlink()
    return commit


#: v1.2 (item 8, 2026-11-05): the app's display name and launcher; the package, the CLI and the files stay ajslice
APP_DISPLAY_NAME = "Tartnik"
APP_EXE = "Tartnik.exe"
CLI_EXE = "ajslice-cli.exe"
ICON = REPO / "ajslice" / "gui" / "icons" / "app" / "tartnik.ico"


def launcher_rc(description: str, exe: str, version: str) -> str:
    """The launcher's resource script: the Tartnik icon (Explorer, taskbar, shortcuts) and the version resource
    (Explorer's *Details* and Task Manager show FileDescription as the program's name)."""
    v4 = numeric_version(version).replace(".", ",")
    return (f'1 ICON "tartnik.ico"\n'
            f"1 VERSIONINFO\nFILEVERSION {v4}\nPRODUCTVERSION {v4}\nFILEOS 0x40004\nFILETYPE 0x1\n"
            "BEGIN\n  BLOCK \"StringFileInfo\"\n  BEGIN\n    BLOCK \"040904B0\"\n    BEGIN\n"
            f'      VALUE "FileDescription", "{description}"\n'
            f'      VALUE "ProductName", "{APP_DISPLAY_NAME}"\n'
            f'      VALUE "FileVersion", "{version}"\n'
            f'      VALUE "ProductVersion", "{version}"\n'
            f'      VALUE "OriginalFilename", "{exe}"\n'
            f'      VALUE "InternalName", "{Path(exe).stem}"\n'
            "    END\n  END\n"
            "  BLOCK \"VarFileInfo\"\n  BEGIN\n    VALUE \"Translation\", 0x409, 1200\n  END\nEND\n")


def launchers(bundle: Path, cache: Path) -> None:
    zig = cache / "zig"
    if not (zig / "ziglang").exists():
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", str(zig), "ziglang"], check=True)
    env = dict(os.environ, PYTHONPATH=str(zig), ZIG_GLOBAL_CACHE_DIR=str(cache / "zigcache"),
               ZIG_LOCAL_CACHE_DIR=str(cache / "zigcache"))
    import re
    try:                                                # the bundled source's own __version__ (no package import)
        init = (bundle / "app" / "ajslice" / "__init__.py").read_text(encoding="utf-8")
        version = re.search(r"__version__\s*=\s*['\"]([^'\"]+)['\"]", init).group(1)
    except (OSError, AttributeError):                   # the resource's version is cosmetic: never fail the build
        version = "0.0.0"
    rc_dir = cache / "rc"
    rc_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ICON, rc_dir / "tartnik.ico")
    # v0.8: the desktop app is windowed (pythonw, Windows GUI subsystem, no console); v1.2: it is Tartnik.exe
    for exe, module, extra, desc in ((APP_EXE, "ajslice.gui", ["-DAJ_APP", "-DAJ_GUI", "-Wl,--subsystem,windows"],
                                      APP_DISPLAY_NAME),
                                     (CLI_EXE, "ajslice.cli", [], f"{APP_DISPLAY_NAME} command line (ajslice-cli)")):
        rc = rc_dir / (Path(exe).stem + ".rc")
        rc.write_text(launcher_rc(desc, exe, version), encoding="utf-8")
        cmd = [sys.executable, "-m", "ziglang", "cc", "-target", "x86_64-windows-gnu", "-O2", "-municode", "-s",
               f'-DAJ_MODULE=L"{module}"', *extra, "-o", str(bundle / exe), str(HERE / "launcher.c"), str(rc)]
        subprocess.run(cmd, check=True, env=env)
    for name, text in (("ajslice.cmd", CMD_APP), ("ajslice-cli.cmd", CMD_CLI), ("selftest.cmd", CMD_TEST)):
        (bundle / name).write_bytes(text.replace("\n", "\r\n").encode("ascii"))


# --------------------------------------------------------------------------- #
# v1.1 (module): build info, third-party notices, the NSIS installer, signing
# --------------------------------------------------------------------------- #
#: the GNU texts the notices need (the PySide6 wheel ships none): the build host's installed copy (Debian / Ubuntu
#: base-files: /usr/share/common-licenses), else gnu.org; never typed from memory
GNU_TEXTS = {"LGPL-3.0 (GNU Lesser General Public License v3)":
                 ("/usr/share/common-licenses/LGPL-3", "https://www.gnu.org/licenses/lgpl-3.0.txt"),
             "GPL-3.0 (GNU General Public License v3; the LGPL v3 builds on it, and the bundled ffmpeg is GPL v3+)":
                 ("/usr/share/common-licenses/GPL-3", "https://www.gnu.org/licenses/gpl-3.0.txt")}
SIGN_ENV = ("AJSLICE_SIGNTOOL", "AJSLICE_SIGN_DLIB", "AJSLICE_SIGN_METADATA")
TIMESTAMP_URL = "http://timestamp.acs.microsoft.com"


def _appinfo(bundle: Path):
    """ajslice/appinfo.py loaded by path — the bundle's own copy when it has one (no ajslice package import)."""
    import importlib.util
    src = bundle / "app" / "ajslice" / "appinfo.py"
    if not src.is_file():
        src = REPO / "ajslice" / "appinfo.py"
    spec = importlib.util.spec_from_file_location("ajslice_build_appinfo", src)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod                         # dataclasses look their module up while it loads
    spec.loader.exec_module(mod)
    return mod


def numeric_version(version: str) -> str:
    """'1.1.0' -> '1.1.0.0' (Windows file-version resources need four numbers); a git ref -> '0.0.0.0'."""
    import re
    m = re.match(r"^v?(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:\.(\d+))?", version or "")
    if not m:
        return "0.0.0.0"
    return ".".join(g or "0" for g in m.groups())


def write_build_info(bundle: Path, version: str, ref: str, commit: str) -> Path:
    p = bundle / "app" / "ajslice" / "_build_info.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    import json
    p.write_text(json.dumps({"version": version, "built": dt.date.today().isoformat(), "git_commit": commit,
                             "git_ref": ref, "python": f"CPython {PY_VERSION}",
                             "python_build": f"python-build-standalone {PBS_TAG}"}, indent=1), encoding="utf-8")
    return p


def _fetch_text(url: str) -> str:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read().decode("utf-8", "replace")


def write_notices(bundle: Path, version: str, *, fetch: bool = True) -> Path:
    """THIRD_PARTY_NOTICES.txt at the bundle root, from the bundled packages' own metadata."""
    ai = _appinfo(bundle)
    site = bundle / "python" / "Lib" / "site-packages"
    dists = ai.third_party(path=[str(site)])
    ffs = [ai.ffmpeg_info(e) for e in ai.ffmpeg_executables(path=[str(site)])]
    extra = {}
    for name, (local, url) in GNU_TEXTS.items():
        lp = Path(local)
        if lp.is_file():
            extra[name] = f"(the build host's copy: {local}; the same text is at {url})\n\n" + \
                lp.read_text(encoding="utf-8", errors="replace")
            continue
        if not fetch:
            extra[name] = f"(not bundled offline: {url})"
            continue
        try:
            extra[name] = f"{url}\n\n" + _fetch_text(url)
        except Exception as e:                           # offline build: say so, never type the text from memory
            extra[name] = f"(could not fetch {url}: {e.__class__.__name__}: {e})"
    txt = ai.notices_text(dists, ffs, extra_texts=extra,
                          python_licence=str(bundle / "python" / "LICENSE.txt"),
                          title=f"ajslice {version} for Windows — third-party notices")
    p = bundle / ai.NOTICES_NAME
    p.write_bytes(txt.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8"))
    print(f"notices: {p} ({len(dists)} packages, {len(ffs)} ffmpeg executable(s), {p.stat().st_size / 1e3:,.0f} kB)")
    return p


ROOT_NOTICE_FILES = ("LICENSE", "THIRD_PARTY_NOTICES.md")


def copy_root_notices(bundle: Path, *, overwrite: bool = True) -> list[Path]:
    """Copy ``LICENSE`` and ``THIRD_PARTY_NOTICES.md`` from ``bundle/app`` (or repo root) into the bundle root."""
    copied: list[Path] = []
    for name in ROOT_NOTICE_FILES:
        dst = bundle / name
        if dst.is_file() and not overwrite:
            continue
        src = bundle / "app" / name
        if not src.is_file():
            src = REPO / name
        if src.is_file():
            shutil.copyfile(src, dst)
            copied.append(dst)
    return copied


def user_guide_pdf(bundle: Path) -> Optional[Path]:
    """Step 10: app/docs/USER_GUIDE.pdf from the bundle's own source (this machine's Python + PySide6)."""
    app = bundle / "app"
    out = app / "docs" / "USER_GUIDE.pdf"
    if not (app / "docs" / "USER_GUIDE.md").is_file():
        print("user guide PDF: skipped — the source has no docs/USER_GUIDE.md")
        return None
    env = dict(os.environ, PYTHONPATH=str(app), QT_QPA_PLATFORM="offscreen")
    r = subprocess.run([sys.executable, "-m", "ajslice.gui.help", "--pdf", str(out)], env=env, cwd=str(app),
                       capture_output=True, text=True)
    if r.returncode != 0 or not out.is_file():
        print("user guide PDF: skipped — " + ((r.stderr or r.stdout).strip().splitlines() or ["no output"])[-1])
        return None
    print(f"user guide PDF: {out.relative_to(bundle)} ({out.stat().st_size / 1e6:,.1f} MB)")
    return out


def sign_files(files: list, *, required: bool = False) -> list:
    """Run signtool (Azure Artifact Signing) on each file when AJSLICE_SIGN* settings exist; returns signed paths."""
    missing = [k for k in SIGN_ENV if not os.environ.get(k)]
    if missing:
        msg = "signing skipped: set " + ", ".join(missing) + " — the files stay unsigned"
        if required:
            raise SystemExit(msg)
        print(msg)
        return []
    done = []
    for f in files:
        cmd = [os.environ["AJSLICE_SIGNTOOL"], "sign", "/v", "/fd", "SHA256", "/tr",
               os.environ.get("AJSLICE_SIGN_TIMESTAMP", TIMESTAMP_URL), "/td", "SHA256",
               "/dlib", os.environ["AJSLICE_SIGN_DLIB"], "/dmdf", os.environ["AJSLICE_SIGN_METADATA"], str(f)]
        subprocess.run(cmd, check=True)
        done.append(Path(f))
    print(f"signed: {', '.join(p.name for p in done)}")
    return done


def build_installer(bundle: Path, version: str, *, makensis: str = "makensis", out: Optional[Path] = None) -> Path:
    """makensis installer.nsi around `bundle` → <bundle's parent>/Tartnik_setup_<version>.exe."""
    for need in (APP_EXE, CLI_EXE, "python", "app"):
        if not (bundle / need).exists():
            raise SystemExit(f"{bundle} is not a portable bundle: {need} is missing")
    out = out or bundle.parent / f"{Path(APP_EXE).stem}_setup_{version}.exe"
    cmd = [makensis, "-V2", "-INPUTCHARSET", "UTF8", f"-DVERSION={version}", f"-DVERSION4={numeric_version(version)}",
           f"-DBUNDLE={bundle.resolve()}", f"-DOUTFILE={out.resolve()}", str(HERE / "installer.nsi")]
    print("installer:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"installer: {out} ({out.stat().st_size / 1e6:,.1f} MB)")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="the bundle folder to create (must not exist)")
    ap.add_argument("--ref", default="HEAD", help="git ref of ajslice to package (default HEAD)")
    ap.add_argument("--version", default=None, help="version label (default: the ref)")
    ap.add_argument("--cache", default=str(Path.home() / ".cache" / "ajslice_win"), help="download cache")
    ap.add_argument("--zip", action="store_true", help="also write <out>.zip")
    ap.add_argument("--installer", action="store_true", help="also write the per-user installer (NSIS)")
    ap.add_argument("--from-bundle", dest="from_bundle", default=None,
                    help="wrap this existing bundle (no rebuild): notices + build info if missing, --installer, --sign")
    ap.add_argument("--makensis", default=shutil.which("makensis") or "makensis", help="makensis to use")
    ap.add_argument("--sign", action="store_true",
                    help="sign the launchers and the installer with signtool when AJSLICE_SIGNTOOL / AJSLICE_SIGN_DLIB "
                         "/ AJSLICE_SIGN_METADATA are set (skipped otherwise; never required)")
    ap.add_argument("--no-fetch", action="store_true", help="do not fetch the GNU licence texts (offline build)")
    a = ap.parse_args()
    if a.from_bundle:
        b = Path(a.from_bundle)
        version = a.version or a.ref
        if not (b / "THIRD_PARTY_NOTICES.txt").is_file():
            write_notices(b, version, fetch=not a.no_fetch)
        copy_root_notices(b, overwrite=False)
        if not (b / "app" / "ajslice" / "_build_info.json").is_file():
            write_build_info(b, version, a.ref, "—")
        if not (b / "app" / "docs" / "USER_GUIDE.pdf").is_file():
            user_guide_pdf(b)                                           # v1.1 step 10
        if a.sign:
            sign_files([b / APP_EXE, b / CLI_EXE])
        if a.installer:
            setup = build_installer(b, version, makensis=a.makensis)
            if a.sign:
                sign_files([setup])
        return 0
    if a.out is None:
        raise SystemExit("--out is required (or --from-bundle DIR)")
    out, cache = Path(a.out), Path(a.cache)
    if out.exists():
        raise SystemExit(f"{out} exists")
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True)
    python_runtime(cache, out)
    libraries(cache, out / "python" / "Lib" / "site-packages")
    print("VC++ runtime:", ", ".join(vc_runtime(cache, out / "python")))
    for d in sorted((out / "python").rglob("__pycache__"), reverse=True):
        shutil.rmtree(d, ignore_errors=True)
    commit = app_source(a.ref, out / "app")
    launchers(out, cache)
    (out / "library").mkdir(exist_ok=True)
    n_tests = sum(1 for p in (out / "app" / "ajslice" / "tests").rglob("test_*.py"))
    version = a.version or a.ref
    readme = (HERE / "README_WINDOWS.txt").read_text(encoding="utf-8")
    for k, v in {"__VERSION__": version, "__PYTHON__": f"CPython {PY_VERSION}", "__COMMIT__": commit,
                 "__BUILT__": dt.date.today().isoformat(), "__TESTS__": f"{n_tests} test files",
                 "__PYTHON_SRC__": f"python-build-standalone {PBS_TAG} ({PY_ASSET})"}.items():
        readme = readme.replace(k, v)
    (out / "README_WINDOWS.txt").write_bytes(readme.replace("\n", "\r\n").encode("utf-8"))
    write_build_info(out, version, a.ref, commit)                       # v1.1: the About sheet's build / git ref
    write_notices(out, version, fetch=not a.no_fetch)                   # v1.1: THIRD_PARTY_NOTICES.txt
    copy_root_notices(out, overwrite=True)                              # LICENSE + THIRD_PARTY_NOTICES.md at bundle root
    user_guide_pdf(out)                                                 # v1.1: app/docs/USER_GUIDE.pdf
    if a.sign:
        sign_files([out / APP_EXE, out / CLI_EXE])
    print(f"bundle: {out} ({sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6:,.0f} MB)")
    if a.zip:
        zp = out.parent / (out.name + ".zip")
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for f in sorted(out.rglob("*")):
                z.write(f, Path(out.name) / f.relative_to(out))
        print(f"zip: {zp} ({zp.stat().st_size / 1e6:,.0f} MB)")
    if a.installer:
        setup = build_installer(out, version, makensis=a.makensis)
        if a.sign:
            sign_files([setup])
    return 0


if __name__ == "__main__":
    sys.exit(main())
