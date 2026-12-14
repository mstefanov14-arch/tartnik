"""
ajslice.appinfo — what the About sheet, *What's new*, the update check and the Windows build step need (v1.1 D2).
Qt-free; stdlib only.

* `build_info()`: version, build date, git ref — from `ajslice/_build_info.json` (the Windows build step writes it) or,
  in a source checkout, from git.
* `preset_table_info()`: which preset table is active, its SHA-256 and presets.
* `versions()`: Python / Qt / library versions.
* `third_party()`: every installed distribution's licence, read from its own metadata (License-Expression / License /
  classifiers + the licence files in its .dist-info) — never from memory; `ffmpeg_info()` reads the ffmpeg executable
  imageio-ffmpeg bundles (its own `configuration:` / `license:` strings); `notices_text()` writes
  THIRD_PARTY_NOTICES.txt.
* `changelog_section()`: the current version's section of docs/CHANGELOG.md.
* `check_for_update()`: the opt-in update check — reads a JSON release feed (5 s timeout, no retries, silent on
  failure) and only reports; it never downloads or installs anything.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent                                   # the repo, or the bundle's app\ folder
BUILD_INFO = PKG / "_build_info.json"
CHANGELOG = ROOT / "docs" / "CHANGELOG.md"
NOTICES_NAME = "THIRD_PARTY_NOTICES.txt"
#: v1.2 (2026-11-05): the app's display name — window titles, About, the installer and the .exe. The Python
#: package, the CLI, the settings / data folders and .ajslice files keep the name ajslice.
APP_DISPLAY_NAME = "Tartnik"
#: the window / taskbar icon (the logo; .ico for Windows, PNGs elsewhere)
APP_ICONS = tuple(PKG / "gui" / "icons" / "app" / n for n in ("tartnik.ico", "tartnik_256.png", "tartnik_512.png"))
#: the libraries the About sheet lists (distribution names as pip knows them)
LIBRARIES = ("numpy", "scipy", "shapely", "trimesh", "manifold3d", "networkx", "scikit-image", "fast-simplification",
             "rtree", "imageio", "imageio-ffmpeg", "tifffile", "pyqtgraph", "PyOpenGL", "ezdxf", "matplotlib",
             "pillow", "fonttools")
QT_DISTS = ("PySide6-Essentials", "PySide6", "shiboken6")
UPDATE_TIMEOUT_S = 5.0
FEED_MAX_BYTES = 256 * 1024
LICENCE_FILE_RE = re.compile(r"(LICEN[CS]E|COPYING|NOTICE|AUTHORS|COPYRIGHT)", re.I)


# --------------------------------------------------------------------------- #
# version / build / preset table
# --------------------------------------------------------------------------- #
def version() -> str:
    from . import __version__
    return str(__version__)


def _git(*args: str) -> Optional[str]:
    if not (ROOT / ".git").exists():
        return None
    try:
        r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=3,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() or None if r.returncode == 0 else None


def build_info() -> dict:
    """{"version", "built", "git_commit", "git_ref", "source"}: from `_build_info.json` (a built bundle / installer) or
    git (a source checkout); "—" where unknown."""
    d = {"version": version(), "built": "—", "git_commit": "—", "git_ref": "—", "source": "unknown"}
    if BUILD_INFO.is_file():
        try:
            b = json.loads(BUILD_INFO.read_text(encoding="utf-8"))
            d.update({k: str(v) for k, v in b.items() if v not in (None, "")})
            d["source"] = "build"
            return d
        except (OSError, ValueError):
            pass
    commit = _git("rev-parse", "--short", "HEAD")
    if commit:
        d["git_commit"] = commit
        d["git_ref"] = _git("describe", "--tags", "--always", "--dirty") or commit
        branch = _git("rev-parse", "--abbrev-ref", "HEAD")
        if branch and branch != "HEAD":
            d["git_ref"] += f" ({branch})"
        d["built"] = "source checkout (not built)"
        d["source"] = "git"
    return d


def preset_table_info() -> dict:
    """The active preset table: path, SHA-256 (first 12), the preset ids, whether it is the packaged one."""
    from . import model
    path = Path(os.environ.get("AJSLICE_NOZZLES") or model._DEFAULT_PRESET_FILE)   # noqa: SLF001
    out = {"path": str(path), "packaged": not os.environ.get("AJSLICE_NOZZLES"), "sha256": None,
           "presets": [str(k) for k in model.NOZZLE_PRESETS], "error": model.PRESET_ERROR, "version": None}
    try:
        raw = path.read_bytes()
        out["sha256"] = hashlib.sha256(raw).hexdigest()
        doc = json.loads(raw.decode("utf-8"))
        out["version"] = doc.get("version") or doc.get("_version")
    except (OSError, ValueError):
        pass
    return out


# --------------------------------------------------------------------------- #
# the app's own data folder (the preset library and the ink records; read by the app and the command line)
# --------------------------------------------------------------------------- #
ENV_DATA = "AJSLICE_DATA"


def data_dir() -> Path:
    """The app's own data folder: `$AJSLICE_DATA`, else `%APPDATA%\\ajslice` (Windows), `~/Library/Application
    Support/ajslice` (macOS), `$XDG_DATA_HOME/ajslice` or `~/.local/share/ajslice`."""
    env = os.environ.get(ENV_DATA)
    if env:
        return Path(env).expanduser()
    if sys.platform.startswith("win"):
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / "ajslice"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "ajslice"
    return Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share")) / "ajslice"


def presets_dir(root: Optional[Path] = None) -> Path:
    return Path(root or data_dir()) / "presets"


def _dist_version(name: str) -> Optional[str]:
    from importlib import metadata
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def versions() -> list[tuple[str, str]]:
    """[(name, version)]: ajslice, Python, Qt, PySide6, then LIBRARIES (installed ones)."""
    import platform
    out = [("ajslice", version()), ("Python", f"{platform.python_version()} ({platform.python_implementation()}, "
                                              f"{platform.machine() or '?'})")]
    try:
        from PySide6.QtCore import qVersion
        import PySide6
        out += [("Qt", qVersion()), ("PySide6", getattr(PySide6, "__version__", "") or "—")]
    except Exception:
        pass
    for n in LIBRARIES:
        v = _dist_version(n)
        if v:
            out.append((n, v))
    return out


# --------------------------------------------------------------------------- #
# third-party licences (from the installed metadata)
# --------------------------------------------------------------------------- #
@dataclass
class DistLicence:
    name: str
    version: str
    licence: str                                     # expression / short field / classifiers, as the metadata says
    files: list = field(default_factory=list)        # [(relative name, text)]
    homepage: str = ""


def _short_licence(md) -> str:
    expr = md.get("License-Expression")
    if expr:
        return str(expr).strip()
    lic = (md.get("License") or "").strip()
    cls = [c.split("::")[-1].strip() for c in (md.get_all("Classifier") or []) if c.startswith("License ::")]
    if lic and len(lic) <= 80 and "\n" not in lic:
        return lic
    if cls:
        return "; ".join(cls) + (" (full text in the metadata)" if lic else "")
    return ("see the licence text" if lic else "not stated in the package metadata [VERIFY]")


def _licence_files(dist) -> list[tuple[str, str]]:
    """The licence texts a distribution ships in its .dist-info (PEP 639 `licenses/` or top level), or as
    License-File entries elsewhere in its RECORD; plus a long `License` metadata field."""
    out, seen = [], set()
    files = list(dist.files or [])
    info_dirs = {str(f).split("/")[0] for f in files if ".dist-info/" in str(f) or ".egg-info/" in str(f)}
    for f in files:
        s = str(f).replace("\\", "/")
        top = s.split("/")[0]
        if top not in info_dirs or not LICENCE_FILE_RE.search(Path(s).name):
            continue
        try:
            txt = Path(dist.locate_file(f)).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rel = s.split("/", 1)[1] if "/" in s else s
        if rel not in seen:
            seen.add(rel)
            out.append((rel, txt))
    for lf in dist.metadata.get_all("License-File") or []:
        if any(rel.endswith(lf) for rel in seen):
            continue
        for cand in (f"licenses/{lf}", lf):
            try:
                txt = dist.read_text(cand)
            except Exception:
                txt = None
            if txt:
                seen.add(cand)
                out.append((cand, txt))
                break
    lic = (dist.metadata.get("License") or "").strip()
    if not out and lic and (len(lic) > 80 or "\n" in lic):
        out.append(("METADATA License field", lic))
    return out


def third_party(path: Optional[Iterable[str]] = None, *, names: Optional[Iterable[str]] = None,
                with_texts: bool = True) -> list[DistLicence]:
    """Every distribution in `path` (default: this interpreter's sys.path) — or only `names` — with its licence as
    its metadata states it.  Sorted by name, ajslice itself excluded."""
    from importlib import metadata
    want = {n.lower().replace("_", "-") for n in names} if names else None
    out, seen = [], set()
    dists = metadata.distributions(path=list(path)) if path is not None else metadata.distributions()
    for d in dists:
        try:
            name = d.metadata["Name"]
        except Exception:
            continue
        if not name:
            continue
        key = name.lower().replace("_", "-")
        if key in seen or key == "ajslice" or (want is not None and key not in want):
            continue
        seen.add(key)
        md = d.metadata
        home = md.get("Home-page") or ""
        for u in md.get_all("Project-URL") or []:
            if not home and "," in u:
                home = u.split(",", 1)[1].strip()
        out.append(DistLicence(name, d.version, _short_licence(md), _licence_files(d) if with_texts else [], home))
    return sorted(out, key=lambda x: x.name.lower())


def ffmpeg_executables(path: Optional[Iterable[str]] = None) -> list[Path]:
    """The ffmpeg executables imageio-ffmpeg ships (imageio_ffmpeg/binaries/ffmpeg-*)."""
    roots = list(path) if path is not None else list(sys.path)
    found = []
    for r in roots:
        d = Path(r) / "imageio_ffmpeg" / "binaries"
        if d.is_dir():
            found += sorted(p for p in d.iterdir() if p.is_file() and p.name.lower().startswith("ffmpeg"))
    out, seen = [], set()
    for p in found:
        if p.resolve() not in seen:
            seen.add(p.resolve())
            out.append(p)
    return out


_FF_CACHE: dict = {}


def _build_tag(data: bytes) -> Optional[str]:
    """The build's version tag ('7.1-essentials_build-www.gyan.dev', '7.0.2-static'): the printable token around a
    literal anchor that starts with a version number (literal finds — a regex over ~90 MB takes seconds)."""
    for anchor in (b"gyan.dev", b"_build", b"-static"):
        i, n = data.find(anchor), 0
        while i >= 0 and n < 200:
            s, e = i, i + len(anchor)
            while s > 0 and 0x21 <= data[s - 1] <= 0x7E and i - s < 80:
                s -= 1
            while e < len(data) and 0x21 <= data[e] <= 0x7E and e - i < 80:
                e += 1
            tok = data[s:e].decode("ascii", "replace")
            if re.match(r"^\d+\.\d+", tok):
                return tok
            i, n = data.find(anchor, i + 1), n + 1
    return None


def ffmpeg_info(exe: Path) -> dict:
    """What an ffmpeg executable says about itself, read from its bytes (no need to run it, so a Windows .exe can be
    read on the Linux build host): its `configuration:` flags, the libraries' `license:` strings, the build tag.
    {"file", "bytes", "build", "configuration", "licence", "gpl", "version3", "nonfree"}."""
    exe = Path(exe)
    key = (str(exe), exe.stat().st_size if exe.is_file() else None)
    if key in _FF_CACHE:
        return _FF_CACHE[key]
    data = exe.read_bytes()
    conf = None
    for mm in re.finditer(rb"--enable-gpl[ -~]*|--disable-gpl[ -~]*", data):
        conf = mm.group(0).decode("ascii", "replace")
        break
    if conf is None:
        for mm in re.finditer(rb"(?:--(?:enable|disable)-[a-z0-9-]+[ -~]*){3,}", data):
            if b"--enable-static" in mm.group(0) or b"--disable-debug" in mm.group(0):
                conf = mm.group(0).decode("ascii", "replace")
                break
    lic = None
    lm = re.search(rb"license: ((?:L?GPL|nonfree)[ -~]{0,60})", data)
    if lm:
        lic = lm.group(1).decode("ascii", "replace").strip()
    if lic is None:
        for txt in (b"GPL version 3 or later", b"GPL version 2 or later", b"LGPL version 3 or later",
                    b"LGPL version 2.1 or later", b"nonfree and unredistributable"):
            if txt in data:
                lic = txt.decode()
                break
    tag = _build_tag(data)
    vm = re.search(r"v(\d+(?:\.\d+)+)", exe.name)
    c = conf or ""
    info = {"file": exe.name, "bytes": len(data), "version": vm.group(1) if vm else None, "build": tag,
            "configuration": conf, "licence": lic, "gpl": "--enable-gpl" in c, "version3": "--enable-version3" in c,
            "nonfree": "--enable-nonfree" in c}
    _FF_CACHE[key] = info
    return info


def ffmpeg_licence_line(info: dict) -> str:
    """'ffmpeg 7.1 (7.1-essentials_build-www.gyan.dev): GNU GPL v3 or later — configured with --enable-gpl
    --enable-version3' (from the executable's own strings)."""
    lic = info.get("licence") or "licence string not found in the executable [VERIFY]"
    if info.get("gpl") and info.get("version3"):
        word = "GNU GPL v3 or later"
    elif info.get("gpl"):
        word = "GNU GPL v2 or later"
    elif info.get("configuration") and info.get("version3"):
        word = "GNU LGPL v3 or later"
    elif info.get("configuration"):
        word = "GNU LGPL v2.1 or later"
    else:
        word = lic
    flags = " ".join(f for f in ("--enable-gpl", "--enable-version3", "--enable-nonfree")
                     if f in (info.get("configuration") or ""))
    return (f"ffmpeg {info.get('version') or '?'}" + (f" ({info['build']})" if info.get("build") else "")
            + f": {word} (its own strings: \"{lic}\"" + (f"; configured with {flags}" if flags else "") + ")")


QT_NOTICE = (
    "Qt and Qt for Python (PySide6, shiboken6) are used under the GNU Lesser General Public License v3 (their package "
    "metadata: \"{licence}\"). They are shipped unmodified as separate dynamic libraries (python\\Lib\\site-packages\\"
    "PySide6\\*.dll, *.pyd and shiboken6\\) that ajslice loads at run time; nothing is linked statically. You may "
    "replace them with your own build of the same Qt / PySide6 version. Their source code is published by The Qt "
    "Company (https://download.qt.io/official_releases/QtForPython/ and https://code.qt.io).")
FFMPEG_NOTICE = (
    "imageio-ffmpeg (BSD-2-Clause, below) bundles a separate ffmpeg executable ({file}) that ajslice runs as its own "
    "program only for Save as video. {line}. That executable is free software under the licence it states; it is "
    "not linked into ajslice. Its source code: https://ffmpeg.org/download.html (the build is identified above).")


def _licence_text_note(texts: dict) -> str:
    return "".join(f"\n----- {k} -----\n{v.strip()}\n" for k, v in texts.items())


def notices_text(dists: list[DistLicence], ffmpegs: Iterable[dict] = (), *, extra_texts: Optional[dict] = None,
                 python_licence: Optional[str] = None, title: str = "") -> str:
    """THIRD_PARTY_NOTICES.txt: a summary table, the Qt / ffmpeg notices, then every distribution's licence texts as
    its package ships them.  `extra_texts` {name: text}: licence texts fetched from their publishers by the build
    step (e.g. the LGPL v3, which the PySide6 wheel does not include)."""
    lines = [title or f"{APP_DISPLAY_NAME} {version()} (ajslice) — third-party notices", "=" * 72, "",
             "Every licence below is read from the installed package's own metadata and licence files (or, where "
             "noted, the executable's own strings) when this file was generated; nothing is typed from memory.", ""]
    if python_licence:
        lines += ["Python runtime: see python\\LICENSE.txt (the PSF licence and the licences of the libraries "
                  "CPython bundles).", ""]
    w = max([len(d.name) for d in dists] + [10])
    lines += ["Package".ljust(w) + "  Version      Licence (as the metadata states it)",
              "-" * w + "  -----------  " + "-" * 40]
    for d in dists:
        lines.append(f"{d.name.ljust(w)}  {d.version.ljust(11)}  {d.licence}")
    lines.append("")
    qt = next((d for d in dists if d.name.lower().replace("_", "-") in ("pyside6-essentials", "pyside6")), None)
    if qt is not None:
        lines += ["Qt / PySide6", "-" * 12, QT_NOTICE.format(licence=qt.licence), ""]
    for ff in ffmpegs:
        lines += ["ffmpeg (inside imageio-ffmpeg)", "-" * 30,
                  FFMPEG_NOTICE.format(file=ff.get("file"), line=ffmpeg_licence_line(ff)),
                  "configuration: " + (ff.get("configuration") or "not found [VERIFY]"), ""]
    if extra_texts:
        lines += ["Licence texts fetched from their publishers by the build step", "-" * 60,
                  _licence_text_note(extra_texts), ""]
    lines += ["", "Licence texts, per package", "=" * 26]
    for d in dists:
        lines += ["", f"### {d.name} {d.version} — {d.licence}" + (f" — {d.homepage}" if d.homepage else "")]
        if not d.files:
            lines.append("(no licence file in this package's metadata)")
        for rel, txt in d.files:
            lines += [f"----- {rel} -----", txt.rstrip(), ""]
    return "\n".join(lines).rstrip() + "\n"


def notices_file() -> Optional[Path]:
    """THIRD_PARTY_NOTICES.txt of a built bundle (next to the app folder), if there is one."""
    for p in (ROOT.parent / NOTICES_NAME, ROOT / NOTICES_NAME):
        if p.is_file():
            return p
    return None


# --------------------------------------------------------------------------- #
# What's new
# --------------------------------------------------------------------------- #
_HEAD = re.compile(r"^##\s+(?:\[?v?(?P<ver>\d+(?:\.\d+){1,3}[A-Za-z0-9.+-]*)\]?)?(?P<rest>.*)$")


def changelog_sections(text: Optional[str] = None) -> list[tuple[Optional[str], str, str]]:
    """[(version or None, heading, body)] of docs/CHANGELOG.md, newest first (the file's order)."""
    if text is None:
        try:
            text = CHANGELOG.read_text(encoding="utf-8")
        except OSError:
            return []
    out: list = []
    cur = None
    buf: list[str] = []
    for line in text.splitlines():
        m = _HEAD.match(line) if line.startswith("## ") else None
        if m:
            if cur is not None:
                out.append((cur[0], cur[1], "\n".join(buf).strip()))
            cur = (m.group("ver"), line[3:].strip())
            buf = []
        elif cur is not None:
            buf.append(line)
    if cur is not None:
        out.append((cur[0], cur[1], "\n".join(buf).strip()))
    return out


def changelog_section(ver: Optional[str] = None, text: Optional[str] = None) -> tuple[str, str, bool]:
    """(heading, markdown body, exact) of the section for `ver` (default: this version); the newest section with
    exact=False when the changelog has none for it; ("", "", False) without a changelog."""
    ver = ver or version()
    secs = changelog_sections(text)
    for v, h, b in secs:
        if v and v == ver:
            return h, b, True
    for v, h, b in secs:
        if v and v.split(".")[:2] == ver.split(".")[:2] and v.split(".")[:2] != ["0", "0"]:
            return h, b, False
    if secs:
        return secs[0][1], secs[0][2], False
    return "", "", False


def whats_new_due(last_seen: Optional[str], current: Optional[str] = None) -> bool:
    """True once after an update: the version last shown differs from this one (a first start of v1.1 after v1.0,
    which stored none, counts as an update)."""
    current = current or version()
    return str(last_seen or "") != current


# --------------------------------------------------------------------------- #
# update check (opt-in; reads a feed, never downloads)
# --------------------------------------------------------------------------- #
def version_tuple(v: str) -> tuple:
    """'1.10.2' → (1, 10, 2, 1, ''); a pre-release ('1.1.0rc1', '1.1.0-beta') sorts before the release."""
    s = str(v).strip().lstrip("vV")
    m = re.match(r"^(\d+(?:\.\d+)*)(.*)$", s)
    if not m:
        return (-1,)
    nums = [int(x) for x in m.group(1).split(".")]
    while len(nums) < 3:
        nums.append(0)
    pre = m.group(2).strip(".-+ ")
    return (*nums, 0 if pre else 1, pre)


@dataclass
class UpdateInfo:
    current: str
    latest: str
    newer: bool
    notes_url: str = ""
    download_url: str = ""
    date: str = ""
    feed: str = ""

    def message(self) -> str:
        if not self.newer:
            return f"{APP_DISPLAY_NAME} {self.current} is the newest version (feed: {self.latest})"
        return f"{APP_DISPLAY_NAME} {self.latest} is available (you have {self.current})"


def parse_feed(data: Any, current: Optional[str] = None, feed: str = "") -> UpdateInfo:
    """A release feed → UpdateInfo.  Accepted shapes ([ASSUMED] — the maintainer picks the feed; docs/INSTALL.md):
      {"latest": {"version": "1.1.1", "notes_url": "...", "download_url": "...", "date": "2026-11-20"}}
      {"version": "1.1.1", "notes_url": ..., "download_url": ...}
      {"releases": [{"version": ...}, ...]}                     (the highest version wins)
      a GitHub "releases/latest" API answer {"tag_name": "v1.1.1", "html_url": ...}
    Only http(s) links are kept.  Raises ValueError for anything else."""
    current = current or version()
    if isinstance(data, (bytes, str)):
        data = json.loads(data)
    if not isinstance(data, dict):
        raise ValueError("the feed is not a JSON object")
    cands = []
    if isinstance(data.get("releases"), list):
        cands = [r for r in data["releases"] if isinstance(r, dict)]
    elif isinstance(data.get("latest"), dict):
        cands = [data["latest"]]
    else:
        cands = [data]
    best = None
    for r in cands:
        v = r.get("version") or r.get("tag_name")
        if not v:
            continue
        if best is None or version_tuple(v) > version_tuple(best.get("version") or best.get("tag_name")):
            best = r
    if best is None:
        raise ValueError("the feed names no version")
    latest = str(best.get("version") or best.get("tag_name")).strip().lstrip("vV")

    def link(*keys) -> str:
        for k in keys:
            u = best.get(k)
            if isinstance(u, str) and urllib.parse.urlparse(u).scheme in ("http", "https"):
                return u
        return ""
    return UpdateInfo(current, latest, version_tuple(latest) > version_tuple(current),
                      link("notes_url", "release_notes", "html_url"), link("download_url", "download", "html_url"),
                      str(best.get("date") or best.get("published_at") or "")[:10], feed)


def check_for_update(url: str, current: Optional[str] = None, *, timeout: float = UPDATE_TIMEOUT_S,
                     errors: Optional[list] = None) -> Optional[UpdateInfo]:
    """Read the feed at `url` (http, https or file) once — `timeout` s, no retries, at most FEED_MAX_BYTES — and say
    whether a newer version exists.  None on ANY failure (silent; `errors` collects the reason for a *Check now*).
    Never downloads anything else."""
    try:
        u = (url or "").strip()
        if not u:
            raise ValueError("no feed URL set")
        scheme = urllib.parse.urlparse(u).scheme.lower()
        if scheme not in ("http", "https", "file"):
            raise ValueError(f"the feed URL must be http(s):// or file:// (got {scheme or 'no scheme'})")
        req = urllib.request.Request(u, headers={"User-Agent": f"ajslice/{current or version()} update-check",
                                                "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:      # noqa: S310 — scheme checked above
            data = r.read(FEED_MAX_BYTES + 1)
        if len(data) > FEED_MAX_BYTES:
            raise ValueError(f"the feed is larger than {FEED_MAX_BYTES // 1024} KB — not a release feed")
        return parse_feed(data, current, u)
    except Exception as e:                                       # silent by design
        if errors is not None:
            errors.append(f"{e.__class__.__name__}: {e}")
        return None


def check_due(last_iso: Optional[str], *, every_h: float = 24.0, now: Optional[dt.datetime] = None) -> bool:
    """The automatic check runs at most once a day [ASSUMED] (a *Check now* is always allowed)."""
    if not last_iso:
        return True
    try:
        last = dt.datetime.fromisoformat(str(last_iso))
    except ValueError:
        return True
    now = now or dt.datetime.now(last.tzinfo)
    return (now - last).total_seconds() >= every_h * 3600.0
