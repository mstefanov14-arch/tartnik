"""
ajslice.library.repo — versioned structure library on disk.

Layout::

    root/
      manifest.json                 (rebuilt by StructureLibrary.manifest())
      <category>/<name>/vNN/
          design.json               ProcessProfile + provenance + plan summary (+ SliceResult.summary()) + notes
          <emitted files…>          .lsp / .dxf / run sheet / plan.json (copied in)
          preview.png               contact sheet (optional)
          SHA256SUMS.txt            sha256 of every file in the version folder

Versions are append-only: ``add()`` always creates the next ``vNN`` and never
touches an existing one (the group's "frozen versions" convention).  ``verify()`` re-hashes a version against its SHA256SUMS.txt,
so an edit made outside the library is detected, not prevented.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from ..model import BuildPlan, Flag, profile_asdict, read_record_value, record_dict
from ..rules.constraints import summarize, validate_name

DEFAULT_CATEGORIES: tuple[str, ...] = ("pads", "walls", "pillars", "lattices", "demos", "sliced")
_VERSION_RE = re.compile(r"^v(\d{2,})$")
_DESIGN = "design.json"
_PREVIEW = "preview.png"
_SUMS = "SHA256SUMS.txt"
_MANIFEST = "manifest.json"


class LibraryError(ValueError):
    """Bad name/category or a missing design."""


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _flag_dict(f: Flag) -> dict[str, Any]:
    return dict(severity=f.severity.value, code=f.code, message=f.message, k=f.k,
                xy_mm=list(f.xy_mm) if f.xy_mm else None, feature_id=f.feature_id,
                feature_ids=list(getattr(f, "feature_ids", ()) or ()))


def plan_summary(plan: BuildPlan, max_flags: int = 200) -> dict[str, Any]:
    """JSON-safe summary of a BuildPlan (no geometry)."""
    worst = [f for f in plan.flags if f.severity.value != "info"]
    return dict(
        name=plan.name,
        n_layers=plan.n_layers,
        n_columns=len(plan.columns),
        n_paths=len(plan.paths),
        passes=plan.passes,
        predicted_features=plan.predicted_features(),
        cal_box_mm=plan.cal_box_mm,
        worst_flag=plan.worst_flag().value,
        flags_summary=summarize(plan.flags),
        flags=[_flag_dict(f) for f in worst[:max_flags]],
        n_flags=len(plan.flags),
        source_stl=Path(plan.source_stl).name if plan.source_stl else None,
        scale_note=plan.scale_note,
        layer_height_um=plan.profile.layer_height_um,
        height_um=plan.n_layers * plan.profile.layer_height_um,
    )


def _version_num(folder: Path) -> Optional[int]:
    m = _VERSION_RE.match(folder.name)
    return int(m.group(1)) if m and folder.is_dir() else None


# --------------------------------------------------------------------------- #
# the library
# --------------------------------------------------------------------------- #
class StructureLibrary:
    """Append-only, versioned store of emitted designs.

    >>> lib = StructureLibrary(Path("library"))
    >>> vdir = lib.add(plan, [lsp_path], category="pillars", name="tilt_sweep", notes="first run")
    """

    def __init__(self, root: Path | str, categories: Iterable[str] = DEFAULT_CATEGORIES,
                 create: bool = True) -> None:
        self.root = Path(root).expanduser()
        self.categories = tuple(categories)
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
            for c in self.categories:
                (self.root / c).mkdir(exist_ok=True)

    # ------------------------------------------------------------ validation
    def _check_category(self, category: str) -> str:
        probs = validate_name(category)
        if probs:
            raise LibraryError("category " + "; ".join(probs))
        return category

    def _check_name(self, name: str) -> str:
        probs = validate_name(name)
        if probs:
            raise LibraryError("design name " + "; ".join(probs))
        return name

    # --------------------------------------------------------------- lookups
    def _design_dir(self, category: str, name: str) -> Path:
        return self.root / self._check_category(category) / self._check_name(name)

    def versions(self, category: str, name: str) -> list[int]:
        d = self._design_dir(category, name)
        if not d.is_dir():
            return []
        return sorted(v for v in (_version_num(p) for p in d.iterdir()) if v is not None)

    def next_version(self, category: str, name: str) -> int:
        vs = self.versions(category, name)
        return (vs[-1] + 1) if vs else 1

    @staticmethod
    def version_dirname(version: int) -> str:
        return f"v{version:02d}"

    # ------------------------------------------------------------------- add
    def add(self, plan: BuildPlan, files: list[Path | str], category: str, name: str,
            notes: str = "", preview_png: Optional[bytes] = None,
            extra: Optional[dict[str, Any]] = None, summary: Optional[dict[str, Any]] = None) -> Path:
        """Create ``root/<category>/<name>/vNN/`` (next free NN), copy ``files``
        in, write design.json, preview.png and SHA256SUMS.txt; refresh the
        manifest.  Returns the new version folder.  Existing versions are
        never modified.  ``summary`` (``SliceResult.summary()``) is stored in
        design.json when given."""
        category = self._check_category(category)
        name = self._check_name(name)
        version = self.next_version(category, name)
        vdir = self.root / category / name / self.version_dirname(version)
        if vdir.exists():                               # should be impossible, but never overwrite
            raise LibraryError(f"{vdir} already exists")
        vdir.mkdir(parents=True)
        copied: list[str] = []
        for f in files:
            src = Path(f)
            if not src.is_file():
                raise LibraryError(f"file not found: {src}")
            dst = vdir / src.name
            if dst.exists():
                raise LibraryError(f"duplicate file name in version: {src.name}")
            shutil.copy2(src, dst)
            copied.append(dst.name)
        if preview_png:
            (vdir / _PREVIEW).write_bytes(preview_png)
        design = dict(
            schema="ajslice.design/1",
            category=category, name=name, version=version,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            notes=notes,
            profile=record_dict(profile_asdict(plan.profile)),
            provenance=plan.profile.provenance_lines(),
            plan=plan_summary(plan),
            files=copied,
            preview=_PREVIEW if preview_png else None,
        )
        if summary:
            design["summary"] = summary
        if extra:
            design["extra"] = extra
        (vdir / _DESIGN).write_text(json.dumps(design, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        self._write_sums(vdir)
        self.manifest()
        return vdir

    @staticmethod
    def _write_sums(vdir: Path) -> None:
        lines = []
        for p in sorted(vdir.iterdir()):
            if p.is_file() and p.name != _SUMS:
                lines.append(f"{sha256_file(p)}  {p.name}")
        (vdir / _SUMS).write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ------------------------------------------------------------- read side
    def _entry(self, vdir: Path) -> Optional[dict[str, Any]]:
        dj = vdir / _DESIGN
        if not dj.is_file():
            return None
        try:
            d = json.loads(dj.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        plan = d.get("plan", {})
        prof = d.get("profile", {})
        oh = (d.get("summary") or {}).get("overhang") or {}
        return dict(
            category=d.get("category", vdir.parent.parent.name),
            name=d.get("name", vdir.parent.name),
            version=d.get("version", _version_num(vdir)),
            created_at=d.get("created_at"),
            notes=d.get("notes", ""),
            n_layers=plan.get("n_layers"), n_columns=plan.get("n_columns"), n_paths=plan.get("n_paths"),
            passes=plan.get("passes"), predicted_features=plan.get("predicted_features"),
            worst_flag=plan.get("worst_flag"), source_stl=plan.get("source_stl"),
            nozzle_um=prof.get("nozzle_um"),
            **record_dict({"arc_diameter_um": read_record_value(prof, "arc_diameter_um")}),   # the record's key
            layer_height_um=prof.get("layer_height_um"), critical_angle_deg=prof.get("critical_angle_deg"),
            overhang_fraction=oh.get("fraction_below"),
            files=d.get("files", []), preview=d.get("preview"),
            path=str(vdir),
        )

    def _iter_version_dirs(self, category: Optional[str] = None):
        cats = [self.root / category] if category else sorted(p for p in self.root.iterdir() if p.is_dir())
        for cdir in cats:
            if not cdir.is_dir():
                continue
            for ddir in sorted(p for p in cdir.iterdir() if p.is_dir()):
                for vdir in sorted(ddir.iterdir(), key=lambda p: _version_num(p) or 0):
                    if _version_num(vdir) is not None:
                        yield vdir

    def list(self, category: Optional[str] = None, latest_only: bool = False) -> list[dict[str, Any]]:
        """Flat list of version entries (dicts) — newest version last per design."""
        out: list[dict[str, Any]] = []
        for vdir in self._iter_version_dirs(category):
            e = self._entry(vdir)
            if e:
                out.append(e)
        if latest_only:
            best: dict[tuple[str, str], dict[str, Any]] = {}
            for e in out:
                key = (e["category"], e["name"])
                if key not in best or (e["version"] or 0) > (best[key]["version"] or 0):
                    best[key] = e
            out = sorted(best.values(), key=lambda e: (e["category"], e["name"]))
        return out

    def get(self, category: str, name: str, version: Optional[int] = None) -> dict[str, Any]:
        """Full design.json plus absolute file paths.  version=None → latest."""
        vs = self.versions(category, name)
        if not vs:
            raise LibraryError(f"no design {category}/{name}")
        if version is None:
            version = vs[-1]
        if version not in vs:
            raise LibraryError(f"{category}/{name} has no version {version} (have {vs})")
        vdir = self.root / category / name / self.version_dirname(version)
        d = json.loads((vdir / _DESIGN).read_text(encoding="utf-8"))
        d["path"] = str(vdir)
        d["file_paths"] = [str(vdir / f) for f in d.get("files", [])]
        d["preview_path"] = str(vdir / _PREVIEW) if (vdir / _PREVIEW).is_file() else None
        d["sums_path"] = str(vdir / _SUMS) if (vdir / _SUMS).is_file() else None
        d["versions"] = vs
        return d

    def verify(self, category: str, name: str, version: Optional[int] = None) -> list[str]:
        """Re-hash a version against SHA256SUMS.txt; returns a list of problems (empty = intact)."""
        d = self.get(category, name, version)
        vdir = Path(d["path"])
        problems: list[str] = []
        sums = vdir / _SUMS
        if not sums.is_file():
            return [f"{vdir}: no {_SUMS}"]
        for line in sums.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, fname = line.split(None, 1)
            fp = vdir / fname.strip()
            if not fp.is_file():
                problems.append(f"missing {fname}")
            elif sha256_file(fp) != digest:
                problems.append(f"hash mismatch {fname}")
        return problems

    # -------------------------------------------------------------- manifest
    def manifest(self) -> Path:
        """Rebuild root/manifest.json from the folder tree and return its path."""
        entries = self.list()
        doc = dict(schema="ajslice.manifest/1", root=str(self.root),
                   generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   categories=sorted({*self.categories, *(e["category"] for e in entries)}),
                   n_designs=len({(e["category"], e["name"]) for e in entries}),
                   n_versions=len(entries), entries=entries)
        path = self.root / _MANIFEST
        path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    # ---------------------------------------------------------------- search
    def search(self, text: str, category: Optional[str] = None) -> list[dict[str, Any]]:
        """Case-insensitive substring match over name, category, notes, source
        STL, file names and worst flag; every word in ``text`` must match."""
        words = [w.lower() for w in text.split() if w.strip()]
        if not words:
            return self.list(category)
        hits = []
        for e in self.list(category):
            hay = " ".join(str(e.get(k) or "") for k in
                           ("name", "category", "notes", "source_stl", "worst_flag")) + " " + " ".join(e["files"])
            hay = hay.lower()
            if all(w in hay for w in words):
                hits.append(e)
        return hits


__all__ = ["StructureLibrary", "LibraryError", "DEFAULT_CATEGORIES", "plan_summary", "sha256_file"]
