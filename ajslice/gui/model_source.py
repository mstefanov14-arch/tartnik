"""
ajslice.gui.model_source — the window's model as a file the multi-material tool can read (Qt-free; background work).

The multi-material sheet and the material map read a mesh FILE, as `ajslice multi` does.  The window's model is not
always one: a model turned with *Turn it* lives in memory (its file is the unturned model), a model opened from a
project's embedded copy may have no file where it came from, and a model made in the app was never saved.
`model_file` gives the file that holds the model as it is on screen:

* a model read from a file that is still there and unchanged (its SHA-256) — that file itself;
* an embedded copy — its bytes, verbatim, under the model's own name (the same reading as the file it came from);
* a turned model, or any other model held in memory — its mesh written as a binary STL, named after the model.

Written files go into a new temporary folder the caller gives (never into a folder of the user's).  An optimized design
is not handled here: the sheet writes it as Export writes it (`multimat_sheet.prepare_design_stl`).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

#: the kinds of model `model_file` tells apart, and the words the sheet says for each
KIND_WORDS = {"file": "the file as opened", "turned": "the model as turned on screen",
              "embedded": "the project's copy of the model", "memory": "the model held in the window"}


@dataclass
class ModelFile:
    path: Path
    kind: str                       # "file" | "turned" | "embedded" | "memory"
    name: str                       # the model's name (the file name the command line is shown)
    written: bool                   # True: written here (a temporary file), False: the user's own file


def _sha256_file(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_name(name: str, suffix: str = ".stl") -> str:
    """A file name from the model's name: its stem kept, characters a file name cannot hold replaced."""
    stem = Path(str(name or "model")).stem or "model"
    stem = "".join(ch if ch.isalnum() or ch in " ._-()+" else "_" for ch in stem).strip() or "model"
    return stem + suffix


def model_kind(model: Any) -> str:
    """Which kind of model the window holds (see the module doc), without reading or writing anything."""
    if getattr(model, "pose", None) is not None:
        return "turned"
    if getattr(model, "_g3_bytes", None) is not None:
        p = Path(str(getattr(model, "path", "") or ""))
        return "file" if p.is_file() else "embedded"
    if getattr(model, "unsaved", False):
        return "memory"
    p = Path(str(getattr(model, "path", "") or ""))
    return "file" if p.is_file() else "memory"


def model_file(model: Any, folder: Optional[Path] = None) -> ModelFile:
    """The file that holds `model` as it is on screen (a `stl_panel.ModelState`).  A file is written only when the
    model has none (into `folder`, made by the caller; a new temporary folder when None).  Background work."""
    kind = model_kind(model)
    path = Path(str(getattr(model, "path", "") or ""))
    disp = str(getattr(model, "disp", "") or path.name or "model")
    sha = str(getattr(model, "sha", "") or "")
    if kind == "file":
        try:
            same = not sha or _sha256_file(path) == sha
        except OSError:
            same = False
        if same:
            return ModelFile(path, "file", path.name, False)
        kind = "embedded" if getattr(model, "_g3_bytes", None) is not None else "memory"   # changed on disk since
    if folder is None:
        import tempfile
        folder = Path(tempfile.mkdtemp(prefix="ajslice_mm_model_"))
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    blob = getattr(model, "_g3_bytes", None)
    if kind == "embedded" and blob is not None:
        suffix = Path(disp).suffix.lower() or ".stl"
        out = folder / _safe_name(disp, suffix)
        out.write_bytes(bytes(blob))
        return ModelFile(out, "embedded", out.name, True)
    name = _safe_name(f"{Path(disp).stem} (turned)" if kind == "turned" else disp)
    out = folder / name
    mesh = getattr(model, "mesh", None)
    if mesh is None:
        raise ValueError(f"the model {disp} holds no mesh")
    data = mesh.export(file_type="stl")
    out.write_bytes(data if isinstance(data, (bytes, bytearray)) else bytes(data))
    return ModelFile(out, kind, out.name, True)


__all__ = ["ModelFile", "model_file", "model_kind", "KIND_WORDS"]
