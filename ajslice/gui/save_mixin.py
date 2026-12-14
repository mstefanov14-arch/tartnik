"""The main window's two save paths, kept apart from `window.py` (its size limit; 1.9): a file the user names
(`save_bytes`) and a plan saved to the library (`save_to_library`).  A mixin of `MainWindow`: it uses the window's
`dialogs`, `prefs`, `toast`, `library`, `bg`, `ps`, `_save_sheet` and `_start_dir`."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from ..services import helpers as H


class SaveMixin:
    def save_bytes(self, data: bytes, name: str, filt: str, kind: str = "export",
                   rename: Optional[Callable[[str], tuple]] = None) -> Optional[Path]:
        """Ask where, then write `data`.  `rename(stem) -> (bytes | None, why, legal stem)`: a file whose name is its
        command (a .lsp, a band zip) is written again for the name typed in the dialog; a name that cannot be a
        command is refused with the reason and the dialog offered once more with the legal form."""
        start = str(Path(self._start_dir(kind)) / name)
        for attempt in range(2):
            p = self.dialogs.save_path(f"Save {name}", start, filt)
            if not p:
                return None
            path = Path(p)
            if rename is None or path.stem == Path(name).stem:
                break
            new, why, legal = rename(path.stem)
            if new is not None:
                data = new
                break
            legal_name = legal + (path.suffix or Path(name).suffix)
            self.toast("fail", f"{path.name} not saved: the file name is the command typed in AutoCAD — {why}. "
                               f"Try {legal_name}.")
            if attempt:
                return None
            start = str(path.with_name(legal_name))
        try:
            path.write_bytes(data)
        except Exception as exc:
            self.toast("fail", f"Could not save {path.name}: {exc}")
            return None
        self.prefs.set_last_dir(kind, path.parent)
        self.toast("ok", f"Saved {path.name}", folder=path)
        return path

    def save_to_library(self, category: str, name: str, notes: str) -> None:
        ps = self.ps
        if ps is None:
            return
        root = self.library.root_path()
        forms = [f for f in (self.library.save_form, getattr(self._save_sheet, "form", None)) if f is not None]
        for f in forms:
            f.set_busy(True)

        def work():
            png = None
            if ps.plan.n_layers:
                try:
                    from ..preview.frames import LayerSweep
                    png = LayerSweep(ps.plan, layer_status=ps.statuses or None).contact_sheet(12)
                except Exception:
                    png = None
            return H.save_to_library(ps.plan, ps.summary or {}, root, category, name, notes, png)

        def done(res) -> None:
            vdir, errs = res
            for f in forms:
                f.set_busy(False)
                f.msg.setText("\n".join(f"note: {e}" for e in errs))
            if vdir:
                self.toast("ok", f"Saved {vdir}", folder=Path(vdir))
                self.prefs.set("library/root", str(root))
                try:
                    v = int(Path(vdir).name.lstrip("v"))
                except ValueError:
                    v = None
                self.library.refresh(select=(category, name, v) if v else None)
                if self._save_sheet is not None:
                    self._save_sheet.close_sheet()
            else:
                self.toast("fail", "save failed — " + "; ".join(errs))

        def fail(exc) -> None:
            for f in forms:
                f.set_busy(False)
            self.toast("fail", f"save failed: {exc}")
        self.bg.submit("library", work, on_done=done, on_error=fail)
