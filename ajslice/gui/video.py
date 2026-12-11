"""
ajslice.gui.video — *Save as video…* of Watch it print (v1.1 Phase 1, module; design specification A4).

process rule: "Video export is fine, sure".

The playback over a chosen layer range becomes an MP4 (H.264, `imageio-ffmpeg`) or a GIF, at a chosen size, frame rate
and speed.  The frames are drawn by the SAME views and the SAME clock as the live playback (`playback.frame_schedule`:
one constant on-screen speed, each layer ending on a frame with it complete, runs of identical layers skipped when
asked) — the panes are laid out at the video's size for the render, then put back.  The layer timelines are measured
in a worker thread; the render runs on the UI thread with a progress bar and Cancel.  The file is written to
`<name>.part.<ext>` and renamed when complete; a cancelled render leaves nothing.
"""
from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import playback as PB

log = logging.getLogger("ajslice.gui")

SIZES = ((1280, 720), (1920, 1080), (960, 540), (640, 360))
FPS = (30, 24, 15, 10)
VIEWS = (("split", "Split 2D | 3D"), ("layer", "Layer 2D"), ("build", "Build-up 3D"))
#: a GIF holds every frame in memory until it is written — longer runs go to MP4 (ours)
GIF_MAX_FRAMES = 1500


@dataclass
class VideoSettings:
    k0: int
    k1: int
    width: int = 1280
    height: int = 720
    fps: int = 30
    speed: float = 4.0
    fmt: str = "mp4"                   # "mp4" | "gif"
    view: str = "split"                # "split" | "layer" | "build"
    skip: bool = True


def measure_layers(plan: Any, k0: int, k1: int, skip: bool, cancel: Optional[Callable[[], bool]] = None,
                   progress: Optional[Callable[[int, int], None]] = None) -> list[tuple[int, float]]:
    """[(k, timeline length µm)] of the layers the playback prints from k0 to k1 — a run of layers identical to the
    one before it is left out when `skip` (it "plays once, then jumps").  Qt-free (a worker thread)."""
    out: list[tuple[int, float]] = []
    prev_sig = None
    n = max(0, int(k1) - int(k0) + 1)
    for i, k in enumerate(range(int(k0), int(k1) + 1)):
        if cancel is not None and cancel():
            break
        strokes, _src, _err = PB.sequence(plan, k)
        sig = PB.layer_signature(strokes) if skip else None
        if progress is not None:
            progress(i + 1, n)
        if skip and out and sig == prev_sig and k != int(k1):
            continue
        prev_sig = sig
        out.append((k, float(PB.Timeline(strokes).total)))
    return out


def frame_step_um(um_per_px: float, speed: float, fps: int) -> float:
    """µm the marker moves per video frame: the live playback's on-screen speed (PRINT_PX_PER_S × speed) at the
    video's own µm per pixel."""
    return PB.PRINT_PX_PER_S * float(speed) / float(fps) * float(um_per_px)


def qimage_rgb(img: QtGui.QImage) -> np.ndarray:
    """A QImage as an (h, w, 3) uint8 array."""
    img = img.convertToFormat(QtGui.QImage.Format.Format_RGB888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    arr = np.frombuffer(img.constBits(), dtype=np.uint8, count=bpl * h).reshape(h, bpl)
    return np.ascontiguousarray(arr[:, :w * 3].reshape(h, w, 3))


class Renderer:
    """Renders the workspace's playback into a video (UI thread; `step()` renders one frame)."""

    def __init__(self, ws, settings: VideoSettings, path: Path) -> None:
        self.ws, self.cfg, self.path = ws, settings, Path(path)
        self.part = self.path.with_name(f"{self.path.stem}.part{self.path.suffix}")   # the format stays readable
        self.frames: list[tuple[int, float]] = []
        self.i = 0
        self.writer = None
        self.cancelled = False
        self.error: Optional[str] = None
        self._saved: Optional[dict] = None

    # -------------------------------------------------------------- the panes at the video's size
    def _panes(self) -> list[tuple[QtWidgets.QWidget, int, int]]:
        ws, W, H = self.ws, int(self.cfg.width), int(self.cfg.height)
        if self.cfg.view == "split" and ws.gl.ok:
            half = (W - 1) // 2
            return [(ws.layer_view, 0, half), (ws.build_view, W - half, half)]
        if self.cfg.view == "build" and ws.gl.ok:
            return [(ws.build_view, 0, W)]
        return [(ws.layer_view, 0, W)]

    def begin(self, layers: list[tuple[int, float]]) -> int:
        """Lay the panes out at the video's size, plan the frames, open the writer; returns the frame count."""
        import imageio.v2 as iio
        ws = self.ws
        self._saved = dict(mode=ws.mode(), k=ws.layer(), print=ws.print_mode(), s=ws._ps,
                           speed=ws._pspeed, geo=[(w, w.geometry()) for w in (ws.layer_view, ws.build_view)])
        ws.print_play(False)
        if not ws.print_mode():
            ws.set_print_mode(True)
        want = self.cfg.view if (self.cfg.view == "layer" or ws.gl.ok) else "layer"
        ws.set_mode(want)
        H = int(self.cfg.height)
        for w, x, wd in self._panes():
            w.setGeometry(x, 0, wd, H)
        ws.layer_view.set_top_margin(8)                  # no floating toolbar over a video frame
        ws.printbar.hide()
        QtWidgets.QApplication.processEvents()
        ws.layer_view.fit()
        QtWidgets.QApplication.processEvents()
        step = frame_step_um(ws.um_per_px(), self.cfg.speed, self.cfg.fps)
        self.frames = PB.frame_schedule(layers, step) if layers else []
        if self.cfg.fmt == "gif" and len(self.frames) > GIF_MAX_FRAMES:
            raise ValueError(f"{len(self.frames):,} frames is too long for a GIF (≤ {GIF_MAX_FRAMES:,}) — save an MP4, "
                             "a shorter range or a higher speed")
        self.part.parent.mkdir(parents=True, exist_ok=True)
        if self.cfg.fmt == "gif":
            self.writer = iio.get_writer(str(self.part), format="GIF", mode="I", duration=1000.0 / self.cfg.fps,
                                         loop=0)
        else:
            self.writer = iio.get_writer(str(self.part), format="FFMPEG", fps=int(self.cfg.fps), codec="libx264",
                                         quality=7, macro_block_size=8, pixelformat="yuv420p")
        return len(self.frames)

    def grab(self) -> np.ndarray:
        W, H = int(self.cfg.width), int(self.cfg.height)
        img = QtGui.QImage(W, H, QtGui.QImage.Format.Format_RGB32)
        from . import tokens as T
        img.fill(QtGui.QColor(T.palette(self.ws.theme)["border"][:7]))
        p = QtGui.QPainter(img)
        for w, x, _wd in self._panes():
            p.drawPixmap(x, 0, w.grab())
        p.end()
        return qimage_rgb(img)

    def step(self) -> bool:
        """Render the next frame; False when done (or cancelled / failed)."""
        if self.cancelled or self.error or self.i >= len(self.frames):
            return False
        k, s = self.frames[self.i]
        ws = self.ws
        try:
            if k != ws._pk or ws.layer() != k:
                ws._apply_layer(k)
                ws.printbar.hide()
                if ws._pcov_on:
                    ws.coverage_now()                    # each layer's coverage, at once (never "computing…")
            ws._ps = min(float(s), ws._ptl.total if ws._ptl is not None else float(s))
            ws._print_apply()
            self.writer.append_data(self.grab())
        except Exception as exc:
            log.exception("video frame %s", self.i)
            self.error = f"{exc.__class__.__name__}: {exc}"
            return False
        self.i += 1
        return self.i < len(self.frames)

    def finish(self) -> Optional[Path]:
        """Close the writer, put the panes back; the file when it is complete (else nothing is left)."""
        ok = not self.cancelled and not self.error and self.i >= len(self.frames) and bool(self.frames)
        try:
            if self.writer is not None:
                self.writer.close()
        except Exception as exc:
            log.exception("video writer")
            self.error = self.error or f"{exc.__class__.__name__}: {exc}"
            ok = False
        self.writer = None
        self._restore()
        if ok:
            os.replace(self.part, self.path)
            return self.path
        try:
            if self.part.exists():
                self.part.unlink()                 # our own partial file — never the user's
        except OSError:
            pass
        return None

    def _restore(self) -> None:
        sv, ws = self._saved, self.ws
        if not sv:
            return
        for w, g in sv["geo"]:
            w.setGeometry(g)
        try:
            ws.set_mode(sv["mode"])
            if not sv["print"]:
                ws.set_print_mode(False)
            ws.set_layer(sv["k"])
            if ws.print_mode() and ws._ptl is not None:
                ws._ps = min(sv["s"], ws._ptl.total)
                ws._print_apply()
        finally:
            ws._layout_stage()
            ws.layer_view.fit()


def render_video(ws, settings: VideoSettings, path: Path, *, progress: Optional[Callable[[int, int], None]] = None,
                 cancel: Optional[Callable[[], bool]] = None) -> Optional[Path]:
    """The whole render, synchronously (tests, scripts): measure the layers, render every frame, write the file."""
    layers = measure_layers(ws.pd.plan, settings.k0, settings.k1, settings.skip, cancel=cancel)
    r = Renderer(ws, settings, path)
    n = r.begin(layers)
    while r.step():
        if progress is not None:
            progress(r.i, n)
        if cancel is not None and cancel():
            r.cancelled = True
            break
        QtWidgets.QApplication.processEvents()
    out = r.finish()
    if r.error:
        raise RuntimeError(r.error)
    return out


# --------------------------------------------------------------------------- #
# the sheet
# --------------------------------------------------------------------------- #
def make_video_sheet(ws, host=None):
    """Save as video…: range, view, size, frame rate, speed, format; the frame count before the render; progress and
    Cancel during it — a `sheets.Sheet` over `host` (the window's central widget) or over the workspace itself."""
    from .sheets import Sheet
    from .widgets import Banner, Button, NumberField, ParamRow, label

    class VideoSheetImpl(Sheet):
        saved = QtCore.Signal(str)

        def __init__(self) -> None:
            super().__init__(host or ws, "Save as video", width=640,
                             subtitle="Watch it print over a range of layers, as MP4 or GIF — the same playback, "
                                      "one constant speed.")
            self.ws = ws
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ajslice-video")
            self._fut = None
            self._layers: Optional[list] = None
            self._lkey = None
            self._cancel = False
            self.renderer: Optional[Renderer] = None
            n = ws.pd.n if ws.pd is not None else 1
            grid = QtWidgets.QGridLayout()
            grid.setHorizontalSpacing(16)
            grid.setVerticalSpacing(6)
            self.k0 = NumberField(minimum=0, maximum=max(n - 1, 0), step=1, integer=True, value=ws.layer())
            self.k1 = NumberField(minimum=0, maximum=max(n - 1, 0), step=1, integer=True, value=ws.watch_end())
            for f in (self.k0, self.k1):
                f.valueEdited.connect(lambda _v: self._changed())
            grid.addWidget(ParamRow("v_k0", "From layer", self.k0, field_w=110), 0, 0)
            grid.addWidget(ParamRow("v_k1", "To layer", self.k1, field_w=110), 0, 1)
            self.view = QtWidgets.QComboBox()
            for key, txt in VIEWS:
                if key != "layer" and not ws.gl.ok:
                    continue
                self.view.addItem(txt, key)
            i = self.view.findData(ws.mode() if ws.mode() in ("split", "layer", "build") else "split")
            self.view.setCurrentIndex(max(0, i))
            self.view.currentIndexChanged.connect(lambda _i: self._changed())
            grid.addWidget(ParamRow("v_view", "View", self.view, field_w=150), 1, 0)
            self.size = QtWidgets.QComboBox()
            for w, h in SIZES:
                self.size.addItem(f"{w} × {h}", (w, h))
            self.size.currentIndexChanged.connect(lambda _i: self._changed())
            grid.addWidget(ParamRow("v_size", "Size (px)", self.size, field_w=150), 1, 1)
            self.fps = QtWidgets.QComboBox()
            for f in FPS:
                self.fps.addItem(f"{f} fps", f)
            self.fps.currentIndexChanged.connect(lambda _i: self._changed())
            grid.addWidget(ParamRow("v_fps", "Frame rate", self.fps, field_w=150), 2, 0)
            self.speed = QtWidgets.QComboBox()
            for v in PB.SPEEDS:
                self.speed.addItem(f"× {v:g}", v)
            self.speed.setCurrentIndex(max(0, self.speed.findData(PB.nearest_speed(ws._pspeed))))
            self.speed.currentIndexChanged.connect(lambda _i: self._changed())
            grid.addWidget(ParamRow("v_speed", "Speed", self.speed, field_w=150), 2, 1)
            self.fmt = QtWidgets.QComboBox()
            self.fmt.addItem("MP4 (H.264)", "mp4")
            self.fmt.addItem("GIF (short runs)", "gif")
            self.fmt.currentIndexChanged.connect(lambda _i: self._changed())
            grid.addWidget(ParamRow("v_fmt", "Format", self.fmt, field_w=150), 3, 0)
            self.skip = QtWidgets.QCheckBox("Skip repeated layers")
            self.skip.setChecked(bool(ws._pskip))
            self.skip.setToolTip("A run of identical layers plays once, then jumps (as in the live playback)")
            self.skip.toggled.connect(lambda _on: self._changed())
            grid.addWidget(self.skip, 3, 1)
            self.body.addLayout(grid)
            self.estimate = label("", "caption", wrap=True)
            self.body.addWidget(self.estimate)
            self.bar = QtWidgets.QProgressBar()
            self.bar.setRange(0, 1000)
            self.bar.setTextVisible(False)
            self.bar.hide()
            self.body.addWidget(self.bar)
            self.state = label("", "value", wrap=True)
            self.body.addWidget(self.state)
            self.error = Banner("fail", "")
            self.error.hide()
            self.body.addWidget(self.error)
            foot = self.use_footer()
            foot.addStretch(1)
            self.b_cancel = Button("Cancel", "danger", icon_name="octagon-x", tooltip="Stop the render — nothing is "
                                                                                        "written")
            self.b_cancel.clicked.connect(self.cancel)
            self.b_cancel.hide()
            foot.addWidget(self.b_cancel)
            self.b_save = Button("Save video…", "primary", icon_name="download",
                                 tooltip="Choose the file, then the frames are rendered (progress below)")
            self.b_save.clicked.connect(self._save_clicked)
            foot.addWidget(self.b_save)
            self._timer = QtCore.QTimer(self)
            self._timer.setInterval(0)
            self._timer.timeout.connect(self._render_step)
            self._poll = QtCore.QTimer(self)
            self._poll.setInterval(80)
            self._poll.timeout.connect(self._measure_poll)
            self._measured = (0, 0)
            self._changed()

        # ------------------------------------------------------------ settings → estimate
        def settings(self) -> VideoSettings:
            w, h = self.size.currentData()
            k0, k1 = int(self.k0.value() or 0), int(self.k1.value() or 0)
            return VideoSettings(k0=min(k0, k1), k1=max(k0, k1), width=int(w), height=int(h),
                                 fps=int(self.fps.currentData()), speed=float(self.speed.currentData()),
                                 fmt=str(self.fmt.currentData()), view=str(self.view.currentData()),
                                 skip=self.skip.isChecked())

        def _changed(self) -> None:
            cfg = self.settings()
            key = (cfg.k0, cfg.k1, cfg.skip, id(self.ws.pd))
            if key != self._lkey:
                self._lkey = key
                self._layers = None
                self._cancel_measure = False
                plan = self.ws.pd.plan
                self._measured = (0, cfg.k1 - cfg.k0 + 1)
                self._fut = self._pool.submit(measure_layers, plan, cfg.k0, cfg.k1, cfg.skip,
                                              lambda: self._cancel_measure, self._measure_progress)
                self._fut_key = key
                self._poll.start()
            self._show_estimate()

        def _measure_progress(self, i: int, n: int) -> None:
            self._measured = (i, n)                # read by the UI thread's poll

        def _measure_poll(self) -> None:
            f = self._fut
            if f is None:
                self._poll.stop()
                return
            if not f.done():
                i, n = self._measured
                self.estimate.setText(f"Measuring the layers… {i:,} / {n:,}")
                return
            self._poll.stop()
            self._fut = None
            try:
                layers = f.result()
            except Exception as exc:
                layers = None
                self.error.set("fail", f"Could not measure the layers: {exc.__class__.__name__}: {exc}")
                self.error.show()
            if self._fut_key == self._lkey:
                self._layers = layers
            self._show_estimate()

        def layers_now(self) -> list:
            """The layers' timelines, measured here when the worker has not finished (tests, a quick Save)."""
            if self._layers is None:
                cfg = self.settings()
                self._cancel_measure = True
                self._layers = measure_layers(self.ws.pd.plan, cfg.k0, cfg.k1, cfg.skip)
                self._fut = None
                self._poll.stop()
            return self._layers

        def frame_count(self) -> Optional[int]:
            if self._layers is None:
                return None
            cfg = self.settings()
            um = self._um_per_px(cfg)
            step = frame_step_um(um, cfg.speed, cfg.fps)
            return len(PB.frame_schedule(self._layers, step)) if self._layers else 0

        def _um_per_px(self, cfg: VideoSettings) -> float:
            """The 2D view's µm per pixel at the video's pane size (the plan's frame fitted in it)."""
            pd = self.ws.pd
            x0, x1, y0, y1 = pd.bounds_um
            pane_w = (cfg.width - 1) // 2 if (cfg.view == "split" and self.ws.gl.ok) else cfg.width
            return max((x1 - x0) / max(1.0, pane_w * 0.9), (y1 - y0) / max(1.0, cfg.height * 0.8), 1e-6)

        def _show_estimate(self) -> None:
            n = self.frame_count()
            cfg = self.settings()
            if n is None:
                self.b_save.setEnabled(self._layers is None)
                return
            secs = n / float(cfg.fps)
            skipped = (cfg.k1 - cfg.k0 + 1) - len(self._layers or [])
            txt = (f"≈ {n:,} frames · {secs:,.1f} s of video at {cfg.fps} fps — layers {cfg.k0:,}–{cfg.k1:,}"
                   + (f", {skipped:,} repeated layer{'s' if skipped != 1 else ''} skipped" if skipped > 0 else "")
                   + " (est.)")
            bad = cfg.fmt == "gif" and n > GIF_MAX_FRAMES
            if bad:
                txt += f" — too long for a GIF (≤ {GIF_MAX_FRAMES:,} frames): MP4, a shorter range or a higher speed"
            self.estimate.setText(txt)
            self.b_save.setEnabled(n > 0 and not bad and self.renderer is None)
            self.b_save.setToolTip("Choose the file, then the frames are rendered" if self.b_save.isEnabled() else
                                   (txt if bad else "Nothing to render in this range"))

        # ------------------------------------------------------------ render
        def _save_clicked(self) -> None:
            cfg = self.settings()
            pd = self.ws.pd
            name = f"{pd.plan.name}_k{cfg.k0}-{cfg.k1}.{cfg.fmt}"
            start = str(Path(self.ws._get_setting("png_dir", str(Path.home()))) / name)
            filt = "MP4 video (*.mp4)" if cfg.fmt == "mp4" else "GIF animation (*.gif)"
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save as video", start, filt)
            if not path:
                return
            if not path.lower().endswith("." + cfg.fmt):
                path += "." + cfg.fmt
            self.start(Path(path))

        def start(self, path: Path) -> None:
            """Render into `path` (the UI stays live: one frame per event-loop pass)."""
            self.error.hide()
            cfg = self.settings()
            layers = self.layers_now()
            self.renderer = Renderer(self.ws, cfg, path)
            try:
                n = self.renderer.begin(layers)
            except Exception as exc:
                self.renderer.finish()
                self.renderer = None
                self.error.set("fail", f"Could not start the video: {exc}")
                self.error.show()
                self._show_estimate()
                return
            self._t0 = time.monotonic()
            self._n = n
            self.bar.setValue(0)
            self.bar.show()
            self.b_cancel.show()
            self.b_save.setEnabled(False)
            self.state.setText(f"Rendering 0 / {n:,} frames…")
            self._timer.start()

        def _render_step(self) -> None:
            r = self.renderer
            if r is None:
                self._timer.stop()
                return
            more = r.step()
            n = max(1, self._n)
            self.bar.setValue(int(1000 * r.i / n))
            el = time.monotonic() - self._t0
            eta = el / max(1, r.i) * (n - r.i)
            self.state.setText(f"Rendering {r.i:,} / {n:,} frames · {el:,.0f} s · about {eta:,.0f} s left")
            if not more:
                self._timer.stop()
                self._done()

        def cancel(self) -> None:
            if self.renderer is not None:
                self.renderer.cancelled = True
                self._timer.stop()
                self._done()

        def _done(self) -> None:
            r = self.renderer
            self.renderer = None
            out = r.finish() if r is not None else None
            self.bar.hide()
            self.b_cancel.hide()
            self._show_estimate()
            if out is not None:
                self.state.setText(f"Saved {out.name} — {r.i:,} frames.")
                self.saved.emit(str(out))
                self.ws._save_setting("png_dir", str(out.parent))
            elif r is not None and r.error:
                self.error.set("fail", f"The video failed: {r.error}")
                self.error.show()
                self.state.setText("")
            else:
                self.state.setText("Cancelled — nothing was written.")

        def close_sheet(self) -> None:
            if self.renderer is not None:
                self.cancel()
            super().close_sheet()

        def render_now(self, path: Path) -> Optional[Path]:
            """Tests / scripts: the whole render synchronously."""
            self.start(Path(path))
            while self.renderer is not None:
                self._render_step()
            return Path(path) if Path(path).is_file() else None

    return VideoSheetImpl()


__all__ = ["VideoSettings", "measure_layers", "frame_step_um", "qimage_rgb", "Renderer", "render_video",
           "make_video_sheet", "SIZES", "FPS", "VIEWS", "GIF_MAX_FRAMES"]
