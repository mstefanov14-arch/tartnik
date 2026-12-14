"""Blender build script: the PLANNED line deposition of an ajslice scene (<name>_scene.json) in 3D.

    blender --factory-startup -b -P ajslice/render/blender_build.py -- --scene X_scene.json --out DIR
        [--preview] [--theme dark|white] [--check-only] [--still-only | --anim-only] [--color status|height]
        [--ghost] [--spots] [--overwrite]  + the workspace bpy_common flags (--engine, --device GPU,
        --gpu-backend OPTIX, --samples, --res WxH, --fps, --frames, --seconds, --threads, --save-blend, …)
    python -m ajslice.render render --scene … --out …   (same flags; Blender binary or the bpy module)

Purpose:     every bead the .lsp commands, layer by layer: pillar Arcs (350° sweeps, start k·90°) and
             LWPOLYLINE paths (bulges expanded), each drawn as a curve with a bevel flattened to the bead height;
             layers coloured by printability status (ok / warn / FAIL from SliceResult.layer_status()) or by
             height (viridis); optional translucent ghost of the scaled STL; auto-framed orthographic camera,
             three-point light rig, a 3D scale bar in µm on the substrate, a legend; a still and a build-up
             animation (frames step through the layers, the current layer glows and its status — and, with a
             v0.4 pipeline, its explanation and overhang spots — is printed).
Inputs:      the scene JSON written by `python -m ajslice.render export` (+ its <name>_ghost.stl for --ghost).
             Nothing else is read: no textures, fonts, HDRIs or libraries.
Outputs:     in --out: <name>_<theme>[_height][_ghost]_still.png, …_buildup.mp4, optional .blend.  Provenance
             goes in the PNG 'Note' metadata (workspace design rule convention), not a sidecar.
Assumptions: bead = ellipse, droplet wide, one layer tall, centred on the slice plane — [ASSUMED] (ours); the
             layer height is the user's estimate [ASSUMED]; no physics (flow, sag, coalescence) — the render
             shows the plan, not a print.
Helpers:     tools/blender/bpy_common.py of the research workspace when it can be found ($WORKSPACE_ROOT, or a
             folder above this file that holds CLAUDE.md and tools/blender/bpy_common.py); otherwise the small
             internal fallback below (same function names and CLI).  ajslice never requires the workspace.
             `--no-workspace` forces the fallback.  scene_json.py (next to this file) is loaded by path — the
             ajslice package itself is not imported (Blender's Python has no trimesh / shapely).
Tested:      bpy 5.2.2 LTS wheel (Python 3.13, Linux, Cycles CPU), both helper paths; GPU flags untested here.
Tags:        battery-printing, tool, ajslice
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
import textwrap
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

HERE = Path(globals().get("__file__") or sys.argv[sys.argv.index("-P") + 1]).resolve()
SCRIPT_VERSION = "0.4.0"


def _script_argv() -> list[str]:
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


# ------------------------------------------------------------------------------------------------- #
# helpers: the workspace's bpy_common when found, else the internal fallback
# ------------------------------------------------------------------------------------------------- #
def find_bpy_common(no_workspace: bool = False):
    """Path of tools/blender/bpy_common.py: $WORKSPACE_ROOT first, then every folder above this script that
    holds a CLAUDE.md (the workspace's own rule).  None when not found or --no-workspace."""
    if no_workspace:
        return None
    roots = []
    env = os.environ.get("WORKSPACE_ROOT")
    if env:
        roots.append(Path(env).expanduser())
    roots += [p for p in HERE.parents if (p / "CLAUDE.md").is_file()]
    for root in roots:
        f = root / "tools" / "blender" / "bpy_common.py"
        if f.is_file():
            return f.resolve()
    return None


class _Fallback:
    """Minimal stand-in for the workspace's bpy_common v0.2 (only what this script uses; same names and
    semantics: sRGB inputs, 'Standard' view transform, refuse-to-overwrite, PNG Note provenance, MP4 via the
    sequencer).  Keeps ajslice independent of the research workspace."""

    __version__ = "ajslice-fallback-" + SCRIPT_VERSION

    @dataclass
    class RenderDefaults:
        engine: str = "CYCLES"
        device: str = "CPU"
        gpu_backend: str = "OPTIX"
        samples: int = 128
        resolution: tuple = (1920, 1080)
        fps: int = 24
        loop_seconds: float = 10.0
        preview_samples: int = 16
        preview_resolution: tuple = (960, 540)
        preview_fps: int = 12
        preview_seconds: float = 5.0
        denoise: bool = True
        transparent: bool = False
        max_bounces: int = 6

    ENGINE_ALIASES = {"CYCLES": "CYCLES", "EEVEE": "BLENDER_EEVEE", "BLENDER_EEVEE": "BLENDER_EEVEE",
                      "BLENDER_EEVEE_NEXT": "BLENDER_EEVEE", "WORKBENCH": "BLENDER_WORKBENCH",
                      "BLENDER_WORKBENCH": "BLENDER_WORKBENCH"}

    @staticmethod
    def log(msg: str) -> None:
        print(f"[ajslice-render {time.strftime('%H:%M:%S')}] {msg}", flush=True)

    @staticmethod
    def srgb_to_linear(c):
        out = []
        for i, v in enumerate(c):
            v = float(v)
            out.append(v if i == 3 else (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4))
        return tuple(out)

    @classmethod
    def _rgba(cls, c, alpha: float = 1.0):
        lin = cls.srgb_to_linear(c)
        return (lin[0], lin[1], lin[2], lin[3] if len(lin) == 4 else alpha)

    @staticmethod
    def is_raw(path) -> bool:
        parts = Path(path).resolve().parts
        return any(a == "data" and b == "raw" for a, b in zip(parts, parts[1:]))

    @classmethod
    def parse_cli(cls, defaults, script=None, description=None, extra=None, argv=None):
        def res(s):
            try:
                w, h = s.lower().split("x")
                return int(w), int(h)
            except Exception as exc:  # noqa: BLE001
                raise argparse.ArgumentTypeError(f"--res expects WxH, got {s!r}") from exc
        first = description.strip().splitlines()[0] if description else None
        ap = argparse.ArgumentParser(prog=Path(script).name if script else "scene", description=first)
        ap.add_argument("--out", type=Path, default=None)
        ap.add_argument("--preview", action="store_true")
        ap.add_argument("--engine", type=str.upper, default=None, choices=sorted(cls.ENGINE_ALIASES))
        ap.add_argument("--device", type=str.upper, default=None, choices=["CPU", "GPU"])
        ap.add_argument("--gpu-backend", type=str.upper, default=None,
                        choices=["OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"])
        ap.add_argument("--samples", type=int, default=None)
        ap.add_argument("--res", type=res, default=None)
        ap.add_argument("--fps", type=int, default=None)
        ap.add_argument("--seconds", type=float, default=None)
        ap.add_argument("--frames", type=int, default=None)
        ap.add_argument("--transparent", action="store_true", default=None)
        ap.add_argument("--no-denoise", action="store_true")
        ap.add_argument("--still-only", action="store_true")
        ap.add_argument("--anim-only", action="store_true")
        ap.add_argument("--save-blend", action="store_true")
        ap.add_argument("--overwrite", action="store_true")
        ap.add_argument("--threads", type=int, default=0)
        if extra:
            extra(ap)
        ns = ap.parse_args(_script_argv() if argv is None else argv)
        d = defaults
        ns.engine = cls.ENGINE_ALIASES[(ns.engine or d.engine).upper()]
        ns.device = (ns.device or d.device).upper()
        ns.gpu_backend = (ns.gpu_backend or d.gpu_backend).upper()
        if ns.samples is not None and ns.samples < 1:
            raise SystemExit("--samples must be >= 1")
        ns.samples = ns.samples if ns.samples is not None else (d.preview_samples if ns.preview else d.samples)
        ns.resolution = tuple(ns.res or (d.preview_resolution if ns.preview else d.resolution))
        ns.fps = ns.fps or (d.preview_fps if ns.preview else d.fps)
        seconds = ns.seconds or (min(d.loop_seconds, d.preview_seconds) if ns.preview else d.loop_seconds)
        if ns.preview and seconds > d.preview_seconds:
            raise SystemExit(f"--preview is capped at {d.preview_seconds} s of animation")
        ns.n_frames = int(ns.frames or max(2, round(seconds * ns.fps)))
        ns.anim_seconds = ns.n_frames / ns.fps
        ns.loop_seconds = d.loop_seconds
        ns.denoise = d.denoise and not ns.no_denoise
        ns.transparent = d.transparent if ns.transparent is None else True
        ns.max_bounces = d.max_bounces
        if ns.still_only and ns.anim_only:
            raise SystemExit("--still-only and --anim-only are mutually exclusive")
        base = Path(script).resolve().parent if script else Path.cwd()
        ns.out = (ns.out or (base / "out")).expanduser().resolve()
        if cls.is_raw(ns.out):
            raise SystemExit(f"Refusing to write into data/raw/: {ns.out}")
        cls.log(f"engine={ns.engine} device={ns.device} samples={ns.samples} res={ns.resolution} fps={ns.fps} "
                f"frames={ns.n_frames} preview={ns.preview} out={ns.out}")
        return ns

    @classmethod
    def prepare_outputs(cls, cfg, **names):
        skip = set()
        if cfg.still_only:
            skip.add("anim")
        if cfg.anim_only:
            skip.add("still")
        if not cfg.save_blend:
            skip.add("blend")
        out = {}
        cfg.out.mkdir(parents=True, exist_ok=True)
        for key, name in names.items():
            if name is None or key in skip:
                out[key] = None
                continue
            p = cfg.out / name
            if cls.is_raw(p):
                raise SystemExit(f"Refusing to write into data/raw/: {p}")
            if p.exists() and not cfg.overwrite:
                raise SystemExit(f"Output exists (pass --overwrite): {p}")
            out[key] = p
        return out

    @classmethod
    def reset_scene(cls, um_per_bu: float, name: str = "Scene"):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.name = name
        us = scene.unit_settings
        us.system = "METRIC"
        us.scale_length = um_per_bu * 1e-6
        try:
            us.length_unit = "MICROMETERS"
        except TypeError:
            pass
        scene["um_per_bu"] = float(um_per_bu)
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        scene.display_settings.display_device = "sRGB"
        scene.frame_start = 1
        cls.log(f"scene reset; 1 BU = {um_per_bu:g} µm; Blender {bpy.app.version_string}")
        return scene

    @staticmethod
    def link(obj, collection=None):
        (collection or bpy.context.scene.collection).objects.link(obj)
        return obj

    @staticmethod
    def look_at(obj, target) -> None:
        direction = Vector(target) - obj.location
        obj.rotation_mode = "XYZ"
        obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    @classmethod
    def add_camera(cls, scene, location, target, lens_mm=50.0, ortho_scale=None, clip=None, name="Camera",
                   collection=None):
        data = bpy.data.cameras.new(name)
        if ortho_scale is not None:
            data.type = "ORTHO"
            data.ortho_scale = ortho_scale
        else:
            data.lens = lens_mm
        cam = bpy.data.objects.new(name, data)
        cls.link(cam, collection)
        cam.location = Vector(location)
        cls.look_at(cam, target)
        dist = (Vector(target) - Vector(location)).length
        data.clip_start, data.clip_end = clip or (max(dist * 1e-3, 1e-4), dist * 20.0)
        scene.camera = cam
        return cam

    @classmethod
    def add_light(cls, kind, location, target=None, power=1000.0, size=1.0, color=(1, 1, 1), name=None,
                  collection=None):
        data = bpy.data.lights.new(name or kind.title(), kind)
        data.color = cls.srgb_to_linear(color)[:3]
        data.energy = power
        if kind == "AREA":
            data.size = size
        ob = bpy.data.objects.new(data.name, data)
        cls.link(ob, collection)
        ob.location = Vector(location)
        if target is not None:
            cls.look_at(ob, target)
        return ob

    @classmethod
    def light_rig(cls, scene, target, distance, key_power=800.0, fill_ratio=0.35, rim_ratio=0.6,
                  azimuth_deg=-35.0, elevation_deg=35.0, camera_dir=None, collection=None):
        tgt = Vector(target)
        base = Vector(camera_dir).normalized() if camera_dir is not None else Vector((0, -1, 0))
        base_az = math.atan2(base.y, base.x)

        def place(az_deg, el_deg):
            az, el = base_az + math.radians(az_deg), math.radians(el_deg)
            return tgt + distance * Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
        d2, size = distance ** 2, 0.6 * distance
        return {"key": cls.add_light("AREA", place(azimuth_deg, elevation_deg), tgt, key_power * d2 / 100.0, size,
                                     name="Key", collection=collection),
                "fill": cls.add_light("AREA", place(-azimuth_deg + 20, elevation_deg * 0.4), tgt,
                                      key_power * fill_ratio * d2 / 100.0, size * 1.5, name="Fill",
                                      collection=collection),
                "rim": cls.add_light("AREA", place(180 + azimuth_deg * 0.5, elevation_deg + 15), tgt,
                                     key_power * rim_ratio * d2 / 100.0, size * 0.7, name="Rim",
                                     collection=collection)}

    @classmethod
    def material(cls, name, color, roughness=0.5, metallic=0.0, alpha=1.0, **_):
        mat = bpy.data.materials.new(name)
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = cls._rgba(color)
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Alpha"].default_value = alpha
        mat.diffuse_color = cls._rgba(color, alpha)
        if alpha < 1.0:
            mat.surface_render_method = "BLENDED"
        return mat

    @classmethod
    def emission_material(cls, name, color, strength=1.0, alpha=1.0):
        mat = bpy.data.materials.new(name)
        nt = mat.node_tree
        nt.nodes.clear()
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = cls._rgba(color)
        em.inputs["Strength"].default_value = strength
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        mat.diffuse_color = cls._rgba(color, alpha)
        if hasattr(mat, "cycles"):
            mat.cycles.emission_sampling = "NONE"
        return mat

    @classmethod
    def mesh_object(cls, name, verts, faces=None, edges=None, material_=None, smooth=False, collection=None):
        verts = np.asarray(verts, dtype=np.float32).reshape(-1, 3)
        me = bpy.data.meshes.new(name)
        me.vertices.add(len(verts))
        me.vertices.foreach_set("co", verts.ravel())
        if faces is not None and len(faces):
            if isinstance(faces, np.ndarray) and faces.ndim == 2:
                loops = faces.astype(np.int32).ravel()
                sizes = np.full(len(faces), faces.shape[1], np.int32)
            else:
                sizes = np.array([len(f) for f in faces], np.int32)
                loops = np.concatenate([np.asarray(f, np.int32) for f in faces])
            starts = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int32)
            me.loops.add(len(loops))
            me.loops.foreach_set("vertex_index", loops)
            me.polygons.add(len(sizes))
            me.polygons.foreach_set("loop_start", starts)
            me.shade_smooth() if smooth else me.shade_flat()
        me.update(calc_edges=True)
        me.validate(clean_customdata=False)
        ob = bpy.data.objects.new(name, me)
        cls.link(ob, collection)
        if material_ is not None:
            ob.data.materials.append(material_)
        return ob

    @classmethod
    def add_text(cls, body, location, size, material_=None, align_x="CENTER", align_y="CENTER", face=None,
                 rotation=None, extrude=0.0, name=None, collection=None):
        cu = bpy.data.curves.new(name or "Text", "FONT")
        cu.body, cu.size, cu.align_x, cu.align_y, cu.extrude = body, size, align_x, align_y, extrude
        ob = bpy.data.objects.new(name or "Text", cu)
        cls.link(ob, collection)
        ob.location = Vector(location)
        if rotation is not None:
            ob.rotation_euler = rotation
        if face is not None:
            ob.constraints.new("COPY_ROTATION").target = face
        if material_ is not None:
            cu.materials.append(material_)
        return ob

    @classmethod
    def enable_gpu(cls, backend="OPTIX") -> bool:
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.compute_device_type = backend
            prefs.refresh_devices()
            gpus = [d for d in prefs.devices if d.type == backend]
            for d in prefs.devices:
                d.use = d.type == backend
            if not gpus:
                cls.log(f"no {backend} device found — falling back to CPU")
                return False
            cls.log(f"GPU: {', '.join(d.name for d in gpus)} ({backend})")
            return True
        except Exception as exc:  # noqa: BLE001
            cls.log(f"GPU setup failed ({exc!r}) — falling back to CPU")
            return False

    @classmethod
    def configure_render(cls, scene, cfg) -> None:
        r = scene.render
        r.engine = cfg.engine
        r.resolution_x, r.resolution_y = (int(v) for v in cfg.resolution)
        r.resolution_percentage = 100
        r.fps, r.fps_base = int(cfg.fps), 1.0
        r.film_transparent = bool(cfg.transparent)
        r.use_persistent_data = True
        if cfg.threads:
            r.threads_mode, r.threads = "FIXED", int(cfg.threads)
        else:
            r.threads_mode = "AUTO"
        if cfg.engine == "CYCLES":
            cy = scene.cycles
            cy.device = "CPU"
            if cfg.device == "GPU" and cls.enable_gpu(cfg.gpu_backend):
                cy.device = "GPU"
            cy.samples = int(cfg.samples)
            cy.use_adaptive_sampling = True
            cy.use_denoising = bool(cfg.denoise)
            cy.denoiser = "OPENIMAGEDENOISE"
            cy.max_bounces = int(cfg.max_bounces)
            cy.transparent_max_bounces = max(16, int(cfg.max_bounces) * 2)
        elif cfg.engine == "BLENDER_EEVEE":
            scene.eevee.taa_render_samples = int(cfg.samples)
        scene.frame_end = scene.frame_start + int(cfg.n_frames) - 1

    @classmethod
    def stamp_provenance(cls, scene, info: dict) -> None:
        rec = dict(info)
        rec.setdefault("blender", bpy.app.version_string)
        rec.setdefault("helpers", cls.__version__)
        r = scene.render
        r.use_stamp = False
        r.use_stamp_note = True
        r.stamp_note_text = json.dumps(rec, ensure_ascii=True, separators=(",", ":"))

    @staticmethod
    def _png(scene, transparent: bool) -> None:
        ims = scene.render.image_settings
        ims.media_type = "IMAGE"
        ims.file_format = "PNG"
        ims.color_mode = "RGBA" if transparent else "RGB"
        ims.color_depth = "8"
        ims.compression = 15

    @classmethod
    def render_still(cls, scene, path, update=None, t=0.0, frame=None):
        if path is None:
            return None
        path = Path(path)
        if frame is not None:
            scene.frame_set(frame)
        if update is not None:
            update(t, frame if frame is not None else 0)
        cls._png(scene, scene.render.film_transparent)
        scene.render.use_file_extension = False
        scene.render.filepath = str(path)
        t0 = time.time()
        bpy.ops.render.render(write_still=True, scene=scene.name)
        if not path.is_file():
            raise RuntimeError(f"render_still: {path} was not written")
        cls.log(f"still → {path.name} ({time.time() - t0:.1f} s)")
        return path

    @classmethod
    def render_loop(cls, scene, path, update, n_frames, fps, keep_frames=None):
        if path is None:
            return None
        path = Path(path)
        tmp = Path(tempfile.mkdtemp(prefix="ajr_frames_"))
        frames = []
        try:
            cls._png(scene, False)
            scene.render.use_file_extension = False
            t0 = time.time()
            for i in range(int(n_frames)):
                scene.frame_set(scene.frame_start + i)
                update(i / float(n_frames), i)
                fp = tmp / f"f_{i:05d}.png"
                scene.render.filepath = str(fp)
                bpy.ops.render.render(write_still=True, scene=scene.name)
                frames.append(fp)
                if i == 0 or (i + 1) % 10 == 0 or i + 1 == n_frames:
                    cls.log(f"frame {i + 1}/{n_frames}  ({(time.time() - t0) / (i + 1):.1f} s/frame)")
            cls.encode_mp4(frames, path, fps, (scene.render.resolution_x, scene.render.resolution_y))
            if keep_frames is not None:
                Path(keep_frames).mkdir(parents=True, exist_ok=True)
                for fp in frames:
                    shutil.copy2(fp, Path(keep_frames) / fp.name)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return path

    @classmethod
    def encode_mp4(cls, frames, path, fps, resolution, crf="HIGH"):
        frames = [Path(f) for f in frames]
        w, h = int(resolution[0]) // 2 * 2, int(resolution[1]) // 2 * 2
        enc = bpy.data.scenes.new("__ajr_encode__")
        try:
            enc.view_settings.view_transform = "Standard"
            enc.view_settings.look = "None"
            enc.display_settings.display_device = "sRGB"
            se = enc.sequence_editor_create()
            strip = se.strips.new_image(name="frames", filepath=str(frames[0]), channel=1, frame_start=1)
            strip.directory = str(frames[0].parent) + os.sep
            for f in frames[1:]:
                strip.elements.append(f.name)
            r = enc.render
            r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
            r.fps, r.fps_base = int(fps), 1.0
            enc.frame_start, enc.frame_end = 1, len(frames)
            ims = r.image_settings
            ims.media_type = "VIDEO"
            ims.file_format = "FFMPEG"
            ff = r.ffmpeg
            ff.format, ff.codec, ff.constant_rate_factor, ff.ffmpeg_preset = "MPEG4", "H264", crf, "GOOD"
            ff.gopsize, ff.audio_codec = max(1, int(fps)), "NONE"
            r.use_file_extension = False
            r.filepath = str(path)
            bpy.ops.render.render(animation=True, scene=enc.name)
        finally:
            bpy.data.scenes.remove(enc)
        if not Path(path).is_file():
            raise RuntimeError(f"encode_mp4: {path} was not written")
        cls.log(f"mp4 → {Path(path).name} ({len(frames)} frames @ {fps} fps)")
        return Path(path)

    @classmethod
    def save_blend(cls, path):
        if path is None:
            return None
        bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True, check_existing=False)
        cls.log(f"blend → {Path(path).name}")
        return Path(path)

    @staticmethod
    def run_main(main) -> None:
        try:
            main()
        except SystemExit:
            raise
        except BaseException:  # noqa: BLE001
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            sys.exit(1)


def load_helpers():
    """(bc, description): the workspace's bpy_common or the internal fallback."""
    f = find_bpy_common("--no-workspace" in _script_argv())
    if f is not None:
        try:
            sys.path.insert(0, str(f.parent))
            import bpy_common as bc                                  # noqa: E402
            return bc, f"workspace bpy_common {getattr(bc, '__version__', '?')} ({f})"
        except Exception:                                            # a broken workspace copy: say so, carry on
            traceback.print_exc()
            print(f"[ajslice-render] could not import {f}; using the internal fallback", flush=True)
    return _Fallback, "internal fallback (no workspace bpy_common found)"


def load_scene_json():
    """scene_json.py next to this file, loaded by path (no ajslice package import inside Blender)."""
    p = HERE.with_name("scene_json.py")
    spec = importlib.util.spec_from_file_location("ajslice_render_scene_json", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bc, HELPERS = load_helpers()
sj = load_scene_json()

RENDER_DEFAULTS = bc.RenderDefaults(samples=64, max_bounces=4, loop_seconds=10.0)

# sRGB colours.  ok / warn / fail follow the app's layer strip (green-free "ok" so red and amber stand out:
# red/green is the common colour-vision confusion, figures.md).  [ours]
THEMES = {
    "dark": {"bg": (0.118, 0.133, 0.157), "env": (0.118, 0.133, 0.157), "env_strength": 1.0,
             "substrate": (0.20, 0.22, 0.25), "ok": (0.66, 0.73, 0.81), "warn": (0.82, 0.60, 0.13),
             "fail": (0.97, 0.32, 0.29), "text": (0.84, 0.87, 0.89), "subtext": (0.60, 0.64, 0.68),
             "ghost": (0.76, 0.79, 0.82), "bar": (0.84, 0.87, 0.89), "key": 650.0},
    "white": {"bg": (1.0, 1.0, 1.0), "env": (1.0, 1.0, 1.0), "env_strength": 0.45,
              "substrate": (0.88, 0.89, 0.91), "ok": (0.47, 0.55, 0.65), "warn": (0.85, 0.55, 0.0),
              "fail": (0.84, 0.13, 0.17), "text": (0.12, 0.14, 0.16), "subtext": (0.34, 0.38, 0.42),
              "ghost": (0.35, 0.39, 0.44), "bar": (0.12, 0.14, 0.16), "key": 550.0},
}
STATUS_LABEL = {"ok": "ok", "warn": "warn", "fail": "FAIL"}
GLOW_STRENGTH = 1.0      # emission of the current layer in the build-up animation (ours, display only)


def _extra_flags(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("ajslice scene")
    g.add_argument("--scene", type=Path, required=True, help="<name>_scene.json from `python -m ajslice.render export`")
    g.add_argument("--theme", choices=sorted(THEMES), default="dark")
    g.add_argument("--color", choices=("status", "height"), default="status",
                   help="status: ok / warn / FAIL per layer (SliceResult.layer_status); height: viridis by z")
    g.add_argument("--ghost", action="store_true", help="translucent ghost of the scaled STL (<name>_ghost.stl)")
    g.add_argument("--upto", type=int, default=None, metavar="K",
                   help="still of the build-up at layer k = K (layers 0..K, K highlighted, its status / explanation "
                        "printed) instead of the whole part")
    g.add_argument("--spots", action="store_true",
                   help="still: also mark the overhang spots of every flagged layer (v0.4 scenes with explanations)")
    g.add_argument("--check-only", action="store_true",
                   help="validate the scene and build it (geometry, camera, framing) without rendering or writing")
    g.add_argument("--azimuth", type=float, default=-60.0, help="camera azimuth from +x, deg (default -60)")
    g.add_argument("--elevation", type=float, default=30.0, help="camera elevation above the substrate, deg (30)")
    g.add_argument("--simplify-um", type=float, default=None,
                   help="display-only path simplification tolerance µm (default: half a pixel at the render size)")
    g.add_argument("--bevel-res", type=int, default=None,
                   help="bead cross-section resolution, even = exact bead size (default 2 preview, 4 final)")
    g.add_argument("--no-hud", action="store_true", help="no text overlay (title, legend, layer line)")
    g.add_argument("--no-workspace", action="store_true", help="ignore the workspace bpy_common (use the fallback)")


# ------------------------------------------------------------------------------------------------- #
# pure helpers (no bpy state)
# ------------------------------------------------------------------------------------------------- #
def ranges_text(ks: list[int], limit: int = 8) -> str:
    """[8, 10, 12, 13, 14] → '8, 10, 12-14' (layer index k, 0-based, as in every ajslice flag message)."""
    if not ks:
        return "none"
    runs, start, prev = [], ks[0], ks[0]
    for k in ks[1:]:
        if k == prev + 1:
            prev = k
            continue
        runs.append((start, prev))
        start = prev = k
    runs.append((start, prev))
    parts = [f"{a}" if a == b else f"{a}-{b}" for a, b in runs[:limit]]
    return ", ".join(parts) + (f", … ({len(runs)} ranges)" if len(runs) > limit else "")


def um_per_bu_for(extent_um: float) -> float:
    """A decade (1, 10, 100, … µm per Blender unit) that puts the scene at roughly 10 BU."""
    return 10.0 ** round(math.log10(max(extent_um, 1e-3) / 10.0))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------- #
# scene building
# ------------------------------------------------------------------------------------------------- #
class Builder:
    def __init__(self, cfg, scene_dict: dict, scene_path: Path):
        self.cfg, self.S, self.path = cfg, scene_dict, scene_path
        self.theme = THEMES[cfg.theme]
        self.layers = scene_dict["layers"]
        self.N = len(self.layers)
        bead = scene_dict["bead"]
        self.hb_um = float(bead["height_um"])
        self.drop_r_um = float(bead["radius_um"])                 # droplet / 2 (labels only)
        self.lw_um = float(scene_dict.get("line_width_um") or 2.0 * self.drop_r_um)   # one trace (process rule)
        self.rb_um = self.lw_um / 2.0                             # path bead half-width
        self.flat = self.hb_um / self.lw_um                       # z squash of a round bevel → ellipse lw × dz
        self.ring_n = int(scene_dict.get("ring_segments", sj.RING_SEGMENTS))   # = the app's ring sampling
        lo, hi = sj.scene_bounds(scene_dict)
        self.lo, self.hi = list(lo), list(hi)
        self.ghost_lo = self.ghost_hi = None
        if cfg.ghost:
            g = scene_dict.get("ghost") or {}
            b = g.get("bounds_um")
            if b:
                self.ghost_lo, self.ghost_hi = list(b["min"]), list(b["max"])
        lo_all = [min(self.lo[i], self.ghost_lo[i]) if self.ghost_lo else self.lo[i] for i in range(3)]
        hi_all = [max(self.hi[i], self.ghost_hi[i]) if self.ghost_hi else self.hi[i] for i in range(3)]
        self.lo_all, self.hi_all = lo_all, hi_all
        ext = [hi_all[i] - lo_all[i] for i in range(3)]
        self.ext_xy = max(ext[0], ext[1])
        self.upb = um_per_bu_for(max(ext))
        self.stats = {"objects": 0, "splines": 0, "points_in": 0, "points_drawn": 0, "discs": 0}
        self.disc_n = max(48, 2 * self.ring_n)                    # rim segments of a pillar disc (display)
        self.layer_obj: dict[int, list] = {}                      # k → [path curve object, pillar disc mesh]
        self.spot_obj: dict[int, bpy.types.Object] = {}

    # --- units ---
    def bu(self, v_um: float) -> float:
        return float(v_um) / self.upb

    def v(self, xyz_um) -> tuple:
        return tuple(self.bu(c) for c in xyz_um)

    # --- layout (pure math, before any geometry) ---
    def layout(self) -> None:
        cfg = self.cfg
        w, h = cfg.resolution
        self.aspect = h / w
        m = 0.14 * self.ext_xy + 4 * self.rb_um                 # substrate margin around the part, µm (ours)
        self.sub_lo = [self.lo_all[0] - m, self.lo_all[1] - m, 0.0]
        self.sub_hi = [self.hi_all[0] + m, self.hi_all[1] + m, 0.0]
        self.margin_um = m
        top = [self.hi_all[0], self.hi_all[1], self.hi_all[2]]
        extra = sj.box_corners(self.sub_lo, self.sub_hi) + sj.box_corners(self.lo_all, top)
        # free bands (fractions of the frame): top = title + 3 text lines, bottom = provenance line + the
        # scale-bar labels under the near substrate edge (ours, measured on the preview renders)
        # an explanation (v0.4 explain_layer text, up to 3 lines + 1 "other" line) needs more room at the top; it
        # is shown on --upto K when layer K has one, and in the animation when any layer has one
        has_ex = [k for k, L in enumerate(self.layers) if L.get("explain", {}).get("text")]
        self.explain_view = (not cfg.no_hud) and bool(has_ex) and (
            (cfg.upto is not None and cfg.upto in has_ex) or (cfg.upto is None and not cfg.still_only))
        pads = (0.0, 0.0, 0.10, 0.04) if cfg.no_hud else (0.0, 0.0, 0.12, 0.38 if self.explain_view else 0.22)
        self.framing = sj.ortho_framing(self.lo_all, self.hi_all, cfg.azimuth, cfg.elevation, self.aspect,
                                        margin=0.04, extra=extra, pad_px_frac=pads)
        self.ortho_um = self.framing["ortho_scale"]
        px_um = self.ortho_um / w
        self.simplify_um = cfg.simplify_um if cfg.simplify_um is not None else 0.5 * px_um
        # even resolutions put a cross-section vertex at the top, bottom and sides: the drawn bead is exactly
        # line width × layer height (odd ones leave a flat top: 1 → 0.87 × the height, measured)
        self.bevel_res = cfg.bevel_res if cfg.bevel_res is not None else (2 if cfg.preview else 4)
        self.px_um = px_um

    # --- materials ---
    def _bead_material(self, name: str, glow: bool) -> bpy.types.Material:
        mat = bpy.data.materials.new(name)
        nt = mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        info = nt.nodes.new("ShaderNodeObjectInfo")
        nt.links.new(info.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.42
        bsdf.inputs["Specular IOR Level"].default_value = 0.35
        if glow:
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.inputs["Factor"].default_value = 0.10          # mostly the status colour: a FAIL layer glows red
            nt.links.new(info.outputs["Color"], mix.inputs["A"])
            mix.inputs["B"].default_value = (1.0, 1.0, 1.0, 1.0)
            nt.links.new(mix.outputs["Result"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = GLOW_STRENGTH
        mat.diffuse_color = (0.7, 0.7, 0.7, 1.0)
        return mat

    def layer_color(self, k: int) -> tuple:
        if self.cfg.color == "height":
            z0, z1 = self.layers[0]["z_um"], self.layers[-1]["z_um"]
            return sj.viridis(0.0 if z1 <= z0 else (self.layers[k]["z_um"] - z0) / (z1 - z0))
        return self.theme[self.layers[k]["status"]]

    # --- geometry ---
    def _layer_curve(self, k: int) -> bpy.types.Object | None:
        L = self.layers[k]
        z_bu = self.bu(L["z_um"]) / self.flat
        polys: list[tuple[np.ndarray, bool]] = []
        for p in L.get("paths", []):
            pts = np.asarray(p["pts"], float).reshape(-1, 2)
            self.stats["points_in"] += len(pts)
            if self.simplify_um > 0 and len(pts) > 3:
                pts = sj.simplify_polyline(pts, self.simplify_um, closed=bool(p.get("closed")))
            polys.append((pts, bool(p.get("closed")) and len(pts) >= 3))
        if not polys:
            return None
        cu = bpy.data.curves.new(f"L{k:05d}", "CURVE")
        cu.dimensions = "3D"
        cu.bevel_depth = self.bu(self.rb_um)
        cu.bevel_resolution = self.bevel_res
        cu.use_fill_caps = True
        cu.resolution_u = 1
        for pts, closed in polys:
            if len(pts) == 1:                                       # a single-point path: a tiny dab
                pts = np.vstack([pts, pts + [self.rb_um * 0.05, 0.0]])
            sp = cu.splines.new("POLY")
            sp.points.add(len(pts) - 1)
            co = np.empty((len(pts), 4))
            co[:, 0] = pts[:, 0] / self.upb
            co[:, 1] = pts[:, 1] / self.upb
            co[:, 2] = z_bu
            co[:, 3] = 1.0
            sp.points.foreach_set("co", co.ravel())
            sp.use_cyclic_u = closed
            self.stats["splines"] += 1
            self.stats["points_drawn"] += len(pts)
        cu.materials.append(self.mat_bead)
        ob = bpy.data.objects.new(f"L{k:05d}", cu)
        ob.scale = (1.0, 1.0, self.flat)
        ob.color = (*bc.srgb_to_linear(self.layer_color(k)), 1.0)
        self.col_beads.objects.link(ob)
        self.stats["objects"] += 1
        return ob

    def _layer_discs(self, k: int) -> bpy.types.Object | None:
        """The pillar layers of layer k: one flat disc per Arc, outer diameter 2·ArcR, one layer tall, at the Arc
        centre (process rule: printed pillar = 2R).  One mesh object per layer."""
        arcs = self.layers[k].get("arcs", [])
        if not arcs:
            return None
        n = self.disc_n
        ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        cs, sn = np.cos(ang), np.sin(ang)
        z0 = self.bu(self.layers[k]["z_um"] - self.hb_um / 2.0)
        z1 = self.bu(self.layers[k]["z_um"] + self.hb_um / 2.0)
        verts, faces = [], []
        for i, a in enumerate(arcs):
            # v1.6 (process rule: draw as printed): the disc the drop prints ("rp"), else the Arc's radius
            cx, cy, r = a["c"][0] / self.upb, a["c"][1] / self.upb, float(a.get("rp") or a["r"]) / self.upb
            ring = np.column_stack([cx + r * cs, cy + r * sn])
            verts.append(np.column_stack([ring, np.full(n, z0)]))
            verts.append(np.column_stack([ring, np.full(n, z1)]))
            b = i * 2 * n
            faces.append(tuple(b + j for j in range(n - 1, -1, -1)))          # bottom, facing down
            faces.append(tuple(b + n + j for j in range(n)))                   # top, facing up
            faces += [(b + j, b + (j + 1) % n, b + n + (j + 1) % n, b + n + j) for j in range(n)]
        ob = bc.mesh_object(f"P{k:05d}", np.vstack(verts), faces, material_=self.mat_bead,
                            collection=self.col_beads)
        ob.color = (*bc.srgb_to_linear(self.layer_color(k)), 1.0)
        self.stats["objects"] += 1
        self.stats["discs"] += len(arcs)
        return ob

    def _spots_curve(self, k: int) -> bpy.types.Object | None:
        ex = self.layers[k].get("explain") or {}
        spots = ex.get("spots") or []
        if not spots:
            return None
        L = self.layers[k]
        z = (L["z_um"] + self.hb_um / 2.0) * 1.0
        cu = bpy.data.curves.new(f"SPOTS{k:05d}", "CURVE")
        cu.dimensions = "3D"
        cu.bevel_depth = self.bu(max(0.0035 * self.ortho_um, 0.25 * self.rb_um))
        cu.bevel_resolution = 1
        ring_r = 0.025 * self.ortho_um
        for s in spots:
            loops = []
            if s.get("outline_um") and len(s["outline_um"]) >= 3:
                loops.append(np.asarray(s["outline_um"], float))
            cx, cy = s["xy_um"]
            ang = np.linspace(0, 2 * np.pi, 33)[:-1]
            loops.append(np.column_stack([cx + ring_r * np.cos(ang), cy + ring_r * np.sin(ang)]))
            for pts in loops:
                sp = cu.splines.new("POLY")
                sp.points.add(len(pts) - 1)
                co = np.column_stack([pts / self.upb, np.full(len(pts), self.bu(z)), np.ones(len(pts))])
                sp.points.foreach_set("co", co.ravel())
                sp.use_cyclic_u = True
        cu.materials.append(self.mat_spot)
        ob = bpy.data.objects.new(f"SPOTS{k:05d}", cu)
        self.col_spots.objects.link(ob)
        ob.hide_render = True
        return ob

    def _box(self, name, lo_um, hi_um, mat, collection=None) -> bpy.types.Object:
        x0, y0, z0 = self.v(lo_um)
        x1, y1, z1 = self.v(hi_um)
        verts = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                 (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        return bc.mesh_object(name, verts, faces, material_=mat, collection=collection)

    def _world(self, scene) -> None:
        """Background colour for camera rays, a separate (dimmer) environment for lighting."""
        t = self.theme
        world = bpy.data.worlds.new("World")
        scene.world = world
        nt = world.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputWorld")
        cam_bg = nt.nodes.new("ShaderNodeBackground")
        cam_bg.inputs["Color"].default_value = (*bc.srgb_to_linear(t["bg"]), 1.0)
        cam_bg.inputs["Strength"].default_value = 1.0
        env = nt.nodes.new("ShaderNodeBackground")
        env.inputs["Color"].default_value = (*bc.srgb_to_linear(t["env"]), 1.0)
        env.inputs["Strength"].default_value = t["env_strength"]
        lp = nt.nodes.new("ShaderNodeLightPath")
        mix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
        nt.links.new(env.outputs["Background"], mix.inputs[1])
        nt.links.new(cam_bg.outputs["Background"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    @staticmethod
    def _camera_only(ob) -> None:
        for attr in ("visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter",
                     "visible_shadow"):
            if hasattr(ob, attr):
                setattr(ob, attr, False)

    def _scale_bars(self) -> None:
        """Scale bars in µm that lie IN the scene (foreshortened exactly like the part along the same axis):
        the two horizontal bars run along the substrate edges nearest the camera (never hidden behind the part),
        the z bar stands at the image-left corner of the near edge.  Labels are drawn in camera space at the
        projected bar tips, so the part can never cover them."""
        t, d = self.theme, self.framing["direction"]
        C = [(x, y) for x in (self.sub_lo[0], self.sub_hi[0]) for y in (self.sub_lo[1], self.sub_hi[1])]
        depth = [c[0] * d[0] + c[1] * d[1] for c in C]
        n_i = max(range(4), key=lambda i: depth[i])                # corner nearest the camera
        N = C[n_i]
        nbrs = [c for c in C if (c[0] == N[0]) != (c[1] == N[1])]  # the two corners sharing one edge with N
        uv = {c: sj.project([(c[0], c[1], 0.0)], d)[0] for c in nbrs}
        A = min(nbrs, key=lambda c: uv[c][0])                      # image-left neighbour
        Bc = max(nbrs, key=lambda c: uv[c][0])                     # image-right neighbour
        inset = 0.35 * self.margin_um

        def into(c):                                               # move a corner `inset` into the substrate
            return (c[0] + (inset if c[0] == self.sub_lo[0] else -inset),
                    c[1] + (inset if c[1] == self.sub_lo[1] else -inset))
        a, n, b = into(A), into(N), into(Bc)
        Lxy = sj.nice_length(0.3 * self.ext_xy)
        hz = max(self.hi[2] - self.lo[2], self.hb_um)
        Lz = sj.nice_length(min(max(0.6 * hz, self.hb_um), 0.6 * self.ext_xy))
        w = 0.0045 * self.ortho_um                                 # bar thickness, µm (display: ~4 px at any size)

        def towards(p, q, L):
            dx, dy = q[0] - p[0], q[1] - p[1]
            m = math.hypot(dx, dy) or 1.0
            L = min(L, 0.9 * m)
            return (p[0] + dx / m * L, p[1] + dy / m * L), ("x" if abs(dx) > abs(dy) else "y")
        tip1, ax1 = towards(a, n, Lxy)                             # along the near edge, from the left corner
        tip2, ax2 = towards(n, b, Lxy)                             # along the other near edge, from N
        self.mat_bar = bc.emission_material("ScaleBar", t["bar"])

        def bar(name, p, q, z0, z1):
            lo = [min(p[0], q[0]) - w / 2, min(p[1], q[1]) - w / 2, z0]
            hi = [max(p[0], q[0]) + w / 2, max(p[1], q[1]) + w / 2, z1]
            self._camera_only(self._box(name, lo, hi, self.mat_bar, self.col_overlay))
        bar(f"Scale_{ax1}", a, tip1, 0.0, w)
        bar(f"Scale_{ax2}", n, tip2, 0.0, w)
        bar("Scale_z", a, a, 0.0, Lz)
        L1 = math.dist(a, tip1)
        L2 = math.dist(n, tip2)
        cu, cv = self.framing["centre_uv"]
        size_frac = 0.020
        gap = 0.012 * self.ortho_um
        self.scale_labels = []
        for axis, base, tip, L in ((ax1, (a[0], a[1], 0.0), (tip1[0], tip1[1], 0.0), L1),
                                   (ax2, (n[0], n[1], 0.0), (tip2[0], tip2[1], 0.0), L2),
                                   ("z", (a[0], a[1], 0.0), (a[0], a[1], Lz), Lz)):
            (u0, v0), (u1, v1) = sj.project([base, tip], d)
            if axis == "z":                                        # beside the top of the z bar, to its left
                u, v, ax_, ay_ = u1 - gap, v1, "RIGHT", "CENTER"
            else:                                                  # under the middle of the bar
                u, v, ax_, ay_ = (u0 + u1) / 2, min(v0, v1) - gap, "CENTER", "TOP"
            txt = f"{L:g} µm ({axis})"
            self._hud_text(f"ScaleLabel_{axis}", txt, u - cu, v - cv, size_frac, t["text"], align_x=ax_, align_y=ay_)
            self.scale_labels.append((u, v))
        self.scale_bar = {"xy_um": Lxy, "z_um": Lz, "corner_um": list(a), "axes": [ax1, ax2, "z"]}

    # --- HUD (camera space) ---
    def _hud_text(self, name, body, u, v, size_frac, color, align_x="LEFT", align_y="TOP"):
        if color not in self._hud_mats:
            self._hud_mats[color] = bc.emission_material(f"HUD_{len(self._hud_mats)}", color)
        mat = self._hud_mats[color]
        ob = bc.add_text(body, (0.0, 0.0, 0.0), self.bu(size_frac * self.ortho_um), material_=mat,
                         align_x=align_x, align_y=align_y, name=name, collection=self.col_overlay)
        ob.parent = self.cam
        ob.location = (self.bu(u), self.bu(v), -self.hud_depth)
        self._camera_only(ob)
        return ob

    def _hud_swatch(self, name, u, v, s_um, color):
        s = self.bu(s_um)
        x, y = self.bu(u), self.bu(v)
        mat = bc.emission_material(f"Swatch_{name}", color)
        ob = bc.mesh_object(name, [(x, y, 0), (x + s, y, 0), (x + s, y + s, 0), (x, y + s, 0)], [(0, 1, 2, 3)],
                            material_=mat, collection=self.col_overlay)
        ob.parent = self.cam
        ob.location = (0.0, 0.0, -self.hud_depth)
        self._camera_only(ob)
        return ob

    def _hud(self) -> None:
        """Camera-space overlay.  Top-left: title, run line, then (still) the FAIL / warn layer list or
        (animation) the current layer line + up to two lines of its explanation.  Top-right: legend.
        Bottom-left: one provenance line.  Sizes are fractions of the frame width (ours)."""
        t, S = self.theme, self.S
        W = self.ortho_um
        H = W * self.aspect
        m = 0.03 * W
        x0, y = -W / 2 + m, H / 2 - m
        prof = S.get("profile", {})
        sc = S.get("scale") or {}
        scale_txt = (f"x{sc['factor']:.4g} -> {sc.get('height_um', 0):.0f} µm tall" if sc.get("factor")
                     else (S.get("scale_note") or "")[:60])
        name = str(S.get("name", "?"))
        name = name if len(name) <= 40 else name[:38] + "…"
        self._hud_text("HUD_title", f"{name}   {scale_txt}", x0, y, 0.026, t["text"])
        y -= 0.040 * W
        line2 = (f"{self.N} layers (k = 0-{self.N - 1}) x {prof.get('layer_height_um', 0):g} µm [ASSUMED layer "
                 f"height] · droplet {prof.get('droplet_um', 0):g} µm · critical {prof.get('critical_angle_deg', 0):g}°")
        self._hud_text("HUD_sub", line2, x0, y, 0.016, t["subtext"])
        y -= 0.030 * W
        y_line3 = y
        # legend (top right)
        xr = W / 2 - m
        sw = 0.016 * W
        self.hud_fail_line = None
        if self.cfg.color == "status":
            cnt = {s: 0 for s in ("ok", "warn", "fail")}
            for L in self.layers:
                cnt[L["status"]] += 1
            entries = [("fail", f"FAIL {cnt['fail']}"), ("warn", f"warn {cnt['warn']}"), ("ok", f"ok {cnt['ok']}")]
            xl = xr - 0.16 * W
            for i, (key, txt) in enumerate(entries):
                yy = H / 2 - m - i * 0.027 * W
                self._hud_swatch(f"legend_{key}", xl, yy - sw, sw, t[key])
                plural = " layer" if cnt[key] == 1 else " layers"
                self._hud_text(f"HUD_leg_{key}", txt + plural, xl + 1.5 * sw, yy, 0.017, t["text"])
            fails = [k for k, L in enumerate(self.layers) if L["status"] == "fail"]
            warns = [k for k, L in enumerate(self.layers) if L["status"] == "warn"]
            codes = sorted({c for L in self.layers if L["status"] != "ok" for c in L.get("codes", [])})
            line = (f"FAIL layers k = {ranges_text(fails, 6)}" if (fails or not warns) else "no FAIL layer")
            if not fails and not warns:
                line = "no WARN or FAIL layer"
            if warns:
                line += f"   ·   warn k = {ranges_text(warns, 3)}"
            if codes:
                line += f"   ·   {', '.join(codes)}"
            if len(line) > 100:                                    # keep clear of the legend (top right)
                line = f"FAIL k = {ranges_text(fails, 4)}" + (f"   ·   warn k = {ranges_text(warns, 2)}" if warns else "")
            self.hud_fail_line = self._hud_text("HUD_fails", line, x0, y_line3, 0.016, t["text"])
        else:
            z0, z1 = self.layers[0]["z_um"], self.layers[-1]["z_um"]
            n = 8
            xl = xr - n * sw
            for i in range(n):
                self._hud_swatch(f"ramp_{i}", xl + i * sw, H / 2 - m - sw, sw, sj.viridis(i / (n - 1)))
            self._hud_text("HUD_ramp", f"z {z0:.0f} - {z1:.0f} µm", xr, H / 2 - m - 1.5 * sw, 0.017, t["text"],
                           align_x="RIGHT")
        status_src = "status: SliceResult.layer_status()" if self.cfg.color == "status" else "colour: height"
        bead_txt = (f"planned deposition, not a print simulation · trace {self.lw_um:g} x {self.hb_um:g} µm [ASSUMED] · "
                    f"pillar layer = disc Ø 2·ArcR · {status_src} · scale bars on the substrate")
        self._hud_text("HUD_bead", bead_txt, x0, -H / 2 + m, 0.0135, t["subtext"], align_y="BOTTOM")
        self.hud_layer = self._hud_text("HUD_layer", " ", x0, y_line3, 0.019, t["text"])
        self.hud_explain = self._hud_text("HUD_explain", " ", x0, y_line3 - 0.028 * W, 0.0128, t["text"])
        self.hud_layer.hide_render = self.hud_explain.hide_render = True

    def build(self):
        cfg, t = self.cfg, self.theme
        self.layout()
        scene = bc.reset_scene(self.upb, name=f"ajslice_{self.S.get('name', 'scene')}")
        self.scene = scene
        self._world(scene)
        self.col_beads = bpy.data.collections.new("Beads")
        self.col_spots = bpy.data.collections.new("OverhangSpots")
        self.col_overlay = bpy.data.collections.new("Overlay")
        for c in (self.col_beads, self.col_spots, self.col_overlay):
            scene.collection.children.link(c)
        self.mat_bead = self._bead_material("Bead", glow=False)
        self.mat_bead_now = self._bead_material("BeadCurrentLayer", glow=True)
        self.mat_spot = bc.emission_material("OverhangSpot", t["fail"], strength=1.0)
        t0 = time.time()
        for k in range(self.N):
            obs = [o for o in (self._layer_curve(k), self._layer_discs(k)) if o is not None]
            if obs:
                self.layer_obj[k] = obs
            sp = self._spots_curve(k)
            if sp is not None:
                self.spot_obj[k] = sp
        bc.log(f"beads: {self.stats['objects']} layer objects, {self.stats['splines']:,} path curves "
               f"({self.lw_um:g} µm line width), {self.stats['discs']:,} pillar discs (Ø 2·ArcR), "
               f"{self.stats['points_drawn']:,} points drawn of {self.stats['points_in']:,} path points "
               f"(display simplification {self.simplify_um:.3g} µm; bevel res {self.bevel_res}) in {time.time() - t0:.1f} s")
        # substrate (top face at z = 0, under layer 0)
        mat_sub = bc.material("Substrate", t["substrate"], roughness=0.85)
        thick = 0.012 * self.ext_xy
        self.substrate = self._box("Substrate", [self.sub_lo[0], self.sub_lo[1], -thick],
                                   [self.sub_hi[0], self.sub_hi[1], 0.0], mat_sub)
        if cfg.ghost:
            self._ghost()
        # camera
        fr = self.framing
        diag = math.dist(self.lo_all, self.hi_all) + 2 * self.margin_um
        D = 4.0 * diag
        loc = [fr["target"][i] + fr["direction"][i] * D for i in range(3)]
        self.cam = bc.add_camera(scene, self.v(loc), self.v(fr["target"]), ortho_scale=self.bu(self.ortho_um),
                                 clip=(self.bu(0.01 * D), self.bu(3.0 * D)))
        self.cam.data.sensor_fit = "HORIZONTAL"                    # ortho_scale = frame WIDTH for any aspect
        self.hud_depth = self.bu(0.25 * D)
        bc.light_rig(scene, self.v(fr["target"]), distance=self.bu(2.0 * diag), key_power=t["key"],
                     camera_dir=Vector(fr["direction"]))
        self._hud_mats: dict = {}
        self._scale_bars()
        if not cfg.no_hud:
            self._hud()
        else:
            self.hud_layer = self.hud_explain = self.hud_fail_line = None
        bc.configure_render(scene, cfg)
        return scene

    def _ghost(self) -> None:
        g = self.S["ghost"]
        verts, faces = sj.read_binary_stl(self.path.parent / g["stl"])
        f = float(g.get("to_um", 1000.0 if g.get("units") == "mm" else 1.0)) / self.upb
        ob = bc.mesh_object("Ghost", np.asarray(verts, np.float64) * f, faces,
                            material_=bc.material("Ghost", self.theme["ghost"], roughness=0.6, alpha=0.16))
        ob.visible_shadow = False
        self.ghost = ob
        bc.log(f"ghost: {len(faces):,} faces from {g['stl']}")

    def measure(self) -> dict:
        """Drawn sizes in µm, read back from Blender (for --check-only and the tests): the first pillar disc's
        x / y diameter and height; the first path layer's bead height and (x-extent of the drawn layer − x-extent
        of its points) = the line width at an x-extreme."""
        bpy.context.view_layer.update()
        out = {}
        for k, obs in sorted(self.layer_obj.items()):
            for ob in obs:
                d = ob.dimensions * self.upb
                if ob.type == "MESH" and "disc_d_um" not in out:
                    co = np.empty(len(ob.data.vertices) * 3)
                    ob.data.vertices.foreach_get("co", co)
                    first = co.reshape(-1, 3)[:2 * self.disc_n] * self.upb   # the first disc's own vertices
                    ext = first.max(axis=0) - first.min(axis=0)
                    out.update(disc_d_um=round(float(max(ext[0], ext[1])), 3), disc_h_um=round(float(ext[2]), 3),
                               disc_k=k, disc_arcr_um=self.layers[k]["arcs"][0]["r"],
                               disc_rp_um=self.layers[k]["arcs"][0].get("rp"))
                if ob.type == "CURVE" and "path_h_um" not in out:
                    xs = [x for pth in self.layers[k]["paths"] for x, _ in pth["pts"]]
                    out.update(path_h_um=round(d.z, 3), path_k=k, path_dx_um=round(d.x - (max(xs) - min(xs)), 3))
        return out

    # --- per-frame state ---
    def show_upto(self, k_top: int | None, spots_all: bool = False) -> None:
        """k_top None = the whole part (still); else layers 0..k_top visible, k_top glowing."""
        for k, obs in self.layer_obj.items():
            hide = k_top is not None and k > k_top
            mat = self.mat_bead_now if (k_top is not None and k == k_top) else self.mat_bead
            for ob in obs:
                if ob.hide_render != hide:
                    ob.hide_render = hide
                if ob.data.materials[0] != mat:
                    ob.data.materials[0] = mat
        for k, ob in self.spot_obj.items():
            ob.hide_render = not ((k_top is not None and k == k_top) or (k_top is None and spots_all))
        if self.hud_layer is None:
            return
        if k_top is None:
            self.hud_layer.hide_render = self.hud_explain.hide_render = True
            return
        L = self.layers[k_top]
        st = STATUS_LABEL[L["status"]]
        codes = f" ({', '.join(L['codes'])})" if L.get("codes") else ""
        empty = "" if k_top in self.layer_obj else " · empty layer (nothing deposited)"
        self.hud_layer.data.body = (f"layer k = {k_top} of 0-{self.N - 1}  ·  z = {L['z_um']:.1f} µm  ·  "
                                    f"{st}{codes}{empty}")
        ex = L.get("explain") or {}
        lines = []
        if ex.get("text"):
            w = textwrap.wrap(ex["text"], 140)
            lines += w[:3]
            if len(w) > 3:
                lines[-1] += " …"
        for o in (ex.get("other") or [])[:1]:
            w = textwrap.wrap(o, 140)
            lines.append(w[0] + (" …" if len(w) > 1 else ""))
        spots = ex.get("spots") or []
        if spots:
            lines.append(f"[{len(spots)} overhang spot{'s' if len(spots) != 1 else ''} of this layer ringed in red; "
                         "full text: ajslice explain / the scene JSON]")
        self.hud_explain.data.body = "\n".join(lines) if lines else " "
        self.hud_layer.hide_render = False
        self.hud_explain.hide_render = not lines


def blender_projection_check(B: "Builder", corners_um) -> tuple[float, bool]:
    """Project the part / substrate corners and the scale-bar tips with Blender's own camera
    (world_to_camera_view) and with scene_json's orthographic maths (used to place the overlay labels).
    Returns (largest difference in pixels, every corner inside the camera view)."""
    from bpy_extras.object_utils import world_to_camera_view
    bpy.context.view_layer.update()
    w, h = B.cfg.resolution
    cu, cv = B.framing["centre_uv"]
    pts = list(corners_um)
    sb = B.scale_bar
    pts += [(sb["corner_um"][0], sb["corner_um"][1], 0.0), (sb["corner_um"][0], sb["corner_um"][1], sb["z_um"])]
    worst, inside = 0.0, True
    for p, (u, v) in zip(pts, sj.project(pts, B.framing["direction"])):
        c = world_to_camera_view(B.scene, B.cam, Vector(B.v(p)))
        ours_x = 0.5 + (u - cu) / B.ortho_um
        ours_y = 0.5 + (v - cv) / (B.ortho_um * B.aspect)
        worst = max(worst, abs(c.x - ours_x) * w, abs(c.y - ours_y) * h)
        if p in corners_um:
            inside = inside and (-1e-6 <= c.x <= 1 + 1e-6) and (-1e-6 <= c.y <= 1 + 1e-6)
    return worst, inside


def output_names(cfg, scene_dict) -> dict:
    variant = cfg.theme + ("_height" if cfg.color == "height" else "") + ("_ghost" if cfg.ghost else "")
    base = f"{scene_dict.get('name', 'scene')}_{variant}"
    upto = f"_k{cfg.upto:05d}" if cfg.upto is not None else ""
    return {"still": f"{base}{upto}_still.png", "anim": f"{base}_buildup.mp4", "blend": f"{base}{upto}.blend"}


def main() -> None:
    argv = _script_argv()
    cfg = bc.parse_cli(RENDER_DEFAULTS, script=HERE, description=__doc__, extra=_extra_flags)
    if not cfg.check_only and not any(a == "--out" or a.startswith("--out=") for a in argv):
        raise SystemExit("--out is required (the default would write inside the ajslice package)")
    bc.log(f"helpers: {HELPERS}")
    scene_path = Path(cfg.scene).expanduser().resolve()
    if not scene_path.is_file():
        raise SystemExit(f"no such scene file: {scene_path}")
    S = sj.load_scene(scene_path)
    probs = sj.validate_scene(S, scene_dir=scene_path.parent)
    if cfg.ghost and not S.get("ghost"):
        probs.append("--ghost: the scene has no ghost mesh (exported with --no-ghost)")
    if cfg.upto is not None and not 0 <= cfg.upto < len(S.get("layers") or []):
        probs.append(f"--upto {cfg.upto}: the scene has layers k = 0..{len(S.get('layers') or []) - 1}")
    if probs:
        for p in probs:
            print(f"scene problem: {p}", flush=True)
        raise SystemExit(f"{scene_path.name}: {len(probs)} problem(s) — nothing rendered")
    n_frames = min(int(cfg.n_frames), len(S["layers"]))
    names = output_names(cfg, S)
    B = Builder(cfg, S, scene_path)
    B.build()
    corners = sj.box_corners(B.lo_all, B.hi_all) + sj.box_corners(B.sub_lo, B.sub_hi)
    framed = sj.in_frame(corners, B.framing)
    cam_dev_px, cam_in_view = blender_projection_check(B, corners)
    frames = sj.frame_layers(B.N, n_frames)
    info = {"script": f"ajslice.render.blender_build {SCRIPT_VERSION}", "scene": scene_path.name,
            "scene_sha256": sha256_file(scene_path), "ajslice": (S.get("generator") or {}).get("version"),
            "status": "SliceResult.layer_status" if "layer_status" in str(S.get("status_source")) else "plan flags",
            "bead": f"[ASSUMED] trace {B.lw_um:g}x{B.hb_um:g} um; pillar disc 2R", "theme": cfg.theme,
            "color": cfg.color,
            "ghost": bool(cfg.ghost), "engine": cfg.engine, "samples": cfg.samples,
            "res": f"{cfg.resolution[0]}x{cfg.resolution[1]}", "bars_um": f"{B.scale_bar['xy_um']:g}/{B.scale_bar['z_um']:g}",
            "um_per_bu": B.upb, "simplify_um": round(B.simplify_um, 3),
            "helpers": "workspace bpy_common" if bc is not _Fallback else "ajslice fallback"}
    info = sj.fit_note(info, drop_order=("helpers", "simplify_um", "um_per_bu", "res", "samples", "engine", "bars_um",
                                         "ajslice", "color", "theme", "status"))
    bc.stamp_provenance(B.scene, info)
    if cfg.check_only:
        print(f"check-only: OK | {S.get('name')} | {B.N} layers ({S['status_counts']}) | {B.stats['objects']} layer "
              f"objects, {B.stats['splines']:,} curves, {B.stats['points_drawn']:,} points drawn | 1 BU = {B.upb:g} µm "
              f"| frame width {B.ortho_um:.1f} µm ({B.px_um:.3g} µm/px) | part + substrate in frame: {framed} "
              f"(Blender camera: {cam_in_view}, projection vs ours ≤ {cam_dev_px:.3f} px) | "
              f"scale bars {B.scale_bar['xy_um']:g} / {B.scale_bar['z_um']:g} µm | animation {len(frames)} frames "
              f"(k = {frames[0]}..{frames[-1]}) | would write {names['still']}, {names['anim']} "
              f"in {cfg.out} | helpers: {HELPERS}", flush=True)
        print(f"check-only geometry: line width {B.lw_um:g} µm, layer height {B.hb_um:g} µm | measured "
              + json.dumps(B.measure(), separators=(",", ":")), flush=True)
        if cfg.upto is not None:                                   # the overlay of --upto K, without rendering
            B.show_upto(cfg.upto)
            if B.hud_layer is not None:
                print(f"check-only --upto {cfg.upto}: {B.hud_layer.data.body.strip()} | explanation lines: "
                      + (" // ".join(B.hud_explain.data.body.splitlines()) if not B.hud_explain.hide_render else "none")
                      + f" | spot markers shown: {sum(not o.hide_render for o in B.spot_obj.values())}", flush=True)
        if not (framed and cam_in_view):
            raise SystemExit("check-only: the part or the substrate leaves the frame")
        if cam_dev_px > 0.5:
            raise SystemExit(f"check-only: Blender's camera and the overlay maths disagree by {cam_dev_px:.2f} px")
        return
    outs = bc.prepare_outputs(cfg, still=names["still"], anim=names["anim"], blend=names["blend"])
    if hasattr(bc, "audit_external_data"):
        try:
            bc.audit_external_data(raise_on_violation=False, extra_roots=[HERE.parent])
        except Exception as exc:  # noqa: BLE001
            bc.log(f"audit skipped: {exc!r}")
    if outs.get("still"):
        if cfg.upto is not None:
            if B.hud_fail_line is not None:
                B.hud_fail_line.hide_render = True                 # the layer line takes its place
            B.show_upto(cfg.upto)
        else:
            B.show_upto(None, spots_all=cfg.spots)
        bc.render_still(B.scene, outs["still"])
        if B.hud_fail_line is not None:
            B.hud_fail_line.hide_render = False
    if outs.get("anim"):
        if B.hud_fail_line is not None:
            B.hud_fail_line.hide_render = True                     # the layer line replaces it in the animation

        def update(_t: float, i: int) -> None:
            B.show_upto(frames[i])
        bc.render_loop(B.scene, outs["anim"], update, n_frames=len(frames), fps=cfg.fps)
    if outs.get("blend"):
        B.show_upto(None, spots_all=cfg.spots)
        bc.save_blend(outs["blend"])
    print("wrote: " + ", ".join(str(p) for p in outs.values() if p), flush=True)


if __name__ == "__main__":
    bc.run_main(main)
