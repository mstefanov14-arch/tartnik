"""ajslice.render — 3D renders of the PLANNED line deposition (v0.4, module).

    python -m ajslice.render export <stl> [slice flags] --out DIR     → <name>_scene.json (+ ghost STL)
    python -m ajslice.render render --scene DIR/<name>_scene.json --out DIR [--preview] [--theme white] …
    blender --factory-startup -b -P <ajslice>/render/blender_build.py -- --scene … --out … [--preview]

`scene_json` has no bpy and no heavy import-time dependencies (Blender loads it by file path);
`blender_build` runs inside Blender only — it is never imported here.  See docs/RENDER.md.
"""
from .scene_json import (SCENE_FORMAT, SCENE_VERSION, load_scene, plan_to_scene, validate_scene,  # noqa: F401
                         write_scene)

__all__ = ["SCENE_FORMAT", "SCENE_VERSION", "plan_to_scene", "validate_scene", "write_scene", "load_scene"]
