"""
ajslice.gui.pick — click-picking a body in the model view, without OpenGL (Qt-free: numpy and trimesh).

A click is turned into a ray from the view's own camera and the ray is cast against the model's triangles in Python,
so a pick needs no GL context (it runs, and is tested, offscreen):

1. `camera_mvp` builds the matrix the 3D view draws with — pyqtgraph's orbit camera (centre, distance, elevation,
   azimuth, field of view; `GLViewWidget.viewMatrix` / `projectionMatrix`) and the view's Z display scale
   (`view3d.GLView.viewMatrix`) — from the camera's numbers alone.
2. `pixel_ray` inverts it: the pixel's points on the near and the far plane give the ray (world µm, the display frame
   of `viewdata.ModelData`).
3. `BodyPicker` casts the ray, moved into the frame the bodies were found in, against the prepared model's triangles
   (`trimesh` ray–triangle test) and returns the body of the nearest triangle hit.

`face_bodies` gives each face of the mesh on screen its body (for colouring the bodies and the selection).
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np


# --------------------------------------------------------------------------- #
# the camera
# --------------------------------------------------------------------------- #
def _rot(angle_deg: float, axis: Sequence[float]) -> np.ndarray:
    """A 4×4 rotation by `angle_deg` about `axis`, counter-clockwise looking down the axis (QMatrix4x4.rotate)."""
    x, y, z = (float(v) for v in axis)
    n = math.sqrt(x * x + y * y + z * z)
    x, y, z = x / n, y / n, z / n
    a = math.radians(float(angle_deg))
    c, s = math.cos(a), math.sin(a)
    t = 1.0 - c
    m = np.eye(4)
    m[:3, :3] = [[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                 [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                 [t * x * z - s * y, t * y * z + s * x, t * z * z + c]]
    return m


def _translate(x: float, y: float, z: float) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def camera_mvp(center: Sequence[float], distance: float, elevation: float, azimuth: float, fov: float, width: int,
               height: int, zscale: float = 1.0) -> np.ndarray:
    """The 4×4 projection × view matrix of the 3D view's camera (column vectors: clip = M @ [x, y, z, 1]): the
    perspective frustum with near = distance / 1000 and far = distance × 1000, then the orbit camera (back by the
    distance, tilted by elevation − 90°, turned by −(azimuth + 90°) about Z, centre moved to the origin) and last the
    Z display scale — the order pyqtgraph and `view3d.GLView` compose them in."""
    w, h = max(1, int(width)), max(1, int(height))
    d = float(distance)
    near, far = d * 0.001, d * 1000.0
    r = near * math.tan(0.5 * math.radians(float(fov)))
    t = r * h / w
    proj = np.array([[near / r, 0.0, 0.0, 0.0],
                     [0.0, near / t, 0.0, 0.0],
                     [0.0, 0.0, -(far + near) / (far - near), -2.0 * far * near / (far - near)],
                     [0.0, 0.0, -1.0, 0.0]])
    cx, cy, cz = (float(v) for v in center)
    view = (_translate(0.0, 0.0, -d) @ _rot(float(elevation) - 90.0, (1, 0, 0))
            @ _rot(float(azimuth) + 90.0, (0, 0, -1)) @ _translate(-cx, -cy, -cz)
            @ np.diag([1.0, 1.0, float(zscale), 1.0]))
    return proj @ view


def view_camera(view: Any) -> dict:
    """The numbers of a 3D view's camera (a `view3d` GL view: its `opts`, size and Z scale) as `camera_mvp` takes them
    (`center` as a tuple, so the dict holds no Qt object)."""
    o = view.opts
    c = o["center"]
    return {"center": (float(c.x()), float(c.y()), float(c.z())), "distance": float(o["distance"]),
            "elevation": float(o["elevation"]), "azimuth": float(o["azimuth"]), "fov": float(o["fov"]),
            "width": int(view.width()), "height": int(view.height()), "zscale": float(getattr(view, "zscale", 1.0))}


def pixel_ray(mvp: np.ndarray, width: int, height: int, sx: float, sy: float) -> tuple[np.ndarray, np.ndarray]:
    """(origin, unit direction) in world coordinates of the ray through pixel (sx, sy) (logical px from the view's top
    left): the pixel's points on the near and the far plane, through the inverse of `mvp`."""
    w, h = max(1, int(width)), max(1, int(height))
    x = 2.0 * float(sx) / w - 1.0
    y = 1.0 - 2.0 * float(sy) / h
    inv = np.linalg.inv(np.asarray(mvp, dtype=np.float64))
    pts = []
    for z in (-1.0, 1.0):
        p = inv @ np.array([x, y, z, 1.0])
        pts.append(p[:3] / p[3])
    o, f = pts
    d = f - o
    return o, d / np.linalg.norm(d)


def project(mvp: np.ndarray, width: int, height: int, xyz: Sequence[float]) -> tuple[float, float]:
    """The pixel (sx, sy) where world point `xyz` is drawn (the inverse of `pixel_ray`; tests and checks)."""
    p = np.asarray(mvp, dtype=np.float64) @ np.r_[np.asarray(xyz, dtype=np.float64), 1.0]
    ndc = p[:3] / p[3]
    return (ndc[0] + 1.0) * 0.5 * int(width), (1.0 - ndc[1]) * 0.5 * int(height)


def camera_ray(camera: dict, sx: float, sy: float) -> tuple[np.ndarray, np.ndarray]:
    """`pixel_ray` of a `view_camera` dict."""
    c = camera
    m = camera_mvp(c["center"], c["distance"], c["elevation"], c["azimuth"], c["fov"], c["width"], c["height"],
                   c.get("zscale", 1.0))
    return pixel_ray(m, c["width"], c["height"], sx, sy)


# --------------------------------------------------------------------------- #
# frames: the display (µm) → the mesh on screen (mm) → the prepared model the bodies were found in (mm)
# --------------------------------------------------------------------------- #
def display_to_mesh(points_um: np.ndarray, offset_um: Sequence[float], scale: float) -> np.ndarray:
    """The display frame of `viewdata.model_data` (mesh mm × 1000 × scale − offset) back to the mesh's mm."""
    return (np.asarray(points_um, dtype=np.float64) + np.asarray(offset_um, dtype=np.float64)) / (1000.0 * float(scale))


def mesh_shift(mesh_on_screen: Any, prepared: Any) -> np.ndarray:
    """What the preparation at ×1 moved the model by (mm): the XY centring and the drop to the plate.  Repair adds
    faces on existing vertices only, so the bounds tell the shift."""
    return np.asarray(prepared.bounds[0], dtype=np.float64) - np.asarray(mesh_on_screen.bounds[0], dtype=np.float64)


# --------------------------------------------------------------------------- #
# the bodies
# --------------------------------------------------------------------------- #
class BodyPicker:
    """The bodies of one prepared model, for picking and colouring.  `prepared`: the mesh the bodies were found in
    (`multimat_bodies.split_bodies`); `bodies`: theirs (numbers and face indices)."""

    def __init__(self, prepared: Any, bodies: Sequence[Any]) -> None:
        self.prepared = prepared
        nf = len(prepared.faces)
        fb = np.zeros(nf, dtype=np.int64)
        for b in bodies:
            fb[np.asarray(b.faces, dtype=np.int64)] = int(b.number)
        self.face_body = fb                      # 0: a face in no body (none, after a split)
        self.numbers = [int(b.number) for b in bodies]
        self._ray = None

    def _intersector(self):
        if self._ray is None:
            from trimesh.ray.ray_triangle import RayMeshIntersector
            self._ray = RayMeshIntersector(self.prepared)
        return self._ray

    def pick_face(self, origin: Sequence[float], direction: Sequence[float]) -> Optional[int]:
        """The prepared model's face the ray hits first (frame of the prepared model), None for a miss."""
        o = np.asarray(origin, dtype=np.float64).reshape(1, 3)
        d = np.asarray(direction, dtype=np.float64).reshape(1, 3)
        tri, _ray, loc = self._intersector().intersects_id(o, d, multiple_hits=True, return_locations=True)
        if len(tri) == 0:
            return None
        t = (np.asarray(loc) - o) @ d[0]
        ok = t > 0
        if not np.any(ok):
            return None
        i = int(np.argmin(np.where(ok, t, np.inf)))
        return int(tri[i])

    def pick(self, origin: Sequence[float], direction: Sequence[float]) -> Optional[int]:
        """The body the ray hits first (its number), None for a miss."""
        f = self.pick_face(origin, direction)
        if f is None:
            return None
        n = int(self.face_body[f])
        return n or None

    def face_bodies(self, mesh_on_screen: Any) -> np.ndarray:
        """The body of every face of the mesh on screen: by index where the prepared model kept the faces as they were
        (the same faces first, in the same order), else the body of the nearest face centre (the model was written and
        read again: a turned or an embedded model)."""
        f0 = np.asarray(mesh_on_screen.faces, dtype=np.int64)
        fp = np.asarray(self.prepared.faces, dtype=np.int64)
        n = len(f0)
        if n and len(fp) >= n and np.array_equal(np.sort(fp[:n], axis=1), np.sort(f0, axis=1)):
            return self.face_body[:n].copy()
        if not n:
            return np.zeros(0, dtype=np.int64)
        from scipy.spatial import cKDTree
        shift = mesh_shift(mesh_on_screen, self.prepared)
        c0 = np.asarray(mesh_on_screen.triangles_center, dtype=np.float64) + shift
        cp = np.asarray(self.prepared.triangles_center, dtype=np.float64)
        _, idx = cKDTree(cp).query(c0)
        return self.face_body[idx]


__all__ = ["camera_mvp", "view_camera", "pixel_ray", "project", "camera_ray", "display_to_mesh", "mesh_shift",
           "BodyPicker"]
