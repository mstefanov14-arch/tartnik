"""ajslice.slicer — mesh → SliceLayers → Columns / PathFeatures + overhang analysis."""
from .slice import slice_mesh, layer_heights, layer_summary, polygon_min_width, is_thinner_than
from .classify import classify, ClassifyResult, wall_centrelines
from .fill import raster_fill, spiral_fill, is_near_circular
from .overhang import mesh_overhang, OverhangReport, column_lean_report, face_colors, face_inclination_deg

__all__ = [
    "slice_mesh", "layer_heights", "layer_summary", "polygon_min_width", "is_thinner_than",
    "classify", "ClassifyResult", "wall_centrelines", "raster_fill", "spiral_fill", "is_near_circular",
    "mesh_overhang", "OverhangReport", "column_lean_report", "face_colors", "face_inclination_deg",
]
