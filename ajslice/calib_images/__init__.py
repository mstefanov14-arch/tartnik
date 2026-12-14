"""
ajslice.calib_images — calibration from photos (v1.1 Phase 2, module; calibration imaging guide).

process rule: "Calibration from photos would be great", "You have the Keyence images as a reference already".
Today he fills `<name>_measurements.csv` by hand; this package fills it from images (optical top / side views,
Keyence height-map screenshots, SEM TIFFs), each value with a confidence, an overlay and the method, for review —
then `ajslice calibrate-fit DIR/measurements.csv` (or the joint coupon's `--fit`) runs unchanged.

FROZEN API (2026-11-02) — the GUI page (module) builds on exactly these names:

    load_image(path) -> Image
    scale_from_metadata(img) -> Scale | None
    scale_from_bar(img, p0, p1, length_um) -> Scale
    find_scale_bar(img) -> ((x0, y), (x1, y)) | None
    scale_from_pitch(img, features, pitch_um) -> Scale
    load_feature_map(source, profile=None) -> FeatureMap          # .lsp path | "auto" | "joint"
    register(img, feature_map, anchors, *, view="top", flip_y=True, scale=None) -> Registration
    refine_registration(img, reg, *, feature_ids=None, search_um=150) -> Registration
    auto_register(img, feature_map, scale, *, groups=None, max_rotation_deg=8) -> Registration | None
    detect_features(img, reg) -> list[Detected]
    measure(img, reg, feature, kind, *, height_map=None, dark=True, **opts) -> Measurement
    measure_all(img, reg, *, view=None, height_map=None, feature_ids=None, kinds=None) -> list[Measurement]
    read_height_map(img, colorbar_box, z_range_um, *, map_box=None, max_residual=40) -> HeightMap
    review_table(measurements, *, feature_map=None, sheet="coupon", include_blank=True) -> list[dict]
    render_overlay(img, overlays, *, max_px=1600, title="") -> bytes
    write_outputs(rows, overlays, out_dir, *, provenance=None, sheet="coupon", overwrite=False) -> dict
    classify_images(folder, feature_map=None, *, pattern="*") -> list[ImageClass]
    analyze_image(img, feature_map, spec) -> ImageResult           # one image, one spec (the --anchors JSON entry)
    calibrate_images(paths, feature_map, specs, out_dir, ...) -> dict   # the CLI: images → CSV + overlays + provenance

Raw images are read, never modified, moved or re-saved.  Every number is (ours); assumptions are marked [ASSUMED].
"""
from __future__ import annotations

from .types import (ACCEPT_CONFIDENCE, MEASURE_KINDS, SHEET_MEASURE, VIEWS, Anchor, Detected, DesignFeature,
                    FeatureMap, HeightMap, Image, ImageClass, ImageResult, Measurement, Overlay, Registration, Scale)
from .scale import (find_scale_bar, image_from_array, load_image, scale_from_bar, scale_from_metadata,
                    scale_from_pitch, sha256_file)
from .design import coupon_map, joint_map, load_feature_map, parse_lsp
from .register import auto_register, detect_features, refine_registration, register
from .measure import kinds_for, measure, measure_all
from .heightmap import find_colorbar, find_map_area, level, read_height_map
from .review import EXTRA_COLUMNS, render_overlay, review_table, write_outputs
from .classify import classify_image, classify_images, mapping_rows
from .pipeline import analyze_image, calibrate_images, calibrate_one_image, design_overlay, write_one_image
from .layout import LayoutFit, register_layout
from .heightdata import height_map_from_grid, read_height_grid

API_VERSION = "1.1.0-vision.1"


__all__ = ["ACCEPT_CONFIDENCE", "API_VERSION", "Anchor", "DesignFeature", "Detected", "EXTRA_COLUMNS", "FeatureMap",
           "HeightMap", "Image", "ImageClass", "ImageResult", "MEASURE_KINDS", "Measurement", "Overlay",
           "Registration", "SHEET_MEASURE", "Scale", "VIEWS", "analyze_image", "design_overlay", "auto_register", "calibrate_images", "calibrate_one_image", "write_one_image", "LayoutFit", "register_layout", "height_map_from_grid", "read_height_grid",
           "classify_image", "classify_images", "coupon_map", "detect_features", "find_colorbar", "find_map_area",
           "find_scale_bar", "image_from_array", "joint_map", "kinds_for", "level", "load_feature_map", "load_image",
           "mapping_rows", "measure", "measure_all", "parse_lsp", "read_height_map", "refine_registration",
           "register", "render_overlay", "review_table", "scale_from_bar", "scale_from_metadata", "scale_from_pitch",
           "sha256_file", "write_outputs"]
