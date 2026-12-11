"""ajslice.lisp — AutoLISP / DXF emitters and band splitting."""
from .emit import (ARC_R_RULE, BAND_CHECKLIST, CAL_BOX_LINE, LAB_ROUTE, NEW_DRAWING_LINE, NEW_DRAWING_LINE_NO_COPY,
                   NO_CAL_BOX_LINE, Z_RAISE_DATUM, EmitResult, arc_radius_mm, boustrophedon_order, check_parens,
                   command_name, count_entities, drawn_arc_radii, emit_lisp, format_arc_r, format_band_checklist,
                   header_predicted_features, new_drawing_line, to_ascii)
from .bands import BandEmit, emit_bands, make_bands, run_sheet, split_by_feature_budget, validate_bands
from .dxf import dxf_entities, dxf_entity_counts, emit_dxf

__all__ = [
    "EmitResult", "boustrophedon_order", "check_parens", "command_name", "count_entities", "emit_lisp",
    "BandEmit", "emit_bands", "make_bands", "run_sheet", "split_by_feature_budget", "validate_bands",
    "dxf_entities", "dxf_entity_counts", "emit_dxf",
    # shared operator wording + what-the-file-draws helpers (one place for CLI, app, console)
    "ARC_R_RULE", "BAND_CHECKLIST", "CAL_BOX_LINE", "LAB_ROUTE", "NEW_DRAWING_LINE", "NEW_DRAWING_LINE_NO_COPY",
    "NO_CAL_BOX_LINE", "Z_RAISE_DATUM", "arc_radius_mm", "drawn_arc_radii", "format_arc_r", "format_band_checklist",
    "header_predicted_features", "new_drawing_line", "to_ascii",
]
