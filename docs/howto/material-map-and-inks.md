# How-To: Material Map and Per-Ink Plans

Tartnik 1.9.0 brings multi-material assignment directly into the main 3D viewport and layer views: you can click bodies on screen, group them by ink and colour, split layers directly on the layer slider, and inspect each ink's toolpaths in print order before exporting `.lsp` files.

## 1. Build a Material Map in the Desktop App

1. **Pick bodies in the 3D model view:** Click any separate closed body directly in the viewport to select it. In the collapsible **Materials** panel, give the body a label, place it in a group, and assign that group an **ink preset** and display **colour**.
2. **Set a default ink and height bands:** Choose a default ink for any unassigned bodies. A single solid body cannot be split laterally by hand—instead, assign Z-height bands or use **Split here** on the layer slider (below).
3. **Split by height directly on the layer slider:** Drag the layer slider to a transition height and click **Split here** to assign the layers above or below to another ink; the 2D and 3D previews recolour immediately.
4. **Undo and save with the project:** Every Material Map edit is integrated with Undo/Redo (`Ctrl+Z` / `Ctrl+Y`) and saved inside your `.ajslice` project file.

## 2. Slice and Inspect Per-Ink Toolpaths

Open **Tools → Multi-material…** (`Ctrl+Shift+M`):

- The multi-material sheet reads directly from your active window's model (including rotated, embedded, or unsaved optimized designs), your confirmed process values, and your Material Map—writing any edits back to the map.
- Settings for the **calibration square**, **edge fillets**, **outlines-only**, **alternate start ends**, **lead-in**, and **reference set** now carry through automatically into multi-material outputs.
- Click **Slice** to generate one `.lsp` run file per ink in valid bottom-up print order (Optomec AJ300 deposits one ink per run):
  - **Layer 2D**, the **3D build-up view**, and **Watch it print** colour every ink's paths distinctly in print order.
  - A banner above the views names the active inks (hover over it to read the print order in plain words); click **Single-ink plan** to return to single-material mode.
  - In the 3D build-up view, toggle **Solid / Lines** to render deposited layers below the active slice as solid slabs sized to each ink's printed bead width.

## 3. Equivalent CLI Commands

In 1.9.0, `ajslice multi` also accepts `--arc-diameter`, `--layer`, `--crit`, `--alternate-starts`, `--lead-in`, and `--reference-set` overrides alongside `--segments` and `--bodies`:

```bash
# Inspect auto-numbered closed bodies first
ajslice multi assembly.stl --list-bodies --height 500 --out out/bodies_preview

# Slice by body assignment with explicit per-ink presets
ajslice multi assembly.stl --bodies "1:300,2:300-LFP" --default 300-LFP --height 500 --out out/multi_body

# Slice one solid body by Z-height segments
ajslice multi part.stl --segments "300:20,300-LFP:top" --height 500 --out out/multi_z
```

For detailed refusal rules (`BODY_OVERLAP`, alternating `A/B/A` re-entry, open shells) and `.lsp` band naming, see [How-To: Multi-Material Slicing](multi-material.md).
