# How-To: Calibration from Images

Tartnik 1.9.0 lets you measure a printed calibration coupon directly from optical micrographs, Keyence colour height maps, tilted SEM/optical side views, or exported height-grid data—keeping the original images read-only and recording the exact measurement source on every fitted value.

## 1. Measure a Coupon in the Desktop App

Open **Calibration → From images…** (or click the **Calibration** tab):

1. **Choose your input source:**
   - **Height export alone (CSV / Excel):** Highest accuracy. Tartnik uses the file's own sample pitch when present, or asks you to type the sample pitch in µm/pixel (it never guesses a missing pitch).
   - **Single colour-map image:** One Keyence or optical top view of the whole coupon plus the colour bar's Z range (`min, max` in µm). Tartnik registers the coupon by its layout (rotation, mirror, scale) and flags any low-confidence rows for an optional zoom image.
   - **Tilt view with picks:** Load a tilted view of the pillar/angle sweep and place feature picks. Tartnik solves the viewing tilt from the coupon's designed grid and computes each column's rise, printed lean angle, and spread.
2. **Verify scale and source provenance:**
   - When three or more coupon features register cleanly, Tartnik uses the coupon's **designed pitch** to set the XY scale and treats any detected scale bar as a cross-check (displaying the percentage difference rather than silently trusting a misread scale bar).
   - Every fitted value carries a `source` column following the precedence: **height data > tilt view > side view > colour screenshot**.
   - Pointed or tapered tops read from a colour screenshot are automatically flagged **"tip under-read"** and excluded from the height fit so they do not bias layer rates low.
3. **Review growth-per-layer ranges:**
   - Fitting records **low**, **typical**, and **high** growth per layer for pillars, walls, and pads. Leaning columns and walls are subsequently checked against the **low** end of the fitted growth range, and each lean diagnostic states which growth rate it used.
   - To add extra caution, adjust **Growth margin** under **Settings → Process and inks → More process values**.
4. **Save a versioned preset:**
   - Click **Save preset…** to create a new versioned preset (`_v02`, …) without overwriting earlier calibrations.

## 2. Compare Any Print Against Its Design

Open **Tools → Compare print** to overlay a top-view micrograph of **any** printed part directly onto its planned `.lsp` or slice geometry. Tartnik classifies every feature as **found**, **joined**, **missing**, or **extra**, reporting its XY offset and measured bead width against the drawn trace.

## 3. Coupon Revision 2 and Per-File Reference Set (Opt-In)

- **Coupon revision 2:** On the **Calibration** page, switch **Coupon revision** to **2** (revision 1 stays the default) to add a short-stroke cone ladder (`C100`–`C600`), deeper faint rows for higher contrast under optical inspection, and lean-step angle rows (`X`) paired with a vertical reference pillar in every row.
- **Per-file reference set:** In **Settings → Slice** (under the calibration square), enable **Include reference pillar and wall** to emit `P_REF` and `W_REF` on their own `REF_SET` AutoCAD layer alongside any part, complete with a matching measurement sheet.

## 4. Equivalent CLI Commands

```bash
# Single colour height-map image
ajslice calibrate-images --one coupon_height_map.png --z-range 0,400 --out out/cal_img

# Standalone height-grid CSV/Excel export (explicit sample pitch when omitted by the file)
ajslice calibrate-images --height-data coupon_height.csv --pitch-um 2.5 --out out/cal_height

# Tilted view with picked base/tip coordinates (CSV)
ajslice calibrate-images --tilt tilt_view.png --picks picks.csv --out out/cal_tilt

# Overlay any top-view print photo against its printed .lsp design
ajslice calibrate-images --overlay print_top.png --plan out/part/part.lsp --out out/compare

# Generate opt-in coupon revision 2
ajslice gen coupon --revision 2 --nozzle 300 --arc-diameter 30 --layer 2 --crit 40 --out out/coupon_v2
```
