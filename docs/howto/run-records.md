# How-To: Run Records and Ink Classes

Tartnik 1.9.0 introduces structured **calibration run records** (for fitting one ink preset across multiple coupon prints) and **class-typed ink records** (polymer, metal, ceramic, and composite) with explicit field grouping so no missing material value is ever silently invented.

## 1. Manage Multi-Print Calibration Runs in the Desktop App

Open **Print records › Runs** in the desktop application:

1. **Add a calibration run:** Click **Add run…** and select a filled coupon measurement CSV sheet (from `calibrate-images` or manual Keyence/SEM measurements). Tartnik validates the rows and stores the run in your local run store alongside its ink ID, nozzle, speed, and measurement source tags.
2. **List and inspect stored runs:** Filter runs by ink, nozzle preset, or scan speed. Every stored run remains read-only after import so your measurement history stays auditable.
3. **Fit one preset across multiple runs:** Select two or more runs and click **Fit preset…**.
   - Runs sharing the same ink and print speed pool automatically.
   - Runs with **different inks or scan speeds** are kept separate unless you explicitly opt to pool them.
   - Tartnik computes combined growth ranges (`low` / `typical` / `high`), widths by layer count, clearances, and critical angle, then lets you save the result as a new versioned preset (`_v02`, …).

## 2. Manage Ink Records by Class

Open **Presets & inks › Inks** (from the `⋯` menu or the Settings navigator):

- Each ink record declares its material class: **`polymer`**, **`metal`**, **`ceramic`**, or **`composite`**.
- The ink form groups parameters into three explicit sections:
  1. **Needed to slice:** required process parameters (missing fields are refused with the exact field name rather than filled with guesses).
  2. **Has a default — changes the output:** optional parameters that alter generated toolpaths or checks when customized.
  3. **Used by the models only:** physical properties (such as dried density, solids fraction, or active material fraction) used by electrode and Echem calculations; empty fields remain explicitly `[MISSING]`.
- Built-in ink records (`300`, `300-LFP`, `150`) are read-only and carry no invented material properties. Duplicate an entry to create an editable custom ink record.

## 3. Equivalent CLI Commands

The command line exposes read-only ink inspection (`ajslice inks`) and full run-record storage and multi-run fitting (`ajslice runs`):

```bash
# List all built-in and user ink records (read-only)
ajslice inks list

# Inspect one ink record in plain text or JSON
ajslice inks show 300-LFP
ajslice inks show 300-LFP --json

# Store a filled calibration sheet as a run record
ajslice runs store out/coupon/Calibration_Coupon_measurements.csv --runs runs_dir --ink 300-LFP --speed 0.25

# List stored calibration runs
ajslice runs list --runs runs_dir

# Fit a single preset across stored runs (add --pool-inks or --pool-speeds only when pooling intentionally)
ajslice runs fit --runs runs_dir --base 300 --id 300-MYINK --out my_nozzles.json
```
