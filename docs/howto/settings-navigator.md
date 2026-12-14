# How-To: The Settings Navigator

Tartnik 1.9.0 consolidates every application, slicing, optimizer, and display option into one searchable **Settings navigator**, synced live with the main panels, undo history, and `.ajslice` project files.

## 1. Open and Search Settings

Open the Settings navigator in any of three ways:

- Click the **Tartnik logo** or **wordmark** in the top bar.
- Choose **Settings…** from the application menu.
- Press **`Ctrl+,`**.

Type any keyword in the top search box (for example `arc`, `clearance`, `cone`, `budget`, or `reference`) to filter rows across all seven sections:

| Section | What lives there |
|---|---|
| **Process and inks** | Active preset, arc diameter (`Arc Ø`), layer height, critical angle, printed bead width table, growth margin (*More process values*), and ink records |
| **Slice** | Thin-feature mode (*Keep thin features as one trace*), short-stroke cone warnings (*Warn where short lines build cones*), calibration square, optional reference pillar & wall (`REF_SET`), alternate start ends, and loop lead-in |
| **Optimizer** | Intent (`Preserve` / `Solid`), *Allow elements that cannot print to be lost*, *Also offer a trimmed design*, and *Same designs on any computer* (deterministic work budget) |
| **Views** | Theme, Layer 2D and 3D build-up display defaults (*Solid / Lines*), and preview overlays |
| **Files** | Default export folder, overwrite guards, and provenance/report defaults |
| **Records** | Print-record registry folder and calibration run store location |
| **About** | Running version (`1.9.0`), build metadata, preset summary, and third-party license notices |

Every row in the Settings navigator is the **live control** itself—changing a value there updates the main workspace immediately, records an Undo step (`Ctrl+Z` / `Ctrl+Y`), and saves cleanly into `.ajslice` projects.

## 2. Loaded Models Keep Their Size

In Tartnik 1.9.0, opening an STL/OBJ/PLY/OFF mesh **no longer auto-scales it on load**:

- **Model & size** keeps the part at its loaded dimensions and displays a read-only **"Tartnik estimate: … µm"** reference line.
- Clicking **Slice** immediately slices at the loaded size without prompting for a target height.
- Open **Optimize for AJ…** whenever you want Tartnik to search for a different printable height (*Find a size*) or adapt the geometry.

## 3. One-Time Settings Carry-Over from 1.8.3

On the first launch of Tartnik 1.9.0 on a machine that previously ran 1.8.3, your recent files, registry folder, and preferences are copied **once** into the `Tartnik` settings store. The earlier 1.8.3 store is left untouched so you can still run 1.8.3 side by side if needed.

## 4. Clean Cancellation and Window Close

- Clicking **Cancel** during slicing, orientation checks, sensitivity checks, or optimization stops cleanly between heavy stages (and within a single layer for orientation and sensitivity re-slices), keeping any optimizer candidates already scored.
- Closing the application window automatically cancels background worker processes and waits for them to exit cleanly within a bounded shutdown timeout.
