# How-To: The Echem Tab

The desktop application's **Echem** tab provides 2D cross-section porous-electrode transport diagnostics (diffusion tortuosity, effective diffusivity, and C-rate penetration depth) plus an optional 1D PyBaMM Doyle-Fuller-Newman (DFN) half-cell check (`pip install ".[battery]"`).

## 1. Understand the Cell Domain and 3D Cut View

In Tartnik 1.9.0, the 2D cut diffusion solve is bounded strictly to the physical electrode **cell**:

- **Top boundary:** terminates at the **last printed layer** of the part.
- **Electrolyte inside the cell:** every unprinted pixel inside the cell envelope—accessible from above and sideways, including gaps between separate bodies—is treated as liquid electrolyte.
- **Outside the cell:** empty space beyond the outermost printed material of the cut is hatched and **excluded** from both the porosity calculation and the diffusion solve, and the cell's outer lateral edges carry **zero flux**.
- **3D cut beside the map:** a live 3D view next to the 2D map displays the entire printed part with the active cut rendered as a translucent plane that tracks the cut axis and slider in real time.
- **Bead width at layer count:** presets carrying a printed width table (`line_width_by_layers`, such as `300-LFP` or calibrated presets) draw each bead at its own layer count's printed width before computing porosity, surface area per volume, and transport metrics.

*(Note: for uniform parametric generators such as the wavy-wall electrode or staircase, the bounded cell matches earlier versions identically; for arbitrary sliced 3D meshes, out-of-cell margins no longer artificially inflate porosity.)*

## 2. Diffusion Mode vs Penetration Mode

Switch between two transport views on the 2D cut:

- **Diffusion mode:** solves steady-state Laplace transport across the pore space to report geometric porosity (`ε`), tortuosity factor (`τ`), and normalized effective diffusivity (`D_eff / D0`).
- **Penetration mode:** accounts for solid-phase ion uptake at the active **C-rate**, showing how contacts at different heights contribute to **penetration depth**, overall **utilization**, and the share of active material utilized at each height.
- **Through the thickness:** displayed on its own full-width card showing thickness across the horizontal axis, electrolyte concentration above, and solid state of charge below.

## 3. Inputs, Electrolyte Law, and Chemistry Parameter Policy

- **Typed C-rates & live edits:** enter custom C-rates directly; editing wall porosity automatically refreshes the tab once typing pauses, and all Echem inputs and cut-view settings save inside `.ajslice` projects.
- **Electrolyte law & ink loading:** the panel states which electrolyte transport law is active (and when to switch it) and shows your ink record's mass loading beside the model's value.
- **Cathode chemistry parameter sets (`ajslice/config/echem_parameters.json`):**
  - **LFP** is the active built-in parameter set and runs out of the box (see [Electrochemical Parameter Sets](../reference/echem-parameters.md) for the full citation key table).
  - **NMC811** and **LCO** parameter entries exist in the configuration file, **but are refused at runtime** (*"parameters awaiting your check — not used"*) until the maintainer finishes verifying their literature citations. Their unverified values are intentionally not executed and not published here.
