# Electrochemical Parameter Sets (`echem_parameters.json`)

The Echem tab's optional PyBaMM Doyle-Fuller-Newman (DFN) half-cell diagnostic reads cathode parameter sets from `ajslice/config/echem_parameters.json`, with every row linked to a citation key from the table below.

## Runtime Policy

- **LFP (`"builtin": true`):** active built-in parameter set used by the battery diagnostic (`ajslice/battery/model.py` and `ajslice/battery/params.py`). Its source citations remain marked `[VERIFY]` pending line-by-line confirmation against the primary papers.
- **NMC811 and LCO (`"checked": false`):** placeholder parameter entries exist in `ajslice/config/echem_parameters.json` and are **refused at runtime** (`"parameters awaiting your check — not used"`) until the maintainer verifies every value against the cited PDFs and marks `"checked": true`. Unchecked NMC811 and LCO values are intentionally not published in this reference document.

## Citation Keys

All DOIs below were resolved via Crossref (`api.crossref.org/works/<doi>`):

| Key | Reference | DOI / Identifier |
|---|---|---|
| `Prada2013` | E. Prada, D. Di Domenico, Y. Creff, J. Bernard, V. Sauvant-Moynot, F. Huet, *J. Electrochem. Soc.* 160 (4) A616–A628 (2013) | 10.1149/2.053304jes |
| `PyBaMM-Prada2013` | PyBaMM 26.10.1.1, `pybamm/input/parameters/lithium_ion/Prada2013.py` (BSD-3) | — |
| `Afshar2017` | S. Afshar, K. Morris, A. Khajepour, "Efficient electrochemical model for lithium-ion cells", arXiv preprint (2017) | arXiv:1709.03970 |
| `Kashkooli2017` | A. G. Kashkooli et al., *J. Appl. Electrochem.* 47 (3) 281–293 (2017) | 10.1007/s10800-016-1037-y |
| `Xu2019` | S. Xu, K.-H. Chen, N. P. Dasgupta, J. B. Siegel, A. G. Stefanopoulou, *J. Electrochem. Soc.* 166 (14) A3456–A3463 (2019) | 10.1149/2.0991914jes |
| `Valoen2005` | L. O. Valøen, J. N. Reimers, *J. Electrochem. Soc.* 152 (5) A882 (2005) | 10.1149/1.1872737 |
| `Chen2020` | C.-H. Chen, F. Brosa Planella, K. O'Regan, D. Gastol, W. D. Widanage, E. Kendrick, *J. Electrochem. Soc.* 167 (8) 080534 (2020) | 10.1149/1945-7111/ab9050 |
| `PyBaMM-Chen2020` | PyBaMM 26.10.1.1, `Chen2020.py` (BSD-3) | — |
| `Ai2020` | W. Ai, L. Kraft, J. Sturm, A. Jossen, B. Wu, *J. Electrochem. Soc.* 167 (1) 013512 (2020) | 10.1149/2.0122001jes |
| `PyBaMM-Ai2020` | PyBaMM 26.10.1.1, `Ai2020.py` (BSD-3) | — |
| `Rieger2016` | B. Rieger, S. V. Erhard, K. Rumpf, A. Jossen, *J. Electrochem. Soc.* 163 (8) A1566–A1575 (2016) | 10.1149/2.0441608jes |
| `Ramadass2004` | P. Ramadass, B. Haran, P. M. Gomadam, R. White, B. N. Popov, *J. Electrochem. Soc.* 151 (2) A196 (2004) | 10.1149/1.1634273 |
| `PyBaMM-Ramadass2004` | PyBaMM 26.10.1.1, `Ramadass2004.py` (BSD-3) | — |
| `Ours` | Tartnik built-in voltage window / default protocol (`ajslice/battery/params.py`, `model.py`) | — |
| `Protocol` | User half-cell test voltage window (not a material property) | — |

## Active Built-In Set: LFP

Values match `ajslice/battery/model.py` and `ajslice/battery/params.py` (PyBaMM `Prada2013` base):

| Key | Parameter | Unit | Value in use | Citation | Status |
|---|---|---|---|---|---|
| `c_max` | Maximum Li concentration | mol m⁻³ | `22806` | `Prada2013` via `PyBaMM-Prada2013` | in use `[VERIFY]` |
| `porosity_ref` | Reference electrolyte volume fraction | — | `0.426` | `Prada2013` via `PyBaMM-Prada2013` | in use `[VERIFY]` |
| `active_ref` | Reference active material volume fraction | — | `0.374` | `Prada2013` via `PyBaMM-Prada2013` | in use `[VERIFY]` |
| `particle_radius` | Particle radius | m | `5e-8` (50 nm) | `Prada2013` via `PyBaMM-Prada2013` | in use `[VERIFY]` |
| `particle_D` | Solid diffusivity | m² s⁻¹ | `5.9e-18` | `Prada2013` via `PyBaMM-Prada2013` | in use `[VERIFY]` |
| `solid_conductivity` | Solid conductivity | S m⁻¹ | `0.33795074` | `Prada2013` via `PyBaMM-Prada2013` | in use `[VERIFY]` |
| `bruggeman_solid` | Solid Bruggeman exponent | — | `1.5` | `Prada2013` via `PyBaMM-Prada2013` | in use `[VERIFY]` |
| `sto_start` | Initial stoichiometry | — | `0.0038` | `PyBaMM-Prada2013` | in use `[VERIFY]` |
| `ocp` | Open-circuit potential `U(sto)` | V | `LFP_ocp_Afshar2017` | `Afshar2017` via `PyBaMM-Prada2013` | in use `[VERIFY]` |
| `reaction_rate` | Reaction rate constant | A m⁻² (m³ mol⁻¹)^1.5 | `6e-7` | `Kashkooli2017` via `PyBaMM-Prada2013` | in use `[VERIFY]` |
| `activation_energy` | Reaction activation energy | J mol⁻¹ | `39570` | `Kashkooli2017` via `PyBaMM-Prada2013` | in use `[VERIFY]` |
| `alpha_ct` | Charge-transfer coefficient | — | `0.5` | `PyBaMM-Prada2013` | in use `[VERIFY]` |
| `v_lower` | Lower cut-off voltage | V | `2.5` | `Ours` | in use |
| `v_upper` | Upper cut-off voltage | V | `4.3` | `Ours` | in use |

## Unchecked Sets: NMC811 and LCO

Entries for `NMC811` (referencing `Chen2020`) and `LCO` (referencing `Ai2020`, `Rieger2016`, `Ramadass2004`) exist in `ajslice/config/echem_parameters.json` with `"checked": false`. Until the maintainer verifies every parameter directly against the cited papers and flips `"checked": true`, the Echem tab and battery runner refuse to execute them.
