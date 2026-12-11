# Generative AI Usage Disclosure

This document records the use of generative AI tools in developing **Tartnik** (`ajslice`), prepared in accordance with the Journal of Open Source Software (JOSS) generative AI disclosure policy.

## Tools and Models Used

| Period | Tool / Model | Scope of Assistance |
|---|---|---|
| 2026-10-23 – 2026-12-04 | Claude models (`Claude Fable 5.2` on 375 commit trailers; `Claude Opus 5.5` on 1,183 commit trailers across 1,410 commits) | Core slicing pipeline, rule engine, geometry optimizer, PySide6 desktop GUI, Windows packaging scripts, automated test suite, and internal documentation |
| 2026-12-11 | Gemini 4 Neon (High) via Google Antigravity | Public repository preparation, license/dependency brief, public Sphinx documentation site, CI workflows, and JOSS paper outline |

*Note:* Early development logs prior to 2026-11-12 are being reconciled to confirm exact sub-version labels before JOSS submission.

## Human Authorship, Design Decisions, and Verification

Tartnik's code, tests, and documentation were drafted with large language models under the direct supervision of the maintainer (**Michael Stefanov**), who:

1. **Framed the engineering problem** and defined all aerosol-jet physical fabrication rules from laboratory experiments on the Optomec AJ300 and AutoCAD/VMTools workflow.
2. **Made all architectural and rule decisions** recorded in [`design/decisions.md`](design/decisions.md) (including 1-to-1 entity-to-feature mapping, no removable supports, cavity ceiling rules, separate-body clearance preservation, and calibration coupon design).
3. **Validated outputs** through deterministic unit and integration test suites (`209` test files, `1,143` fast-tier tests in CI), `.prg` feature-count verification, and physical prints in the laboratory.

Generative AI tools are never used to correspond with journal editors or peer reviewers.
