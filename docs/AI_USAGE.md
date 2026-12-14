# Generative AI Usage Disclosure

This disclosure is prepared in accordance with the Journal of Open Source Software (JOSS) generative AI policy and matches the statements in `README.md` and `paper/paper.md`.

## Unified Disclosure Statement

Under the direct supervision of the maintainer (**Michael Stefanov**), large language models assisted extensively with writing Tartnik's source code, automated test suite (`261` test files, `4,853` collected tests, `1,433` fast-tier CI tests), packaging scripts, and documentation:

- **2026-10-23 to 2026-12-04 (through v1.8.3):** `Claude Opus 5.5` (used prior to 2026-11-12 and across `1,183` commit trailers) and `Claude Fable 5.2` (`375` commit trailers) across `1,410` development commits covering the core slicing pipeline, rule engine, geometry optimizer, PySide6 desktop application, Windows packaging, and tests.
- **2026-12-11 to 2026-12-14 (v1.9.0):** `264` commits in the `1.9.0` development line (counted from `git log`), all `264` co-written with `Claude Opus 5.5` and verified by the automated release suite.
- **2026-12-11 to 2026-12-14 (public repository & JOSS preparation):** Google Antigravity (`Gemini`) assisted with clean public export, licensing and dependency notices, the Sphinx documentation site, CI workflows, figures, and JOSS manuscript editing.

All engineering problem framing, Optomec AJ300 physical fabrication rules, architectural design decisions (`docs/design/decisions.md`), `.prg` feature-count verifications, and physical laboratory prints and metrology were directed and verified by the human maintainer. Generative AI tools are never used to correspond with journal editors or peer reviewers.

## Summary Table

| Period | Tool / Model | Commit / Verification Basis | Scope of Assistance |
|---|---|---|---|
| 2026-10-23 – 2026-12-04 | `Claude Opus 5.5`, `Claude Fable 5.2` | `1,410` commits (`1,183` Opus 5.5 trailers, `375` Fable 5.2 trailers; Opus 5.5 prior to 2026-11-12) | Core slicer, rule engine, optimizer, PySide6 desktop GUI, Windows packaging, tests |
| 2026-12-11 – 2026-12-14 | `Claude Opus 5.5` | `264` commits (`264` co-authored trailers in `git log`), checked by the release suite | `1.9.0` arc/bead split, calibration from images, run records, Settings navigator, Material Map, thin-bar optimizer, bounded Echem cell |
| 2026-12-11 – 2026-12-14 | Google Antigravity (`Gemini`) | Public repository branch commits | Clean export, Apache-2.0 / third-party notices, Sphinx docs, CI workflows, figures, JOSS manuscript |
