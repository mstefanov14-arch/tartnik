# fixtures/synthetic_mm — SYNTHETIC test shapes (AJ-MM2, multi-material by body)

Every STL here is SYNTHETIC: made by `docs/multimaterial/make_synthetic_mm.py`, not data, not a print, not a
measurement. Units mm at print size (0.1 mm = 100 µm). Each holds several separate closed bodies:

- `SYNTH_mm_gap.stl` — two blocks side by side, 200 µm apart.
- `SYNTH_mm_stack.stl` — a block standing on a wider block.
- `SYNTH_mm_bar_posts.stl` — a bar resting across two posts that stand against each other.
- `SYNTH_mm_hooks.stl` — two interlocking hooks (an L turned over and a C): the inks must alternate.

`MANIFEST.json` lists what each tests and its SHA-256.
