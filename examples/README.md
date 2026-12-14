# Tartnik Examples

All scripts in this directory use **program-generated geometry** (`ajslice.generators` or in-memory `trimesh` primitives) and write outputs to `examples/out/` (gitignored). No external STL files are required.

| Script | What it demonstrates |
|---|---|
| `01_generate_wavy_electrode.py` | Generates a 4 mm wavy-wall circular electrode `.lsp` and prints predicted `.prg` feature counts |
| `02_slice_synthetic_lattice.py` | Builds a synthetic 3D micro-pillar STL (`60` µm × `160` µm) in memory, runs `estimate` and `slice_stl`, and writes `.lsp` + summary JSON |
| `03_calibration_coupon.py` | Generates a printable calibration coupon `.lsp`, measurement template CSV, and feature map PNG |

Run any example from the repository root:

```bash
python examples/01_generate_wavy_electrode.py
python examples/02_slice_synthetic_lattice.py
python examples/03_calibration_coupon.py
```
