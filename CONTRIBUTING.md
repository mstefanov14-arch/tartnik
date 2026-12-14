# Contributing to Tartnik

Contributions, bug reports, print reports from real Optomec AJ300 runs, and documentation improvements are welcome.

## 1. Development Setup

Python **3.10 or newer** is supported (tested on 3.10 and 3.13).

```bash
git clone https://github.com/mstefanov14-arch/tartnik.git
cd tartnik
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

python -m pip install -e ".[gui,dev]"
```

Run the fast test tier locally before opening a pull request:

```bash
QT_QPA_PLATFORM=offscreen pytest -m tier0
```

On Windows PowerShell:

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
pytest -m tier0
```

If you are editing or running the optional battery electrochemistry module, also install `.[battery]`.

## 2. Proposing Fabrication Rule Changes

Tartnik's printability checks and optimizer rules encode physical constraints of aerosol-jet 3D printing:

1. **Include a minimal reproducible test** (program-made or synthetic geometry, never third-party proprietary STLs).
2. **State the physical rationale** and whether any existing layer verdict changes.
3. **Avoid single-ink tuning:** rules must hold across general process settings (for example, both a 40° nominal profile and a 55° ink profile) rather than overfitting a single ink or nozzle.
4. **Separate user inputs from assumptions:** never hard-code critical angle, droplet/arc diameter, or layer height as silent defaults; register any new constant in `ajslice/assumptions.py`.
5. **Respect non-negotiable physical limits:** do not introduce removable support trees, do not merge separate bodies across an intentional gap, and do not silently drop design elements.

## 3. Submitting Changes

- Keep pull requests focused on one topic with clear imperative commit messages.
- Do not commit third-party 3D meshes (`*.stl`, `*.3mf`), unpublished lab datasets (`data/`, `registry/`), machine-specific file paths, or personal credentials.
- Update relevant documentation and tests alongside code changes.
- **AI assistance disclosure:** If generative AI tools were used while preparing a pull request, state which tools/models were used, what they generated, and how you verified the behavior in the PR template.

## 4. Reporting Bugs and Print Results

- Use the **Bug report** form for crashes, slicing defects, or packaging issues.
- Use the **Print report** form to share how a Tartnik-generated `.lsp` / `.prg` performed on a physical AJ300 run (only attach geometries or micrographs you have permission to share).
- Use GitHub Discussions for general usage questions.
