# Tartnik user guide

Tartnik (the `ajslice` package; the command line is `ajslice`) turns an STL (or a shape you design in the app) into an AutoLISP `.lsp` for the Optomec AJ300. AutoCAD runs
the `.lsp`, and the VMTools extension writes the `.prg` the printer runs. ajslice checks every layer against your
process values first, so you see what will not stack before you print it.

In the app, **F1** opens this guide at the section for what is on screen, and the **ⓘ** on a panel or sheet opens
its own section. The pictures were taken with the repository's synthetic test shapes.

The app keeps to one short line per item. **Hover** a line for the whole sentence; **Why** or **Details** opens the
reasoning (collapsed until you click it), and this guide has the rest. Our own estimates say "(est.)"; a value you
should check carries an **ASSUMED** or **VERIFY** badge.

Contents: [1. Quick start](#1-quick-start) · [2. Sizes and the active profile](#2-sizes-and-the-active-profile) ·
[3. Optimize for AJ](#3-optimize-for-aj) · [4. Watch it print](#4-watch-it-print-and-save-as-video) ·
[5. Parametric shapes](#5-parametric-shapes) · [6. Calibration from images](#6-calibration-from-images) ·
[7. Presets and inks](#7-presets-and-inks) · [8. Projects and undo](#8-projects-and-undo) · [9. Batch](#9-batch) ·
[10. Print records](#10-print-records) · [11. Troubleshooting](#11-troubleshooting)

## 1. Quick start

1. **Open a model**: *Open* in the header (Ctrl+O), or drop an STL, OBJ, PLY or OFF file on the window. (3MF is not supported yet: export an STL.)
2. **Set the size** in the *Model & size* card: a target height, a scale, or a box to fit. A model keeps its size as
   loaded until you change it; the card shows Tartnik's estimate of the smallest size that prints, read only
   (*Tartnik estimate: … µm*).
3. **Confirm your three values** (arc diameter, layer height, critical angle): right above *Slice* a box shows them
   ("Arc Ø 30 µm · layer 2 µm · angle 40°"); tick it (it ticks *These are my values* in *Settings › Process*), or
   change them there (*Change…*). A slice waits until you do.
4. **Slice** (Ctrl+Enter). The verdict says in one line whether the model prints. Each failing or warning range gets
   one plain sentence, and *Why* opens the full reason.
5. **Review** the layers: the status strip under the views and the layer panel. *F* jumps to the next failure. The
   right panel's tabs: *Flags* (one row per run of layers, e.g. "Column lean · layers 1–199"; click a row to go
   there), *Leaning parts* (how far each column leans) and *Notes* (where each value comes from: Setting / Value /
   Source; the summary file keeps each source in full). *What Tartnik found*, in the model card, lists the bodies,
   links, openings and holes the program found and what it can do about them
   ([What Tartnik found](#what-tartnik-found)).
6. **Export…** (Ctrl+E) writes the `.lsp` and the other files. Once a slice is up to date, *Export…* is the button
   at the bottom of the right panel. When layers fail, the Export sheet says so on its first line, with *Optimize for
   AJ…* beside it.

![A sliced model with its verdict](user_guide/01_quick_start.png)

### Export to AutoCAD and VMTools
- *Save to folder…* writes the `.lsp`, `summary.json`, `plan.json` and the DXF archive copy. An optimized design
  adds its STL. Hover a file's line for what exactly it holds.
- In AutoCAD: `APPLOAD` the `.lsp`, type its command (the design name), then run the VMTools extension. It writes the
  `.prg`. The DXF is an archive copy only; it is never part of the route.
- **The file's name is its command** (1.7.1). Save the `.lsp` under a name of your own and the command inside it, its
  header, part names and label are written for that name, so two files saved under two names load side by side in
  AutoCAD. A name AutoCAD cannot use is refused with the reason and a legal form offered (letters, digits and `_`, not
  starting with a digit, under 48 characters); on the command line `--name` is checked the same way.
- **Large files** (1.7.1). AutoCAD refuses a command with too many calls ("does not fit in word: 65536"). A command of
  more than 6,000 calls is written as functions `<name>-part-001`, `-002`, … that the command calls in order; you
  still `APPLOAD` the one file and type `<name>`. The header says how many functions. One drawing step larger than
  that (a large pad's spiral fill) is never cut: it sits alone in its function and the header names it.
- **Band files** split a tall print into bands with nozzle cleaning in between: `<name>_B1 … Bn.lsp` + a run sheet.
  Use one new AutoCAD drawing per band file. The band checklist says the order on one line; *Steps for each band*
  under it lists APPLOAD → type the command → VMTools → check the feature count (+1 for the calibration square,
  which prints) → set the scan speed → raise Z → run. *Check a .prg* does the count for you. From 1.7.1 the square
  is drawn once per print, by `<name>_B1` only: the later bands' headers say so, their count has no +1, and their
  steps say to find XY on the square printed by band 1.
- Next to the `.lsp`, Export writes `<name>.print_record.json`, the *pending print record* (see
  [10. Print records](#10-print-records)).

### The print report (PDF)
Tick *Also write a print report (PDF)* in the Export sheet, or use *Report…* in the ⋯ menu at any time. The report
holds:
- the design views and the layer status strip;
- the active profile, each value with its provenance;
- the checks in plain words;
- features, the predicted print time (an estimate) and the band run sheet;
- for an optimized design, what changed and its scores;
- the electrode metrics (estimates);
- the written files with their SHA-256;
- the print-record line.

### Save to the library
*Save to library…* (Ctrl+Shift+S) files the design as a frozen version (`v01`, `v02`, …) with its contact sheet. A
saved version is never changed. The *Library* source browses them.

### Keyboard shortcuts
F1 opens this guide. Ctrl+K opens the command palette. Ctrl+/ lists every key. The ones you use most: Ctrl+O open, Ctrl+Enter slice / generate, Ctrl+E
export, Ctrl+Shift+O optimize, Ctrl+Z / Ctrl+Y undo / redo, Ctrl+S save the project, ← / → layer, F next failure,
P watch it print, Esc cancel or close.

### New in 1.9.0
Some verdicts and numbers change on purpose (Help → What's new has the list; the release notes give every case).
- **Arc diameter and bead width.** The droplet is now two values: the **arc diameter**, the circle the tool path draws
  for one drop, and the **bead width**, what a bead prints, by layer count ([2](#2-sizes-and-the-active-profile)).
- **Every setting in one place**: the logo or Ctrl+, opens the [Settings navigator](#the-settings-navigator). A loaded
  model keeps its size; *Model & size* shows Tartnik's estimate, read only.
- **What Tartnik found** on load, after a slice and in the optimizer; patterns of thin bars are thickened, filled or
  made coarser; an element is lost only when it cannot print at this size, and the design says which
  ([3](#3-optimize-for-aj)).
- **Warnings:** one gap warning per run of layers; a short line printed on many layers warns that it builds a cone.
- **Calibration from measurements:** a growth range per feature type, leans judged at its low end, the source of each
  value, tilt views, height data, *Compare print*, a run record per print and a reference pillar and wall
  ([6](#6-calibration-from-images), [Runs](#runs)).
- **Multi-material:** a material map kept with the project, each ink's tool paths in the main views, *Split here* on
  the layer slider, and a solid build-up view in the inks' colours ([12](#12-multi-material)).
- **Echem tab:** the map is worked out on the cell; the cut in 3-D; a penetration mode; your C-rates; NMC811 and LCO
  parameter sets that wait for your check ([Echem tab](#echem-tab)).
- **Ink records by class** ([7](#7-presets-and-inks)); projects keep more ([8](#8-projects-and-undo)); your settings
  are carried over from an earlier version once ([11](#11-troubleshooting)).

### New in 1.8.3
Some verdicts change on purpose (Help → What's new has the list).
- **A hollow that closes within the critical angle prints.** A pointed vault, a diamond on its tip, a `/\` gable and a
  teardrop pass; a flat stretch of ceiling is a bridge and fails, and the message says so. The optimizer keeps such a
  hollow by giving it a pointed top where it used to fill it.
- **Separate bodies are never joined**; inside one body a gap narrower than one trace is printed closed.
- **Leaning columns** get a warning up to three allowed steps before they fail, and pillar pairs use the clearance
  that grows with height (more warnings at 300-LFP and none at 300).
- **A support failure says where it is**: a ceiling over open space, or the flat ceiling of a sealed hollow.
- **A check that stops with an error** leaves a FAIL named `CHECK_ERROR`; it is a defect of the program.
- **Multi-material**: the sheet lists the bodies of the design chosen in the optimizer; `ajslice multi --list-bodies`
  writes the bodies' table of a file.

### New in 1.8.2
The same `.lsp` files as 1.8.1 and 1.8.0 (Help → What's new has the list).
- **A stopped optimizer run keeps its designs.** *Cancel* in *Optimize for AJ…* shows the designs scored so far with
  "Stopped early: N designs scored, the ranking is not final." On the command line Ctrl-C does the same and writes
  them; a second Ctrl-C ends the program.
- **A crashed design route is named** in the result line; it is a defect of the program, not a reason about the design.
- **The first design comes sooner** on models whose first pass redesigns a room on columns, and repair rounds reuse
  unchanged layers. The designs are the same.
- **Three command-line switches, off unless given**: `ajslice optimize --budget work` (limits counted in
  work, the same on every computer), `--deposit-support` on `slice` and `optimize` (a warning where a printed piece
  starts over nothing) and `ajslice optimize --write-as-scored` (each design written as soon as it is scored).

### New in 1.7.2
- **Decluttered header Tools menu.** Secondary workflows (*Optimize for AJ…*, *Calibrate from images…*, *Batch…*, *Presets & inks…*, *Log this print…*, *Prints…*, and *Multi-material (CLI)…*) live under the compact **Tools** menu next to the file buttons.
- **Command palette (Ctrl+K).** Search and run any command, tool, preset, or view from the keyboard.
- **Multi-material CLI signpost.** Both **Tools → Multi-material (CLI)…** and the collapsible section in **Export** explain `ajslice multi` (`--segments`, `--bodies`, `--list-bodies`).
- **Retired legacy browser UI & safer background jobs.** The old Streamlit web app is retired (shared helpers now sit in `ajslice.services`); background jobs use cooperative cancellation and debug diagnostics are logged consistently.
- **Windows portable packaging fix.** The Windows package keeps `.pyi` stub files so `scikit-image` image calibration runs cleanly out of the box, and CLI CSV line endings and drag-and-drop paths match the desktop app on Windows.

### New in 1.7.1
- **Large files load in AutoCAD, and the saved file's name is its command** ([Export](#export-to-autocad-and-vmtools)).
- **Linked parts, fixed**: two parts that meet at a layer plane stay two parts; a flat face lying on a layer's plane
  keeps the part's outline; a hole that takes a pin gets one or says why not; a design that keeps no joint is named
  "Loose parts · N, no joint" and ranks below any design that keeps one ([3](#3-optimize-for-aj)).
- **The smallest pin**: a hole takes a pin from about 85 µm at preset 300 and 86 µm at 300-LFP and 300-LFP (it was
  90 µm). At 300-LFP and 300-LFP such a pin can warn "may print tight" because the estimate says the hole closes as
  printed ("its pin would overlap the hole by 28 µm (est.) a side, under the 15 µm fit"); the part may print locked.
- **A layer left partly uncovered says so**: where 10 % or more of a layer's section is under no bead or drop
  (pieces at least half a droplet wide; both thresholds are the program's own choice), the layer gets a warning with
  the area, its share and where, e.g. "16 part(s) of the section (24,025 µm², 16.7% of it, ≈21 µm wide) are under no
  bead or drop and are NOT printed". It adds no material.
- **A geometry error** in one design no longer ends the run: that design is not offered and says why; the others are
  written. A plain slice that meets one ends on one line, "error: …", and writes nothing.
- **Multi-material, command line only** (`ajslice multi`; not in the app yet). By layer range, one `.lsp` per
  segment, from the plate up:
  `ajslice multi fixtures/synthetic_mm/SYNTH_mm_stack.stl --segments 300-LFP:7,300-LFP:9,300:top --out st`.
  By body, one `.lsp` per ink, each ink printed in one run:
  `ajslice multi fixtures/synthetic_mm/SYNTH_mm_gap.stl --bodies 1:300-LFP,2:300-LFP --out gap`
  (`--list-bodies` first numbers the bodies). Bodies of different inks that pass through each other are refused with
  the pair named, and nothing is written. Each writes a run sheet; the calibration square is drawn by the first file
  only.
- **Written files**: the console prints each link's full record; a part laid apart that stands on added support
  names it with its volume; closed cavities narrower than the min trace are filled in the design's STL; the repair
  adds less material under thin parts.
- **Known limits** of 1.7.1 are listed under Help → What's new.

### New in 1.7
- **Linked parts** (a chain, a hinge, a print-in-place toy): a link is *held* only when its parts cannot come apart
  in any direction; held links get *Jointed* (pins, slotted loops or flat slotted rings where they fit, loose parts
  otherwise) and *Solid body*; parts nothing holds get one design, *Separate parts*, laid apart whole
  ([3](#3-optimize-for-aj)). A pin is judged on the model as drawn, and warns when the preset's as-printed estimate
  is tighter than the fit.
- **Known limits** of 1.7.0 are listed under Help → What's new; 1.7.1 fixes most of them.

### New in 1.6
- **Drops count at the width they print.** One drop prints as wide as its line plus its Arc (an R15 drop prints
  55 µm at preset 300), and every check measures what prints: overhangs, the spacing between features (edge to edge,
  against your coupon's clearance) and the pictures. A one-layer jut a little past what the angle allows is a
  warning that names it; a column's own lean is judged once, as its angle.
- **Turn it** (Size step): when another way up prints with fewer failing layers, one line says so and gives the
  height the turn makes (the scale stays the same). Nothing turns until you click; Undo turns it back.
- **Under the verdict**, when your layer height or critical angle is not measured: what fails if they are off —
  "Layer 1.7–2.3 µm, angle 35–45° (est.): strict 3/65 fail · as set 1/55 · lenient 1/48" — *strict* is the thinner
  layer with the steeper angle, *lenient* the thicker layer with the shallower angle (the tooltip gives each one's
  values); each count is out of the layers that slice cut.
- **Optimize for AJ** adds a wall under a slender overhang and struts under a roof (*Upright struts* / *Angled
  struts*), beside the hollow and solid supports. Each design says how close it stays to your model as printed
  (*Prints outside · unprinted*) and the designs are ranked by it after printability
  ([3](#3-optimize-for-aj)). A Jointed design whose loops are too small for a pin says the height where pins fit,
  with a *Make it N µm tall* button.
- **Check a .prg** (Export sheet): drop the `.prg` VMTools wrote; it says whether the count is as predicted. The
  calibration square prints, as one more feature; do not freeze its layer.
- **Assumptions** (Presets & inks): every value the checks assume, measured or assumed, with its source and date.
- **The calibration coupon** has new rows: ledges, the Arc's printed width, a wall read at 10 / 25 / 50 layers and a
  gap comb 50 layers tall ([5](#5-parametric-shapes)).

## 2. Sizes and the active profile

The **header preset** (the printer button) and the values in *Settings* make the **active profile**. The verdict, the
optimizer, the joint coupon, the export and the report all use this one profile.

- **Preset**: the starting values of a nozzle / ink (`300`, `300-LFP`, `300-LFP`, `150`, or one of yours, see
  [7](#7-presets-and-inks)). Changing the preset resets every value to it.
- **Your three values**: arc diameter, layer height and critical angle (from the substrate, 90° = vertical) are never
  assumed. Each settings row shows where its value came from: *yours*, *measured*, *preset*, *ASSUMED* or *VERIFY*.
  The layer height stays `[ASSUMED]` in every header until it is measured.
- **Arc diameter and bead width** (1.9). The **arc diameter** is the circle the tool path draws for one drop: the
  `.lsp` writes an Arc of half its radius. Before 1.9 it was called the droplet; `--arc-diameter` still works on the command
  line and older presets and projects open unchanged. The **bead width** is what a bead prints, measured on a coupon:
  a table by layer count in the presets that measured it (300-LFP), one value otherwise. Pictures, the
  build-up and the electrode and Echem numbers draw each bead at the width it prints after its own number of layers;
  the checks measure as in 1.8.3 (two command-line switches, off, would change that).
- **Growth margin** (*Settings › More process values*, 0 by default): at a preset fitted with a growth range (see
  [6](#6-calibration-from-images)), leaning columns and walls are judged and designed as a step per layer against the
  low end of that range; the margin lowers the growth further by its fraction. Each lean line says which growth it
  assumed. A preset without a fitted range judges against the layer height, as before.
- **Size**: everything is in µm. *Model & size* shows the model's facts, its size, Tartnik's height estimate and the
  slice estimate (layers, time). The size is one value with one tag: *yours* (the file as loaded, or what you typed)
  or *estimate* (a height Tartnik gave, e.g. *Slice at … µm* on a result with nothing to print). The estimate line is
  read only and never changes the size; after a slice, *Optimize for AJ…* is where the height changes (*Find a size*
  tries several). Above 3,000 layers or 2 minutes of slicing the app asks first, about the time only.
- **Model & size** gives the file's extents in µm too (hover for the file's own numbers, read as mm); its path and
  SHA-256 are the file line's tooltip.
- **Fit in a box** says the fitted size in one line, e.g. "3,907 × 4,000 × 150 µm · 75 layers". Hover it for the
  scale factors, the limit that set them and the notes. Without *Scale height separately* the box's height is a
  ceiling (one factor for X, Y and Z). With it (flat parts), X and Y fit with one factor and the part is exactly the
  box's height; with no height in the box it keeps its proportions. There is no minimum layer count: the smallest
  part is one layer.

![The Model & size card with the profile in the header](user_guide/02_profile.png)

### The Settings navigator
The logo or the wordmark in the header, *Settings…* in the menu, or **Ctrl+,** opens every setting of the app in one
sheet. A list on the left holds seven sections — *Process and inks*, *Slice*, *Optimizer*, *Views*, *Files*, *Records*,
*About* — each with one line on top saying what it holds; a search field finds a setting in any section.
- Each row **is** the control where the setting lives (the Settings panel, the header, the views' toolbars, the
  optimizer sheet, the library, the records): a change shows in both places, is saved in the project and is undone
  exactly as the same change made there. The navigator keeps no value of its own.
- The *Optimizer* section shows the optimizer's defaults, read only, until *Optimize for AJ…* has opened once.
- The two options that can leave material out of a print say so in place, with a line and a picture: *Keep thin
  features as one trace* (slice: on; off leaves features thinner than one trace out) and *Also offer a trimmed design*
  (optimizer: off; on adds one design cut back to what the critical angle can build).

## 3. Optimize for AJ

When a slice has failing layers, the verdict offers *Optimize for AJ…* (Ctrl+Shift+O). The optimizer redesigns the
shape so it stacks at YOUR profile. It redesigns a design element — thicker, coarser, re-angled or supported — rather
than delete it; an element is lost only when no design that keeps it prints at this size, and that design names what it
loses ([When an element cannot print](#when-an-element-cannot-print)). More material is fine.

- **Every design shown has 0 FAIL layers.** WARN is fine. If nothing gets to 0 FAIL, the sheet says why in one
  sentence and names what would work: another size (only with the height it computed — *Try N µm tall*), the other
  intent, or *Also offer a trimmed design*.
- **Struts lean at your critical angle or more.**
- **Close to the body.** A post printed as drops keeps one drop radius all the way up where that fits; where it
  would narrow a window beside it, it keeps its steps and the design says so. A bored column (a chimney) grows only
  the wall its bore needs to print open, and its line gives its width against the model's.
- **Warnings that need no action are said once.** Two features that already touch, or that join into one shape
  within 5 layers, are information ("touching by design"), not a CLEARANCE warning. A widened bore's narrow layers
  are said in the bore's own line.
- **An articulated model gets exactly two designs**: *Jointed* and *Solid body*. Both are always tried; when one
  cannot be made, its pane says why.
  - *Jointed* turns every link into a **pin and hole**. The parts alternate between pin parts and hole parts,
    starting with the largest, which keeps its material. A pin part gets a flat **flange** on the substrate with a
    **pin**: one drop column, the widest that fits. The hole part gets the matching **hole**: the pin plus the fit all
    round, with one line of wall. Where the hole part is too narrow, a round lug is added around the hole. The
    original joint's loops and bars, where the two parts met, are cut away.
  - The hole parts print apart. After the print, set each one onto its pin: it rests on the flange and turns about
    the pin. It lifts straight off upward. Nothing overhangs: the flange sits on the substrate, the pin is a column
    and every wall is vertical. Each pin is checked to hold in the assembled pose.
  - Where no pin fits, the parts print **loose**, and the line says how much room a pin needs. The number of parts
    stays the number in your model: a Jointed design never fuses a link.
  - **Held** (1.7) means the parts cannot come apart in any direction, also along a tilted one. A part that lifts or
    slides out one way is not held: see *Separate parts* below.
  - **The fit is judged as designed** (1.7): a pin is made when it fits the hole as you drew it. Where the preset's
    as-printed estimate is tighter than the fit, the pin stays and its line warns with the numbers, e.g. "pin — may
    print tight with 300-LFP (est.)". A pin ends one line width above the part it goes through, never above the
    model's top.
  - **Why no pin** (1.7): a loose link says why it has no pin, and a note gives the height at which pins (and slotted
    loops) would fit: "Pins fit when the model is about N µm tall (est.)".
  - **Loose parts** (1.7) print in their own pose: each part that prints apart with no pin is turned to the pose that
    needs the least support, and a ring that can lie flat prints flat; its line says how it was turned. The model as
    a whole is never turned, and a part with a pin keeps its pose. A keyring whose flat loop hangs above the plate is
    loose parts, and its line says why.
  - **Slotted loop** (1.7): where two loops thread through each other, the standing loop is opened by a channel
    straight down through its top and the flat loop slides in from above. Offered beside the loose-parts design.
  - **Flat slotted ring** (1.7): a ring that prints flat gets a gap cut straight down; per link the slotted form that
    adds less support is offered, beside the loose-parts design (e.g. *Jointed · 2 slotted rings, 1 separate*). It is
    an open ring: the link can come apart back through its gap. From 1.7.1 the gap is measured in its own cut and is
    never narrower than the wire that must pass it, as it prints, plus the fit each side.
  - The pane shows one line per link, e.g. "Link 1: pin — set part 4 onto part 1's pin; turns, lifts off", the
    reasoning behind its *Why*, and a small numbered map of the links.
  - *Solid body*: the links bridged — the gaps filled and the outer edges joined with a fillet — named e.g.
    "Solid body (5 links bridged)"; a low-poly body when bridging cannot reach 0 FAIL. Only *Solid body* fuses.
- ***Separate parts*** (1.7): a model whose parts nothing holds together (pieces that slide or lift out) gets one
  design, *Separate parts*, and no *Solid body*. Each part stays where it is when it prints apart there; otherwise it
  is laid apart on the plate, whole — separate parts are never cut, and when they cannot be laid apart there is no
  such design and the sheet says why. **A pattern** — three or more like parts on a regular grid — is left as it is,
  neither moved nor cut, with a plain note.
- **The size** comes from the Size step (height, scale or box); the sheet says so in one line ("(from the Size
  step)"). So do the slice settings ("Slice settings from Settings", plus any you changed from the defaults). Hover
  the sheet's subtitle, the intent or a line for the longer story.
- **Max width** is optional: blank means no width limit (the Size step never asks for one).
- **Find a size** sits right under the size, because it works for any shape. It runs the optimizer at up to 7
  heights, each with a short time budget, and offers only a height where what prints **keeps the model's shape**.
  - The heights are 0.1, 0.5, 1, 1.5 and 2 × the height asked (50 / 250 / 500 / 750 / 1000 µm for 500 µm); in a box,
    five heights from 10 % of its height up to it. The one nearest the height asked runs first, and the search stops
    once no height left could beat the best one found; then at most 2 halving steps toward the height asked.
  - **Shape kept**: a height passes only when the design's outline matches the model's, seen from the top, the front
    and the side, by 70 % or more (est.). Each row says it in one line, "Shape kept: 89 %". A tiny size that only
    prints as a single disc no longer passes.
  - Where the model **prints as it is** (no redesign needed), that height passes too, under the same check.
  - Each height stops after 5 minutes at most; one that hits that limit says "Not settled in 5 min" and is not offered.
  - **Before it starts** it asks once, with two times: a *typical* time (each run at its usual time for its height
    and for the layers and outlines of the slice on screen) and a *worst case* (every run going on until its 5-minute
    limit). It often takes less than the typical time: it stops early when the height asked prints. *Cancel* starts
    nothing.
  - **Same designs on any computer** (a box in the optimizer's options, under *Also offer a trimmed design*; off by
    default): the optimizer's time limits then count the work done instead of this computer's seconds, so a model
    gives the same designs on any computer (a slow one takes longer). *Find a size*'s runs use it too.
  - Its progress bar, *Stop*, the table and *Use this size* open right under the button, in view. Hover a row for what
    failed there, or for the top / front / side match; the caption says how long the search took. When none prints,
    the closest attempt is shown read-only, marked not printable, under a warning naming the likely cause.
  - Opening another model, or changing the preset, starts *Find a size* clean (a running search stops). A search
    finished earlier in the session comes back when its model is opened again with the same size.
- **Sizes** (a row above the designs, after a run): four sizes for any model.
  - *True to scale*: the size you asked for, with its designs (the best fit).
  - *Design-optimized*: the smallest footprint at which the whole geometry prints as designed — every bar at least
    one line wide (the line width at that layer count) and every gap at least the clearance, part by part, so nothing
    needs a redesign. Opening it slices the model once at that size to check: when nothing fails, the model itself is
    offered there as a design (*As designed*), and one line says whether every bar and gap kept its width. When layers
    still fail (an overhang no size fixes), *Make designs* runs the optimizer there.
  - Two sizes **between** them, evenly spread at first. Set either by its scale (× the size asked) or its footprint
    (the widest side, µm). *Make designs* runs the optimizer at that size; nothing runs until you ask.
  - The height scales with X and Y, unless *Scale height separately* is on.
  - A Preserve-design result that keeps fewer than half of the original's openings is labelled *Simplified design*
    (hover it for the count).
- **Lattice infill** (Optimize settings, under the size) adds one more design: the solid inside replaced by a node or
  diamond lattice under a skin. Its pane says the density asked and realised and the material saved; the cut-away
  shows a section at any height. When no lattice fits (thin walls, for example), one line over the designs says why.
- **Use this design** (or *Use A* / *Use B* in the sheet's bottom bar, always in view) keeps it in memory: "Optimized design — not saved". Nothing is written until **Export…**, which
  adds the design's STL (each body its own shell, so the joints stay open). Closing first asks *Export / Discard /
  Cancel*.
- If you change a setting afterwards, the banner offers *Re-run the optimizer* or *Slice as is*.
- **Prints outside** (1.9) is the share of what a design prints that lies outside your model, at most 100 %; *unprinted*
  is the share of your model it leaves unprinted. The ranking is the same as before.
- **Your choices are kept** (1.9): the intent, *Allow elements that cannot print to be lost*, *Also offer a trimmed
  design* and *Same designs on any computer* are saved in the project and each click is one undo step.

![Two articulated designs side by side](user_guide/03_optimize.png)

### What Tartnik found
A folding list in the model card (after a model loads, at the size on the card, and again after a slice) and at the top
of *Optimize for AJ…* (at the size it will run at). One line per fact — bodies, links, openings, holes, bores, edge
patterns, bar networks — with its count and size against the limits, and under *What the optimizer tries* one line per
redesign on why it applies or not, e.g. "No pins: one body, no links". Hover a line for the numbers and the limits. The
list is read in the background; above 3,000 layers it is not read at that size and says so.

### Patterns of thin bars
A cage, a Voronoi skin or a lattice skin — one body with 20 or more loops through it and at least half of its section
in thin, compact bars — is recognised as a bar network. Thin walls with windows (a boat's cabin) are not. The optimizer
then tries three designs:
- *Thickened bars*: every bar thickened to one trace, or the holes shrunk, where the pattern survives;
- *Solid shape (bar pattern filled)*, offered when thickening would merge more than half of the pattern's loops as
  printed;
- *Coarser pattern*: fewer, thicker bars at the height asked, with windows that stay open as printed.
When the thickened design is not offered, the run says how much of the pattern would merge.

### When an element cannot print
*Allow elements that cannot print to be lost* (on by default) decides what happens when no design that keeps every
hole, bore, opening and room prints at this size:
- the designs that print and lose the fewest elements are offered, below any design that keeps them all, and each
  names what it loses in one line, e.g. "Lost: bore, layers 0–5, 59 µm across — no design that prints keeps it";
- an element narrower than one trace, or on one or two layers only, is below the floor: it is reported, never a reason
  to refuse a design;
- inside one body a support may close a gap; a gap between two bodies is never closed.
Turned off, a design that closes an element is never offered, and the run may end with no design (the command line's
`--keep-every-element`).

## 4. Watch it print and Save as video

**▶ Watch it print** (P) on the navigator plays the deposition layer by layer, in the print order, from the layer on
screen up. Space pauses, Esc stops. The bar sets the speed (×0.5 … ×16) and the last layer, and can skip repeated
layers.

The print order within a layer is planned over the whole layer: nearest-first, then shortened by swapping pairs of
moves, and kept only when it is shorter. Each layer still starts at the same corner. A long load or estimate shows a
progress bar.

Two switches under *Print order within a layer* (Settings › Rules & paths) change only where paths start; both are
off and not yet checked by a print `[VERIFY by a print]`:

- *Alternate path start ends*: every second layer prints each wall from its other end and each closed loop from the
  point half its length round, so the start and stop of a stroke do not pile up at the same ends. The paths, their
  points and the feature count stay the same; repeat passes are then written out one after another.
- *Lead-in on closed loops*: each closed loop starts two deposit sizes `[ASSUMED]` before its seam, on its own path,
  so the shutter opens away from where it closes. That short stretch prints twice; nothing is printed off the path.
  Open walls get no lead-in.

*Save as video…* on the same bar writes an MP4 (or a GIF) of a layer range. It uses the same views and the same
clock. A cancelled render leaves no file.

**The build-up view** (1.9) draws the layers below the current one as solid slabs of the bead footprint, merged over
runs of equal layers, and the current layer as its tool paths; *Solid / Lines* on the view's toolbar switches to
tool-path lines for every layer (display only). The solid is built once per plan in the background. After a
multi-material slice it is drawn in the inks' colours, and playback runs ink by ink ([12](#12-multi-material)).

![Watch it print in Split view](user_guide/04_watch.png)

## 5. Parametric shapes

*Parametric* (Ctrl+2) builds shapes from numbers instead of an STL:
- **Pad**: a spiral pad. *Layers* (or *Height*) sets how many layers. *Rotate each layer* turns each layer's arc start
  (137.5° by default) so the shutter's on / off points never stack.
- **Wavy wall**: trimmed at the circle by default.
- **Pillar grid**: columns with lean angles.

Each card shows "≈ N µm tall", the features and the print time (est.) before you press *Generate*.

**Export… and Regenerate** (1.9). While the result on screen matches the inputs, the button is *Export…* with
*Regenerate* beside it. Change an input and the result says "Inputs changed since this result — Regenerate updates it;
Export waits."; a stale result is never exported. A project keeps the inputs a result was made from and makes it again
in the background when it opens.

**Base pad** (pad, wavy wall, pillar grid and lattice): an optional circular 2D pad under the study, 4 layers by
default — the smallest circle around the design plus one line width, printed first; the design sits on top of it
(CLI: `gen wavy|grid|lattice --base-pad [N]`).

![A multi-layer pad](user_guide/05_parametric.png)

### Lattices
The Lattice page opens on a simple builder:
1. Pick the **family** (pillar-strut, truss or walls) and the **unit cell** (node, X, pyramid · node, diamond, octet ·
   honeycomb, square, triangle walls) and its **grid**.
2. **Critical angle** starts at the active preset's; struts lean at it or steeper. **Pillar diameter** is whole drops
   (the struts take the same).
3. Move the **pitch**, **height** and **cells across** (or **width**) sliders and watch the side and top views change.
   The struts' angle, the cell, the cells and tiers, the footprint, the height in layers and the print time (est.)
   follow; the size and time also sit above *Generate*. Each slider ends at the largest value that builds, and moving
   the critical angle re-solves the pitch and height and redraws the preview as it moves.

Until you set a height, it follows the cell (one cell, or the tiers you chose). Set it, and the lattice holds as many
whole cells as fit; the struts steepen a little to fill it, never below your angle.

You never get an error for a value that cannot print: the control you moved snaps to the nearest buildable value and
one line says why ("Pitch held at 400 µm: a wider cell needs more than 390 µm height.", "Height raised to 390 µm: one
node cell needs it at 40°."). *Generate* always builds what the builder shows.

**Advanced** (folded) keeps every parameter of the generator — tiers, strut and pillar thickness, nodes, base pad, cap,
trim to a disc. A value there that the generator refuses is shown under its field and *Generate* waits.

The card starts on a 3 × 3 example. It warns when the print takes longer than 1 h `[ASSUMED]`, but large lattices are
never blocked. Junctions the lattice joins on purpose are not flagged; one INFO line says how many.

- **Node** (the first cell type): the struts rise from the cell's bottom corners, meet in one node at half the cell
  height, then fan out to the top corners — printed bottom to top. The cell height follows from your critical angle
  (√2 · tan θc × the cell width for a square cell).
- **Diamond** (truss): the diamond lattice stretched in z so every strut leans at the critical angle or more; four
  struts per node.

### High surface area build
A toggle on the lattice card with two presets:
- **General**: surface per volume (S_v), tortuosity, longest solid path and loading for the cell, without grading.
- **Battery**: 2–3 tiers along z, denser at the current collector and more porous toward the separator (≈ 5 porosity
  points per step, bottom tier ε ≥ 0.3), and the thickness limit H* per C-rate; it warns when H / H* > 0.8.
  Porosity = 1 − lattice density × (1 − ε_wall), with ε_wall = 0.27 (the FIB-SEM porosity of a printed LFP wall).

The numbers come from a table computed for each cell, angle and density (tortuosity and effective diffusivity of
the pores; surface per volume), not from formulas for ideal shapes.

**Battery check** (Battery preset, every lattice) opens the Echem tab with this lattice. A line under the button says
what happens next: when the lattice has not been generated yet, it is generated first (in the background; *Cancel*
stops it) and the tab waits for it. Cells that are not in the computed table (pillars with node or pyramid struts,
octet cells) get their transport from the lattice's diffusion map; their score row says so.

In the tab, *Run battery check* solves a 1D porous-electrode model (PyBaMM, DFN) of an LFP half-cell against Li metal
with a 25 µm Celgard separator, using the lattice's tiers: utilization and energy per C-rate, the thickness at which
utilization falls to 80 % per C-rate, and how much of each tier is used. It runs in the background and can be
cancelled. It is a model, not calibrated to your ink; every parameter is listed, editable, with its source.

### Echem tab
Tick *Show Echem tab* in Settings › *Ink (electrode metrics)*. An **Echem** view joins Model / Build-up / Layer / Split
(key 5) once a design is on screen; ticking it with a design on screen opens it, and without one a message says what
comes first. The lattice card's *Battery check* switches it on for you. It works on the design on screen — a lattice,
a generated shape or a sliced STL:
- **Diffusion map:** a vertical cut through the design (direction and position below the map). Electrolyte enters
  from the separator side (top) and diffuses to the current collector (bottom): the colours are the concentration,
  the lines follow the flux, grey marks dead-end pores. Channels conduct at D₀, the printed walls at D₀ · ε_wall^1.5
  (ε_wall 0.27). It reports the cut's tortuosity τ = ε · D₀ / D_eff, porosity and D_eff / D₀.
  - **The cell** (1.9). The map ends at the part's top. Inside the cell every unprinted space is electrolyte, reached
    down and sideways, gaps between bodies included; for a sliced model, beyond the outermost printed material of the
    cut is *outside the cell*: hatched light grey, left out of the porosity and the solve; the cell's edges carry no
    flux. A line under the map says what τ measures: "Electrolyte flux from separator to collector, down and sideways;
    the material does not react." The cell changes nothing for a lattice or a generated shape.
  - **The cut in 3-D** (1.9): beside the map, the whole part (an optimizer design with its own mesh) with the cut as a
    translucent plane that moves with the cut buttons and the slider; seen from above where OpenGL is missing.
  - **Penetration** (1.9), the map's second mode (*Tortuosity / Penetration*): the printed material takes up ions where
    it touches the electrolyte at the rate the C-rate asks, so material near the separator is fed first. The map shows
    c / c₀ with the material out of reach striped, a small plot beside it the share of material used at each height,
    and the tiles the penetration depth and the cut's utilisation — "How deep the electrolyte reaches at this C-rate".
    The map's view (mode, C-rate, cut and position) is kept in the project.
- **Unit cell** (node and diamond trusses, X cells): the same solve in 3D on one cell; it matches the computed
  TauFactor table within a few percent. Other designs say in one line why they have none (struts on pillars, octet
  cells; walls and pillars are straight channels).
- **Math:** each equation with this design's numbers — porosity per tier, transport, H* and H / H* per C-rate, the
  grading steps.
- **Battery check:** the rate curve, critical thickness and per-tier use. With no design it says what to do first;
  while a lattice is being generated for it, it waits. Its inputs (1.9), each an undo step and kept in the project:
  - **C-rates**: type them — numbers, C/2 or 2C, separated by commas, at most 8 — and press Enter; the H* lines of the
    math card use them too.
  - **Material**: *From the ink* takes the parameter set the ink record names, or pick one. A set the maintainer has
    not checked yet shows "parameters awaiting your check — not used" and *Run* stays greyed: NMC811 and LCO today,
    each value with its published source (`docs/reference/echem-parameters.md` in the repository). LFP runs as before.
  - A line names the electrolyte law in use and when to switch it ("switch to Valøen 2005 when cₑ strays far from
    …"; after a run, the range cₑ went through); a line gives the ink's areal loading beside the model's.
  - Editing the wall porosity (here or in the parameter table) works the map, the cell, the math and the tiers out
    again once typing pauses, and marks a battery result on screen as earlier.
- **Through the thickness** (1.9: its own card across the page): an animation of the electrolyte concentration above
  the local state of charge, the thickness across, during a discharge (time slider, *Play*).

Solid fractions count each printed drop at the disc it prints.

### Calibration coupon and joint coupon
The **coupon** prints ladders, a gap comb, an angle sweep and a pad-pitch row; since 1.6 also ledges (the largest
one-layer jut that stands), an Arc row (the Arc's printed width), a wall read at 10 / 25 / 50 layers and a gap comb
50 layers tall. *Save sheet…* gives the measurement sheet to fill and *Save map…* shows which feature is where. *Fit a
measured preset* reads the filled sheet and marks each fitted value measured; a 1.5 sheet still fits (its new values
stay assumed). The
**joint coupon** measures the smallest open gap and the longest arch that stands; its last row is the optimizer's own
**pin**, each standing in a ring whose hole is the pin plus 40–100 µm. The smallest fit at which the ring still turns
becomes the fit every Jointed pin uses. Both fits save a new preset version in your library
([7](#7-presets-and-inks)).

**Coupon revision 2** (1.9; *Coupon revision* on the coupon page, revision 1 stays the default until a revision 2
coupon is printed and measured): a short-stroke ladder of one-trace walls 100–600 µm long, more layers on the faint
rows (the single lines, the shortest wall and pillar), and the angle sweep as lean steps per layer with an upright
column in every row. Sheets of revision 1 still fit.

**The fit card** (1.9) shows the growth per layer of each feature type as a range — low, typical and high, from a
straight line through the coupon's row — and the fitted preset keeps it. The typical value is the one earlier
versions fitted; the low end is what leans are judged against ([2](#2-sizes-and-the-active-profile), *Growth margin*).

**A reference pillar and wall** (1.9; *Reference pillar and wall* in *Settings › Rules & paths*, under the calibration
square; off): every file written carries one upright pillar (`P_REF`) and one one-trace wall (`W_REF`) beside the part,
on their own layer `REF_SET`, on the file's own layers — one set in each band or multi-material file, unlike the
square. They are counted in the features and the time, never judged by the checks, and the export writes
`<name>_reference.csv` to measure them; a filled sheet becomes a run record ([Runs](#runs)).

## 6. Calibration from images

*Calibrate from images…* (⋯ menu, or *Measure from images…* on a coupon page) measures a printed coupon from optical,
Keyence or SEM pictures. It never changes the pictures.

### One coupon image (the default)
One **Keyence colour-map image of the whole coupon** is enough when it is 5 µm per pixel or finer (a stitched image
is fine):
1. *Load coupon image*, then type the colour bar's range (its lowest and highest height, µm).
2. *Measure*: the app finds the coupon by its layout (rotation, mirror and scale), then measures every feature —
   widths, gaps and pad sizes from the image, heights from the colour bar.
3. Review the table (value, confidence, overlay). Low-confidence rows are listed; a zoomed image of those features
   helps but is optional. *Use these values* runs the fit into a new preset version.
4. Optional: *Load height data* — the Keyence height export replaces the colour reading.

CLI: `ajslice calibrate-images --one IMAGE --z-range LO,HI [--height-data FILE] --out DIR`.

### Several images (Advanced)
1. Add the images. The app proposes which view and features each one shows; you confirm or correct it.
2. Set the scale: a scale bar (two clicks + its label), the coupon pitch, or the image metadata.
3. Place two anchors (or let a top view register itself), then *Measure*.
4. Review the table: untick what is wrong, type a better value. *Write the sheet…* saves `measurements.csv`, the
   overlays and `provenance.json` into a folder you pick (never the image folder).
5. *Fit this sheet* runs the usual fit and saves the result as a **new preset version** (it names the images'
   sheet and its SHA-256).

Heights are read from the colour map against the local substrate ring around each feature.

### Where each value comes from
Every measured value carries its **source** (1.9), and heights are trusted in this order: height data, then a tilt
view, then a side view, then a screenshot of a colour map. The sheet's last column, `source`, and the fitted preset
name it for each value.
- **The scale.** When three or more features register, the design's own pitch is the scale in every mode; a scale bar
  is the cross-check, and the difference between the two is shown (a warning above 3 %).
- **Pointed tops.** A pointed feature read from a screenshot is flagged "tip under-read", with its maximum and its
  99th percentile, and is left out of the fit; read from height data it is used. Flat-topped features fit as before.

### Tilt views
An image taken from above at a tilt gives each column's height and lean. Set its view to *Tilt view*, then either
*Load picks…* (a CSV with each column's base and tip in pixels; a line says what it holds for this image, and *Rows of
image* picks another image's rows when the file was written under another name) or place three bases under *Anchors*
— the app then finds the bases and tips itself and leaves those values unticked for you to check. *Measure this image*
(it can be cancelled) shows the tilt, the scale and how well the grid fits, and one row per column: rise, lean, their
spreads and the confidence. The tilt is worked out from the design's own grid, never read from a label. The ticked
values go into the sheet with the source *tilt view*.

### Height data on its own
A height export (a CSV or Excel grid of heights) can be measured without any image: *Load height data* in the simple
flow with no image loaded, or *Load height data…* under the image list. The export's own sample pitch is used and
shown; when the file does not give one, type it under *Sample pitch* — nothing is measured until then. The height
instrument's own export format is not supported yet.

### Compare print
*Compare print…* (⋯ menu or *Tools*, after *Batch…*) lays a top view of any print over its design: the plan on
screen, as it is, or the `.lsp` that was printed. Give the scale by clicking the scale bar's two ends and typing its
label, by typing the µm per pixel, or let the app search for it; say how many copies of the design to look for, then
*Compare*. When the image cannot tell the design from its mirror image or from a shifted copy, that comes first. The
picture shows each feature in a status colour (found, joined, missing, outside the image, extra); the table lists, per
copy and feature, the status, the offset from where the design puts it, and the width against the drawn bead.
*Save results…* writes the picture, the list of differences, a summary and the provenance into a folder you pick
(never the image's folder).

![Measuring the synthetic lines image](user_guide/06_calibration.png)

## 7. Presets and inks

*Presets & inks…* (⋯ menu) lists every preset and every ink.

**Presets**
- *Built-in* presets ship with ajslice and are read only. *Yours* are JSON files in the app's presets folder
  (`%APPDATA%\ajslice\presets\` on Windows).
- Every value's *Source* says where it comes from in a word: *measured*, *your value*, *preset*, *borrowed*,
  *default*, or an ASSUMED / VERIFY badge. Hover it for the note (the coupon or image set and its date).
- **Use** makes it the header preset. **Duplicate & edit** makes your own copy; a built-in is never edited.
- **Diff with** lists only the values that differ between two presets.
- **Import / Export** read and write JSON. A bad file is refused, and the message names the field.
  *Export preset table…* writes the built-in table with the chosen preset added, as one file: for the command line,
  point `AJSLICE_NOZZLES` at it and pass the preset's id.
- A fit (coupon or photos) or an edit always makes the **next version** (`300-measured_v01`, `_v02`, …). An earlier
  version is never overwritten.
- A preset saved by 1.9 writes the arc diameter under its earlier name, the one 1.8.3 checks for, so 1.8.3 opens it
  too; 1.9 reads either name.

**Inks**
- Your inks are **one table you fill in**: a row per ink with its `ink_id`, a name, notes and the three values the
  electrode metrics need:
  - the dried density (g/cm³);
  - the solids fraction of the dried, printed deposit;
  - optionally the active fraction.

  *Add an ink* makes a row; *Delete the ink* removes one. Empty cells read `[MISSING]` and are yours to fill: ajslice
  never uses a "typical" value or works one out from a composition.
- **Ink records by class** (1.9). Every row is an ink record: its class (polymer, metal, ceramic or composite) and the
  process preset it slices with. The built-in records, one per packaged preset, are listed above yours and are read
  only. *Add an ink…*, *Edit…* / *View…* and *Copy to edit* open the record form, its fields in three groups: *needed
  to slice*, *has a default — changes the output*, *used by the models only*. A record missing a needed field is
  refused, naming it. Process values typed in the form that differ from the chosen preset are saved as a new version
  of a preset named after the ink, and the record points at it.
- The records are kept in the app's own data (hover the table to see where; a table kept by an earlier version is read
  in once and left as it was); *Import CSV…* / *Export CSV…* read and write the table, so you can open it in a
  spreadsheet too.
- Your `registry/inks.csv` (*Settings › Records*) is only read: its ink_ids are suggested when you type an ink_id.
  inks.csv's `solids_loading_wt_pct` is the wet ink's solids by weight, a different number, and is never copied.
- Pick an ink in the header's ink button, in *Settings › Ink* or with *Use this ink*. The Electrode card and the
  print record use it.

![The preset library with a diff open](user_guide/07_presets.png)

## 8. Projects and undo

A **project** (`.ajslice`) keeps the model (its path and SHA-256, or a copy inside), the active profile, the
settings (the ink you picked too), the shape cards, a chosen optimized design, your notes and a short history. Your
presets and the registry folder are not in the project: they belong to the app and are the same for every project.
- *Project ▸* in the ⋯ menu: *Open project…* (Ctrl+Alt+O), *Save project* (Ctrl+S), *Save project as…*
  (Ctrl+Alt+S), *Recent projects*, *Embed the model in the project*, *Project notes…*. You can also drop a `.ajslice`
  file on the window.
- The title shows the project name with an asterisk (*) while it has unsaved changes.
- Autosave writes only to a recovery file in the app's data. After a crash the app offers to recover it; it never
  autosaves over your file.
- **Undo / Redo** (Ctrl+Z / Ctrl+Y, *Edit ▸*) covers settings (a preset you *Use*, an ink you pick), size, the shape
  cards, *Use this design* / *Back to the original model* and lattice values. Export and library saves are not
  undoable (files were written).
- **New in 1.9**, a project also keeps: the material map (bodies' labels, groups, inks, colours, bands by height,
  [12](#12-multi-material)); the optimizer's choices when one is not its default; a parametric result as the inputs it
  was made from (made again in the background when the project opens); the Echem tab's edits (C-rates, wall porosity,
  material, battery parameters) and its map's view. The map, the optimizer's choices and the Echem edits are undone
  like other settings; the map's view is not an undo step.
- **Opening a project in 1.8.3.** A project saved by 1.9 carries the arc diameter under both its names, with one value,
  so 1.8.3 opens it at the same values. Should the two differ (only a tool made for an earlier version changes one
  without the other), the earlier name's value is used and the app says so once.

![The Edit menu with Undo](user_guide/08_projects.png)

## 9. Batch

*Batch…* (⋯ menu) runs a folder or a list of models through *slice* or *optimize* with the active profile and one
size (500 µm tall × 8,000 µm wide to start).
- One job at a time, each in its own process. A crash or a timeout fails that file only, and a stopped batch resumes
  where it stopped.
- It writes a summary CSV + HTML table: verdict, FAIL / WARN, features, time, the best design and its scores, or the
  reason when there is none.
- Nothing is written per model unless you tick *Export*. Each exported `.lsp` then gets its pending print record.

![The Batch sheet](user_guide/09_batch.png)

## 10. Print records

ajslice adds your prints to **your** `registry/prints.csv`. The registry folder is set once, in *Settings › Records*.
- ajslice only **appends** one row per print, after you confirm it. It never edits a row.
- It never creates prints.csv.
- A file whose header is not the prints.csv header is refused, and nothing is written.

### Log this print
After printing, open *Log this print…* from the Export banner, the ⋯ menu or the Prints tab. Until the registry
folder (with its prints.csv) is set, the form is greyed and the banner's *Set registry folder…* is the one step to
take. The form is filled from the export's pending record:
- **Prefilled:** the design name, the date, the nozzle, the layers, the `.lsp` and the ink you picked.
- **Empty until you type them:** the flows, the standoff, the temperatures, the operator and the rest. A value you do
  not type stays empty; ajslice never fills in a "typical" value.
- **The print date:** set the date the print ran. The `print_id` (`P-YYYY-MM-DD-NN`) follows it.
- **The focusing ratio** (sheath / carrier) is shown from the two flows. It is computed, never stored.
- **The outcome:** pass / fail per feature or per layer band, image paths (linked, read only), an attached
  photo-calibration result and notes. These go into a `<print_id>.outcome.json` next to the export.

*Check the row…* shows the exact row. *Append this row* adds it.

If something is wrong, nothing is written and the app says why in plain words:
- the header does not match;
- the file is open in Excel or locked;
- the file changed after the row was shown.

![The Log this print form at its confirm step](user_guide/10_records.png)

### The Prints tab
It lists the logged prints, newest first, with the focusing ratio computed for display.
- Filter by date, lab name or ink.
- *Open export folder* shows the selected print's folder.
- *Export rows (CSV)…* writes the rows on screen to a file you pick, never into the registry folder.

### Runs
*Print records › Runs* (1.9) keeps a **run record** per print: what was printed and what was measured on it.
- **Add run**: a filled reference-set or coupon sheet (CSV), the print's date (typed, never read from the clock), the
  ink (an ink record's id), the stage speed (from a linked print record when it holds one) and notes. Each run is one
  file in the runs folder: the registry folder's `runs` subfolder, or a folder you choose. prints.csv is never written
  here.
- **The list** shows each run's date, ink, speed, design, growth per feature type (typical, low–high) and bead width by
  layers; filter by ink and by speed.
- **Fit preset** over the runs you select (none selected: every run shown): a growth range per feature type across the
  runs and the bead width at each layer count. Runs of different inks or speeds are refused together, said in words,
  with *Pool anyway*. *Save preset* makes a new preset version; its record names the runs it used.
- A value not given stays empty; nothing is filled in with a typical value. Every number shown is the fit's (est.).

## 11. Troubleshooting

- **"Windows protected your PC"** on the first start: the installer is not code-signed. Choose *More info* → *Run
  anyway*. It is asked only once.
- **The 3D views stay black or the app warns about OpenGL**:
  - the 3D views need OpenGL 2.1. Without it the app falls back to the 2D views and says so;
  - update the graphics driver;
  - on a remote desktop where the 3D views misbehave, set `AJSLICE_NO_GL=1` before starting ajslice. It forces the
    2D-only fallback;
  - the log file (`%LOCALAPPDATA%\ajslice\ajslice_gui.log`) names the OpenGL error.
- **Something went wrong**: *Save diagnostics…* (⋯ menu) writes a zip with the log, the versions, the OpenGL
  information, the settings and the last plan summary. It leaves out your model unless you tick *Include the model*.
  Send that zip.
- **Licences**: *About* lists every library with its licence; *Licence details* there holds the notices (Qt's LGPL
  terms, ffmpeg, the fonts and icons), and *Save notices…* writes the full texts.
- **A preset file is "not loaded"**: the Presets tab names the field that is wrong. The file is left as it is: fix it,
  or import a corrected copy.
- **Log this print says the header does not match**: prints.csv must keep its 24 columns in their order, `print_id` …
  `notes`. Undo the column change in Excel, then log again.
- **Your settings after an update to 1.9**: the app keeps its settings (recent files, folders, window and view choices)
  under the name Tartnik now. The first start copies the settings an earlier version saved, once, into an empty store,
  and leaves the earlier ones as they were; settings saved by 1.9 always win.
- **"Two values for the arc diameter"**: a preset or project gave the arc diameter under both its names with different
  values. The value under the earlier name is used (only a tool made for an earlier version changes one without the
  other); check it in *Settings › Process*.

![About ajslice: version, build and licences](user_guide/11_troubleshooting.png)

## 12. Multi-material

Multi-material printing assigns different material profiles (or inks) across vertical build bands or separate closed mesh bodies within one STL file.

**The material map** (1.9) is kept with the project: which ink each part of the model prints with. The *Materials*
panel, under the Size step, holds it:
- **Bodies** are the parts of the model separated by gaps, found in the background when a model is shown and numbered
  as the command line numbers them. Click a body in the model view to select it (or pick it in the list), give it a
  label and put it in a group. A solid body is one body: it splits by height, not by hand.
- **Groups** have a name, an ink (a preset id) and a colour (for the screen only); a body is in at most one group.
  A **default ink** prints every body in no group.
- **Bands by height**, from the plate up, each with an ink: *Split here* on the layer slider (its button, or a
  right-click on the slider) gives the layers from the one on screen up, or below it, to another ink, coloured in the
  views at once with a legend.
- The map prints by body or by height, one way or the other. Each edit is one undo step.

**The tool and the views** (1.9):
- *Multi-material…* takes the model the window holds — turned, embedded or never saved — at its size and your
  confirmed values, and reads the map instead of asking again; its edits are written back to the map. It follows
  Settings' calibration square, fillets, outlines-only, start switches and reference set.
- After it slices, Layer 2D, the build-up and *Watch it print* show each ink's run in its colour, in print order — one
  ink finished before the next — with a legend and a banner above the views, "Tool paths per ink, in print order:" and
  a swatch per ink; hover it for the order in words ("Ink A (300-LFP) prints first, 120 layers; then ink B (300), 80
  layers."). *Single-ink plan* goes back to the window's own plan; *Regenerate* slices again after a change.

- **Open in the desktop app:** choose **Tools → Multi-material…** (`Ctrl+Shift+M`), or click **Open Multi-material…** inside the Export sheet.
- **By-Height (`--segments`):** stack material presets upward from the build plate (for example `300-LFP:7,300-LFP:9,300:top`). Use the live preview table to check layer counts, Z heights, and joint interface checks (`PASS` / `WARN` / `FAIL`) before writing `<name>_S1..Sn.lsp`.
- **By-Body (`--bodies`):** inspect separate closed solid components in the mesh, assign a profile to each body (plus an optional default profile and micro-scale `dx, dy, dz` move), and write `<name>_<body_profile>.lsp` files together with a combined run sheet.
- **Command line parity:** copy the live `ajslice multi …` command shown in the sheet or export all generated `.lsp`, summary, and run-sheet files to a folder or `.zip` bundle.

