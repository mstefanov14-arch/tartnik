# ajslice changelog

*What's new* in the app shows the section of the running version (Help menu; it also opens once after an update).
Each version is one `## <version>` section, newest first.

## 1.9.0 — arc diameter and bead width; every setting in one place; patterns kept thicker, coarser or solid; the Echem cell

This version changes what some checks, designs and numbers say, on purpose: gap warnings come one per run of layers,
a short stroke printed on many layers warns that it builds a cone, a check that could not finish is a failure, the
optimizer offers designs where 1.8.3 offered none, and the Echem map is worked out on the cell. The release notes
(see `docs/releases/v1.9.0.md`) list every case. A slice or a generated shape at unchanged values draws the same
`.lsp` body as in 1.8.3; a few header lines are worded anew (the two names of the drop size, the presets' notes).

### The drop size has two names
- **Arc diameter and bead width.** What 1.8.3 called the droplet is two values wherever you meet it: the **arc
  diameter**, the circle the tool path draws for one drop (the box beside *Slice* reads "Arc Ø 30 µm · layer 2 µm ·
  angle 40°"), and the **bead width**, the width a bead prints, a table by layer count in the presets that measured
  it (300-LFP). Presets, projects and command lines from 1.8.3 open unchanged.
- **Beads at their own layer count.** The pictures, the build-up and the electrode and Echem numbers draw each bead at
  the width it prints after its own number of layers. At preset 300 (no width table) nothing changes; the checks
  keep the arc diameter unless you switch them over (see the switches below).
- **Files 1.8.3 can open.** A project saved by 1.9 carries the arc diameter under both names, with one value; a saved
  preset keeps the earlier name, the one 1.8.3 checks for. Should a file give two different values (only a tool made
  for an earlier version changes one without the other), the earlier name's value is used and you are told once.

### Calibration from measurements
- **Growth per layer as a range.** Fitting a coupon keeps a low, typical and high growth per feature type, shown on the
  fit card and kept in the preset. Leaning columns and walls are judged against the low end of that range, and each
  lean line says which growth it assumed; *Growth margin* (Settings, *More process values*) adds caution. Presets with
  no fitted range judge as before.
- **The source of every value.** Height data beats a tilt view, a tilt view a side view, and a side view a screenshot;
  the sheet and the fitted preset name the source of each value. A pointed top read from a screenshot is flagged
  "tip under-read" and left out of the fit. When three or more features register, the design's own pitch sets the
  scale and a scale bar is the cross-check, with the difference shown.
- **Tilt views and height data.** A tilt view gives each column's rise and lean with its spread, the tilt worked out
  from the design's grid. A height export is measured on its own, at its own sample pitch or one you type, never a
  guessed one.
- **Compare print** (*Tools*): a top view of any print laid over its design, each feature found, joined, missing or
  extra, with its offset and its width against the drawn bead.
- **A run record per print.** *Print records › Runs*: add a run from its filled sheet, list the runs, fit one preset
  across several (runs of different inks or speeds only when you pool them) and save it as a new preset version.
- **A reference pillar and wall** any print file can carry (Settings, under the calibration square; off): one set per
  file, on its own layer, counted in the features, with its own measurement sheet.
- **Coupon revision 2** (the coupon page's *Coupon revision*; revision 1 stays the default): a short-stroke ladder, more
  layers on the faint rows, and the angle sweep as lean steps per layer with an upright column in every row.

### Warnings that say more
- **One gap warning per run of layers.** Layers in a row that close the same gaps, or narrow them below the clearance,
  give one GAP warning naming the run instead of one per layer. No failure moves.
- **A short line warns that it builds a cone.** A one-trace stroke shorter than three bead widths (or the number a
  fitted coupon gives), printed on ten layers or more in a row, warns that it builds up as a cone rather than a wall
  (*Warn where short lines build cones*, on). It is a warning only.
- **Nothing fails quietly.** A growth matching that fails is a failure (`CHECK_ERROR`), not a note; a section left
  without a path warns and is named; a count that could not be made reads "not counted", never 0; cancelling the
  optimizer says why no design could be checked; the plain panel shows the clearance the checks use.
- **Alternate start ends and a lead-in** (Settings, under the print order; both off until a print confirms them):
  every second layer starts each wall from its other end and each closed loop half way round, and a closed loop can
  start a little before its seam.

### Every setting in one place
- **The Settings navigator.** The logo, the wordmark, *Settings…* or Ctrl+, open every setting of the app in one sheet
  (Process and inks, Slice, Optimizer, Views, Files, Records, About) with a search. Each row is the control where the
  setting lives: a change shows in both places, is saved in the project and is undone the same way.
- **A model keeps its size as loaded.** *Model & size* shows a read-only "Tartnik estimate: … µm"; a slice right after
  loading asks for no height. *Optimize for AJ…* is where the height changes.
- **Find a size says how long first:** a typical and a worst-case time before it starts. *Same designs on any
  computer* (in the optimizer, off) counts the optimizer's limits in work instead of this computer's seconds.
- **Two options say what they leave out.** "Keep thin features as one trace" (slice) and "Also offer a trimmed
  design" (optimizer), each with a line and a picture in place.
- **The app shows no command line** outside *Copy CLI*.
- **Stopping and closing.** A cancelled job stops between its long steps; the way-up check and the sensitivity
  re-slices stop within a layer; closing the app stops its background work and waits for it, for a bounded time.
- **Your settings come along.** The app keeps its settings under the name Tartnik now; its first start copies the
  settings of an earlier version once and leaves those as they were.

### Parametric pages
- **A base pad** is offered on the wavy wall, pillar grid and lattice pages (off until you tick it).
- **Export… and Regenerate.** A fresh result shows *Export…*; after an input changes, the result says "Inputs changed
  since this result" and *Regenerate* makes it again. A stale result is never exported.
- **Lattice sliders** end at the largest value that builds, and moving the angle redraws the preview at once.

### Multi-material
- **A material map kept with the project.** Click a body in the model view, label it, put it in a group and give the
  group an ink and a colour; set a default ink and bands by height. The map is saved and undone with the project, and
  the multi-material sheet reads it and writes its edits back. Bodies are the parts separated by gaps; a solid body
  splits by height.
- **The tool takes the window's model** (turned, embedded or unsaved), its size and your confirmed values, and follows
  Settings' calibration square, fillets, outlines-only, start switches and reference set.
- **Each ink's tool paths in the main views.** After a multi-material slice, Layer 2D, the build-up and *Watch it
  print* show each ink's run in its colour, in print order (one ink finished before the next), with the inks named in
  a banner above the views (hover it for the order in words); *Single-ink plan* goes back.
- **Split here** on the layer slider gives the layers above or below to another ink, coloured at once.
- **The build-up view draws solids:** the layers below as slabs of the bead width, in the inks' colours, with a
  *Solid / Lines* switch.

### Designs that keep the pattern
- **What Tartnik found.** On load, after a slice and at the top of the optimizer: bodies, links, openings, holes,
  bores, edge patterns and bar networks with their counts and sizes against the limits, and one line per redesign on
  why it applies or not ("No pins: one body, no links").
- **Thin-bar patterns** (a cage, a Voronoi skin, a lattice skin) are recognised. First the bars are thickened to one
  trace where the pattern survives (*Thickened bars*); where more than half of its loops would merge as printed, a
  solid design is offered (*Solid shape (bar pattern filled)*); *Coarser pattern* gives fewer, thicker bars at the
  height asked.
- **An element is lost only when it cannot print at this size.** When no design that keeps every hole and opening
  prints, the designs that print and lose the fewest are offered below any that keeps them all, each naming what it
  loses ("Lost: bore, layers 0–5, 59 µm across — no design that prints keeps it"). *Allow elements that cannot print
  to be lost* (on) is the option. A hole under one trace across, or on one or two layers, is reported, never a reason
  to refuse a design. Inside one body, never between two, a support may close a gap.
- **Prints outside** is the share of what prints, at most 100 %.
- **The optimizer's choices are kept:** the intent, the two options that can leave material out and *Same designs on
  any computer* are saved in projects and undone like other settings.

### The Echem tab
- **The cell.** The diffusion map ends at the part's top. Inside the cell every unprinted space is electrolyte, reached
  down and sideways, gaps between bodies included; beyond the outermost printed material of the cut is outside the
  cell, hatched and left out of the porosity and the solve. The cell changes nothing for a generated design.
- **The cut in 3-D.** Beside the map, the whole part with the cut as a translucent plane that follows the axis and the
  slider.
- **Penetration mode.** The material takes up ions at the rate a C-rate asks for, so contacts at different heights
  matter: the penetration depth, the utilisation and the share of material used at each height.
- **Through the thickness** has its own full-width card: the thickness across, the concentration above the state of
  charge.
- **Your inputs.** Typed C-rates; a line on the electrolyte law in use and when to switch it; the ink's loading beside
  the model's; a wall-porosity edit refreshes the tab once typing pauses; the edits and the map's view are kept in the
  project.
- **Parameter sets per chemistry.** NMC811 and LCO sets, each value with its published source, wait for your check:
  until then the tab says "parameters awaiting your check — not used" and the battery check does not run with them.
  LFP runs exactly as before.

### Inks
- **Ink records by class** (polymer, metal, ceramic, composite) in *Presets & inks*: a form in three groups (needed
  to slice / has a default — changes the output / used by the models only). A record missing a needed field is
  refused with the field named; built-in records are read only and hold no invented value.

### On the command line
- `--arc-diameter` and `--arc-diameters` (`--droplet` and `--droplets` still work); `ajslice multi` takes `--crit`,
  `--arc-diameter` and `--layer` and the slice's start and order options.
- `ajslice inks list | show`; `ajslice runs store | list | fit`.
- `ajslice calibrate-images --tilt --picks …`, `--height-data` alone (with `--pitch-um` when the file gives no pitch),
  and `--overlay IMAGE --plan DESIGN` for any print against its design.
- `ajslice gen coupon --revision 2`; `--reference-set` on `slice`, `multi` and the generators; `--alternate-starts`,
  `--lead-in`; `--growth-margin`; `--no-short-stroke-check`; `ajslice optimize --keep-every-element`.
- **`--deposit-support` is faster** with the same report, every finding and number equal.
- **Switches that stay off unless given.** `--deposit-from-bead-width` (off) sizes the thin wall, the pillar cut-off
  and the fallback width from the bead width. Off because those multiples were set for the arc diameter and are not
  worked out again for the bead width yet. `--width-by-layers-in-checks` (off) grows the clearance by each layer's own
  stack. Off because no print or measured coupon backs it yet. `--deposit-support-fast` (off) draws the deposit
  check's beads with rounder ends. Off because a few warnings then differ in their area, place or last per cent.
- **Documents.** The public documentation covers the new pages, the Echem parameter reference (`docs/reference/echem-parameters.md`),
  and the 1.9.0 release notes.

## 1.8.3 — a hollow that closes within the critical angle prints; leaning columns get a warning band

This version changes what some checks say, on purpose: a layer that failed in 1.8.2 can be a warning or a pass now,
and at presets whose clearance grows with height some pairs gain a warning. The cases are below. What is drawn in a
`.lsp` file changes in two places only: inside one body a gap narrower than one trace is printed closed where it was
drawn open, and the optimizer's designs keep hollows it used to fill.

- **A hole that closes within the critical angle is a closing, not a flat roof.** A cavity whose ceiling steps in
  layer by layer within the critical angle, down to a last gap narrower than one trace, passes: a pointed vault, a
  diamond on its tip, a `/\` gable, a teardrop. A flat stretch of ceiling is a bridge of unsupported material: it
  fails, and the message calls it a bridge. A flat roof, a `\/` and a square or round hole seen from the side still
  fail.
- **Separate bodies are never joined.** The gap between two bodies (a ball in its socket, a pin in its bore, bodies
  printed in different inks) is drawn as it is, even where it is narrower than one trace. Inside one body a ring
  narrower than one trace is printed closed, and the gap warning says that the pattern is not kept there.
- **Leaning columns get a warning band.** A drop column's sideways step past the allowed step is a warning up to three
  times the allowed step, while the last two to five layers below stay within the critical angle, and a failure
  beyond. It used to fail at once. A drop that narrows as it steps can pass.
- **One clearance for every pair.** Two pillars, and two columns leaning toward each other, are checked against the
  clearance that grows with the height of the stack, as neighbouring paths already were. At presets with a growth
  table (300-LFP, 300-NMC) this adds warnings; at preset 300 nothing changes.
- **A ceiling over open space is told from a hollow's ceiling.** A support failure on a flat stretch says which it is:
  a ceiling over open space (a tabletop between legs, a deck between two towers, a hole through the part) or the flat
  ceiling of a sealed hollow. Verdicts do not change by this.
- **The optimizer keeps a hollow.** Where a hollow's ceiling is a bridge, the optimizer gives it a pointed top, cut
  into the material above or added inside as a pointed ceiling, whichever changes less, where it used to fill it.
  Where neither prints it does what it did before. A socket that prints clear is offered as "Socket kept clear", with
  the column version beside it. On a Benchy at 500 µm the cabin is still part-filled: its walls are thinner than one
  trace at that size.
- **A check that stops with an error leaves a failure.** If one of the program's own checks raises an error, the layer
  gets a FAIL named `CHECK_ERROR` and the result says it is a defect of the program; a model can no longer look
  printable because a check did not finish. A run that offers no design says why from what happened.
- **The support check measures a layer's reach as its rule says.** A few layers that failed by the old measure's
  rounding are warnings now (two layers on the mug fixture, one on the Eiffel tower at 750 µm).
- **A stop lands sooner.** *Cancel* and Ctrl-C are noticed between more steps of the optimizer; the longest wait
  measured on the comparison runs fell from 31 to 7 CPU seconds.
- **Multi-material sheet on the optimized design.** With a design chosen in *Optimize for AJ…*, the multi-material
  sheet lists that design's bodies, and empty shells of a file are not counted as bodies. On the command line
  `ajslice multi --list-bodies` writes the bodies' table.
- **The three switches stay off unless given.** `ajslice optimize --budget work` (off) has new weights from 46 runs.
  Off because a work-second is still between about half and one and a third CPU seconds, from model to model.
  `--deposit-support` (off) reuses repeating layers: its check on a hex lattice took 5 CPU seconds where it took 243.
  Off because on other models it still costs more than a tenth of the slice.
  `ajslice optimize --write-as-scored` (off) checks each design's STL once. Off because its cost on a whole run was
  not measured again.
- **Documents.** The lab manual gains a part on what this version changed; the repository gains notes on closings,
  the warning band, ceilings and pointed tops.

## 1.8.2 — a stopped optimizer run keeps its designs; the first design sooner

Nothing drawn in `.lsp` files changes: on the comparison runs (synthetic models at presets 300 and 300-LFP, the Eiffel
tower, a Benchy and a trash bin, and eight optimizer runs) every design, record and written file was the same as in
1.8.1, apart from the version in the header. The three new switches are off unless you give them.

- **A stopped optimizer run keeps the designs it has scored.** In the app, *Cancel* shows the designs scored so far
  with the line "Stopped early: N designs scored, the ranking is not final." On the command line, Ctrl-C (or a job
  limit's stop signal) prints "stopping: the designs scored so far are kept" and writes them as the ranked folders;
  the summary says `"stopped_early": true`. A second Ctrl-C ends the program as before. A run stopped before any
  design was scored writes nothing and says so. A stop can still land minutes after it is asked when a long step does
  not look for it.
- **A design route that crashed is named.** One plain sentence lists it, "a defect of the program, not a reason about
  the design", in the app's result line and as a note on the command line. Which designs are offered does not change.
- **The first design comes sooner on some models.** Where the first pass stands a room's roof on columns and that
  redesign already closes an opening the program must keep, the pass no longer slices and repairs the designs it
  would reject anyway. On the Benchy at 500 µm (preset 300, with `--budget work`, on the build machine) the first
  design came after 1,253 CPU seconds instead of 2,325; the designs, their order and their files are the same. It was
  not measured again under the default budget.
- **Repair rounds reuse unchanged layers.** When the optimizer adds material round by round, a layer whose inputs did
  not change is not worked out again. The re-slices of runs with several rounds took 12 to 26 % less time on the
  build machine; the results are the same.
- **Slicing a little faster.** The `.lsp` writer's bracket check (on all comparison runs together 34.4 s → 12.1 s),
  the print time's path lengths (measured once per plan instead of four times) and the thin-wall clearance (each
  centreline grown once per layer) take less time; the files are byte for byte the same.
- **`ajslice optimize --budget work`** (off; the default is `time`): the optimizer's limits are counted in work
  instead of CPU seconds, so the same model gives the same designs on every computer, however fast or busy. Off
  because its scale rests on eight synthetic runs only, and where a limit is reached it can take longer than `time`.
- **`--deposit-support`** on `ajslice slice` and `ajslice optimize` (off): a warning where a printed piece starts over
  nothing, or mostly over nothing, judged on what is printed rather than on the section outlines. It never fails a
  layer and never changes a design. Off because it can roughly double the slice of a dense lattice; not in the app.
- **`ajslice optimize --write-as-scored`** (off): also writes each design to `<out>/scored_so_far/` as soon as it is
  scored, so the designs survive a killed process or a machine that goes down. Off because it cost 30 to 41 % more
  CPU time on optimizer runs; Ctrl-C keeps the designs without it.
- **For developers: a timing ruler.** `python kit/ruler.py` times each stage of a slice or an optimizer run from
  outside the program (it changes nothing in it).
- **Documents.** The lab manual gains two parts on what the 1.8 line changed and measured; the repository gains
  notes on the printability rules, a Benchy case study, where the time goes, and what is still open.

## 1.8.1 — two background checks can be stopped again; plainer multi-material sheet

A clean-up of 1.8.0. Nothing drawn in `.lsp` files changes: the same models give the same files, apart from the
version in the header.

- **Two background checks can be stopped again.** The check that looks for a better way up stops when the model,
  the preset or the size changes; before, it ran to its end in the background. The check that slices the model again
  at a thinner and a thicker layer and a steeper and a shallower angle (the line under the verdict when the preset's
  values are not measured) also stops between its two slices when its background job is stopped.
- **The multi-material sheet speaks plainly.** Its two methods are called *By height* and *By body*. The command
  line flags are still in the *Copy CLI* line and in the User Guide.
- **No silent value in the multi-material sheet.** Point at a preset in a list to see its critical angle, droplet
  and layer height; a value the preset table does not hold shows as "—". Presets 300 and 150 hold no critical angle:
  the sheet says it will use 40°, the value the command line uses, marked assumed, and slices only after you tick
  "Use the assumed critical angle of 40°". The files are the same as the command line's. Your confirmed angle in the
  main window cannot be used there yet, and the sheet says so. A preset that lacks any other value is not sliced in
  the sheet: it says which value is missing.
- **The multi-material sheet starts with your preset.** It opens with the preset the main window has, not with
  300-LFP.
- **Tests of the old browser app removed.** The browser app went in 1.7.2; the tests that still tried to drive it
  are removed, and each is listed with the desktop-app test that now checks the same thing.

## 1.8.0 — interactive Multi-material sheet and modular window controllers

A feature and architecture release on top of 1.7.2: nothing drawn in `.lsp` files changes.

- **Interactive Multi-material desktop sheet (`Ctrl+Shift+M`).** Configure, validate, preview, slice (with cooperative `CancelToken` cancellation), inspect interface checks, view live CLI commands, and export folder/ZIP bundles for both **By-Height (`--segments`)** and **By-Body (`--bodies`)** multi-material prints directly in `Tools → Multi-material…` and from the Export sheet.
- **Modular window controller architecture.** Slicing lifecycle and parametric/optimizer controller handlers are extracted into `SliceControllerMixin` (`ajslice.gui.slice_controller`) and `ParamControllerMixin` (`ajslice.gui.param_controller`), keeping `MainWindow` cohesive under 1,500 lines with full parity across existing behaviors.
- **CLI & documentation alignment.** Added `## 12. Multi-material` to `docs/USER_GUIDE.md` (`help.py` `multi` topic) and a `multimat` screenshot demo.

## 1.7.2 — cleaner desktop shell, command palette, and legacy web UI retired

A cleanup and usability release on top of 1.7.1: nothing drawn in `.lsp` files changes.

- **Legacy browser UI retired.** The old Streamlit web app (`ajslice-app`, `ajslice-desktop`) and its theme assets are removed; shared helpers, background slice jobs, and plain-language summaries now live cleanly under `ajslice.services` with compatibility shims preserved for existing scripts.
- **Decluttered header Tools menu.** Secondary workflows (`Optimize for AJ…`, `Calibrate from images…`, `Batch…`, `Presets & inks…`, `Log this print…`, `Prints…`, and `Multi-material (CLI)…`) are grouped under a compact `Tools` button in the main header.
- **Command palette (`Ctrl+K`).** Press `Ctrl+K` (or open it from Help / menu) to search and trigger any action, preset, view, or workflow by keyword.
- **Multi-material CLI signpost.** Both the `Tools` menu and a collapsible note in the Export sheet explain how to run `ajslice multi` (`--segments`, `--bodies`, `--list-bodies`) on the command line.
- **Cleaner inspector and notifications.** Zero-height meshes show a direct message without a misleading minimum-size prompt; disabled cancel actions explain their hotkey in tooltips; right-column toast path truncation fits cleanly without clipping.
- **Safer background cancellation & error logging.** GUI worker cancellation uses a cooperative `CancelToken` instead of cross-thread exception injection, and silent exception catches in slicing and pipeline fallbacks now emit debug diagnostics.

## 1.7.1 — large files load; linked parts fixed; multi-material on the command line

A patch to 1.7.0: most of its known limits are fixed (the list at the end says which). Numbers marked (est.) are the
program's own estimates; the others were measured with the program on the build machine, not on a printer.

- **Large print files load in AutoCAD.** AutoCAD refused a file whose drawing steps were all in one command (the error
  "does not fit in word: 65536"). A command of more than 6,000 calls is now written as functions `<name>-part-001`,
  `-002`, … that the command calls in order; you still type `<name>` in AutoCAD. Nothing drawn changes: the same
  entities, layers and order. The header says how many functions there are. Small files are written as before.
- **The file's name is its command.** The name you type when you save an `.lsp` becomes the command inside it (and its
  header, part names and label), so two files saved under two names can be loaded side by side. A name AutoCAD cannot
  use is refused with the reason and a legal form offered: letters, digits and `_`, not starting with a digit, under
  48 characters. Banded files are named `<name>_B1`, `_B2`, …; `--name` on the command line is checked the same way.
- **Two parts that meet at a layer plane stay two parts.** Where a part's lowest or highest edge lay exactly on a
  layer's plane, two parts could be read as one body (no design, or the parts fused). That plane is now cut a hair
  above or below: on a test pair of rings at 37 sizes, two bodies at every size, where 1.7.0 found one at 5 sizes.
- **A layer plane lying on a flat face keeps the part's outline.** A flat top or bottom face exactly on a layer's
  plane is cut just inside the part, so that layer shows the part's outline: on a cup whose floor top lies on layer
  12's plane, that layer is now the floor (197,248 µm²), not the wall alone (42,850 µm²).
- **A geometry error no longer ends the run with nothing written.** When the geometry library fails on one design,
  that design is not offered, its note says so ("a defect, not a reason about the design"), and the run goes on:
  the other designs are kept and written. A plain slice that meets such an error ends on one line, "error: …", and
  writes nothing.
- **Pins that should be offered are offered.** A hole that takes a pin as designed gets one, or its line says why
  not; a pin that the as-printed estimate calls tight keeps its pin and warns. On the joint test set (24 linked models,
  3 sizes, 3 presets) 184 of 216 runs give what the rules expect, against 175 in 1.7.0, and none got worse (the
  rule for the smallest pin is the new one below).
- **A design that keeps no joint says so and ranks lower.** A design whose links are all loose is named "Loose parts ·
  N, no joint" and ranks below any design that keeps a joint. Where the model's parts are locked together, its line
  says they "cannot be put together after printing".
- **Smaller pins.** The smallest hole that takes a pin follows how one drop prints: about 85 µm at preset 300 and
  86 µm at 300-LFP and 300-NMC (it was 90 µm). At 300-LFP and 300-NMC such a pin can carry the "may print tight"
  warning, because the estimate says the hole closes as printed (for example "its pin would overlap the hole by 28 µm
  (est.) a side, under the 15 µm fit"). The part may then print locked: read the warning, not only the word "pin".
- **A pin is judged against the other parts where they print.** A part laid apart elsewhere on the plate no longer
  stops a pin where it only sits once assembled; a clash that remains where the parts print is said, with its distance.
- **Slotted forms measured right.** A flat slotted ring's gap and a standing slotted loop's channel are measured in
  their own cut, and a gap is never narrower than the wire that must pass it, as it prints, plus the fit each side (on
  a test ring at 300-LFP: a 94.8 µm gap against 86.2 µm needed).
- **Multi-material, on the command line only (`ajslice multi`).** By layer range (`--segments "300:40,300-NMC:top"`):
  one `.lsp` per segment, each ink slicing the whole model on its own layer grid, the step from one ink to the next
  checked. By body (`--bodies 1:300-LFP,2:300-NMC`): one `.lsp` per ink, each ink printed in one run; bodies of
  different inks that pass through each other are refused with the pair named and nothing is written. Both write a run
  sheet with the ink, layers and heights of each file; by layer range it also gives the Z raise and asks, before each
  later file, to "MEASURE the built height of the stack so far".
- **The calibration square is drawn once per print**, by the first file — in multi-material files and in banded
  files alike. Later files say in their header that XY is found on the square printed by file 1, and their `.prg`
  count no longer adds it.
- **A layer left partly uncovered says so.** Where 10 % or more of a layer's section lies under no bead or drop (thin
  teeth, say), the layer gets a warning with the area, its share and where it is, e.g. "16 part(s) of the section
  (24,025 µm², 16.7% of it, ≈21 µm wide) are under no bead or drop and are NOT printed". Nothing is added to the
  print: it is a warning.
- **Written files.** The console prints each link's full record ("record (link N): …"), as `optimize_summary.json`
  has it. A part laid apart that stands on added support names it with its volume ("part 3 stands on … µm³ of added
  support"). Closed cavities narrower than the min trace, which the print fills anyway, are filled in the design's STL
  too. The repair adds less material under thin parts and, where there is room, nothing past the part's edge (on a
  test tee 23.2 % of the design's volume instead of 35.7 %).
- **Known limits of 1.7.0, one by one:**
  - Two parts starting exactly on a layer plane read as one body — fixed.
  - A flat slotted ring with a gap narrower than the wire — fixed.
  - "See the design with pins" when none is offered; holes that take a pin getting none — fixed.
  - A geometry error that stops the run and writes nothing — fixed.
  - Inside-out cavity shells in a *Solid body* STL — fixed for cavities the print fills (narrower than the min
    trace); the two cases below remain (a cavity that prints hollow; a notch sealed by a hairline).
  - A part laid apart on support its line does not name — fixed.
  - Console link lines shorter than the record — fixed.
  - The as-printed estimate deciding "loose" — fixed: the pin stays and warns. A pin is still dropped where the
    support its part needs would stand in the room the other part takes once assembled; the line says so.
  - A held link that comes out fused with only *Solid body* offered — still true (below).
  - Two parts about 150 µm apart treated as one piece — unchanged: parts count as linked only when they are closer
    than the joint gap, and the test that showed this had left that gap out. Check that the design lists your parts.
- **Known limits of 1.7.1:**
  - A held link can come out fused with no *Jointed* design (seen on two loops that cross at 45°, at 1.5 × the
    model's size, preset 300). Its note now says why: the repair's support stands where the other part goes once
    assembled. If it happens, try the model at another size.
  - One model still runs into the 20-minute limit: a three-ring chain tilted 20°, at 1.5 × its size, preset 300-LFP
    (the *Solid body*'s repair slices the whole design again each round). Its other sizes and presets finish.
  - A notch of the model closed only by a hairline is still written as a small cavity in the design's STL. Expect it
    if you open the STL in another program.
  - A design can keep a closed cavity wider than the min trace. It prints hollow (its roof closes in within the
    critical angle, and no layer fails), and the design's STL then has one shell more than parts. Seen on one test
    model, about 100 to 120 µm across. A sealed cavity cannot be emptied or looked into: check the design in 3D.
  - At 300-LFP and 300-NMC the smallest pins can warn "may print tight": the estimate says the hole closes as printed.
    Read the warning before you print such a part; it may print locked.
  - Multi-material is on the command line only (`ajslice multi`); the app has no table for it yet.
  - The uncovered-area warning's two thresholds are the program's own choice, not measured: 10 % of a layer's
    section, counting only pieces at least half a droplet wide.
  - One drawing step of more than 6,000 calls is never cut (one entity is one print feature); it sits alone in its
    function and the header names it. A 10 mm pad at the "auto" pitch makes one of 38,508 calls, more than the
    largest known to load (28,435).
  - Files cut by hand the same way loaded in AutoCAD; a file cut by the program has not yet been loaded there.

## 1.7.0 — linked parts: held, loose or laid apart

Mostly about models made of several parts (a chain, a hinge, a print-in-place toy). Numbers marked (est.) are the
program's own estimates; the others were timed on the build machine, not on a printer.

- **Held or not.** A link counts as held only when its parts cannot come apart in any direction — also along a
  tilted one, such as a peg in a leaning bore. A part that lifts or slides out one way is not held.
- **Held links: *Jointed* and *Solid body*.** *Jointed* keeps every part a part: a **pin** through the hole where one
  fits (or the pin on a flat flange, as before), otherwise the parts print loose. The title counts the parts, e.g.
  "Jointed · 5 pins" or "Jointed · 6 loose parts". A pin ends one line width above the top of the part it goes
  through, never above the model's top.
- **A pin fits as designed.** Whether a pin is made is judged on the model as you drew it. Where the preset's
  as-printed estimate is tighter than the fit, the pin stays and its line warns with the numbers, e.g. "pin — may
  print tight with 300-LFP (est.)", in the app, on the console and in the summary file.
- **Why no pin.** A loose link says why it has no pin, and the note says when pins would fit: "Pins fit when the
  model is about N µm tall (est.)"; where a slotted loop would fit, it says that height too.
- **Slotted loop.** Two loops that thread through each other: the standing loop is opened by a channel straight down
  through its top and the flat loop slides in from above. Offered beside the loose-parts design.
- **Flat slotted ring.** A ring that prints flat gets a gap cut straight down; per link the slotted form that adds
  less support is offered, with the loose-parts design beside it. A three-ring chain at 300 µm gets *Jointed · 3
  loose parts*, *Jointed · 2 slotted rings, 1 separate* and *Solid body*. A slotted ring is an open ring: the link
  can come apart back through its gap.
- **Loose parts print in their own pose.** A part that prints apart with no pin is turned to the pose that needs the
  least support, and a ring that can lie flat prints flat; its line says how it was turned. The model as a whole is
  never turned, and a part with a pin keeps its pose. A keyring whose flat loop hangs above the plate is loose
  parts, and its line says why.
- ***Separate parts*.** A model whose parts nothing holds together gets one design, *Separate parts*, and no *Solid
  body*. Each part stays where it is when it prints apart there; otherwise it is laid apart on the plate, whole —
  separate parts are never cut. When they cannot be laid apart there is no *Separate parts* design, and it says why.
- **A pattern is left alone.** Three or more like parts on a regular grid (a grid of pads, say) are recognised as a
  pattern: they are neither moved nor cut, and a plain note says so.
- ***Solid body* at the 300-LFP preset** no longer stops on the memory limit; the limit is the same, the work is
  smaller.
- **A saved plan reopens as the build that was sliced**, to the precision the slice used. A design's STL has fewer
  stray shells.
- **The app closes cleanly**: a closing window takes its pages and plots down in order.
- **Time left while slicing** is now close to the real time on average; in 1.6 it could read a third of it.
- **Faster support check near the critical angle**, with the same result: a 39° cone of 50 layers slices in 7.2 s
  instead of 42.3 s.
- **Known limits** — fixes are planned for 1.7a:
  - A linked model whose part starts exactly on a layer plane can be read as one body: it then gets no design at
    all, or, at another size, a design with the two parts printed fused and nothing said. Make the model a few
    percent larger or smaller and run it again.
  - A flat slotted ring can be offered with a gap narrower than the wire that must pass it (seen at the 300-LFP
    preset: a 27 µm gap for a 52 µm wire). Before printing, check the gap in the link's line against the wire.
  - A loose link can say "see the design with pins" when no such design is offered. Some holes that take a pin as
    designed get none.
  - On rare models the run stops with a geometry error and writes nothing, not even a design it had already made.
    It happened on one model at one size and preset; the same model ran at its other sizes and presets.
  - A *Solid body* STL can hold small closed, inside-out cavity shells, so it has more shells than parts. Expect them
    if you open the STL in another program.
  - A part laid apart can stand on added support that its line does not name (seen once: a cup that floats in the
    model stood on 5.6 million µm³ of added material). Look at the design in 3D before you print it.
  - The console's link lines are shorter than the record: where a part prints, its turn and why there is no slotted
    form are in `optimize_summary.json`. Read that file for the whole line.
  - On some links the as-printed estimate still decides "loose" where the hole takes a pin as designed; the link's
    line then gives the as-printed clearance as its reason ("its pin would sit 9 µm clear of the hole, under the
    15 µm it needs").
  - A held link can come out fused, with only *Solid body* offered and no *Jointed* design (seen once, on two
    loops that cross at 45°, at 1.5 × the model's size).
  - Two parts about 150 µm apart can be treated as one piece and given support designs instead of *Separate parts*.
    Check that the design lists your parts as parts.

## 1.6.0 — what prints, checked; supports that stay in the part

Everything in the 1.6.0b1 test build (its section follows this one), and the second half. Numbers marked (est.) are
the program's own estimates.

- **Struts under a ceiling.** One more way to hold a roof: columns of drops (upright, or leaning within the critical
  angle), each ending in a cone that opens at the critical angle. They never stand in a window; under a table or a
  bridge they narrow the opening, and the design says by how much. Offered beside the hollow / solid support and the
  wall, never instead of one; the design closest to your model comes first.
- **A wall under a slender overhang**, rising at the critical angle, instead of filling under it.
- **Turn it.** The Size step suggests a way up that prints with fewer failing layers. The scale stays the same, so
  the part's height changes with the turn — the line says the new height.
- **How close it stays to your model.** Each design shows the largest jut past your model, how much prints outside it
  and how much of it is left unprinted; designs are ranked by it after printability. *Find a size* warns, it never
  refuses a size for it.
- **Too small for pins?** A jointed design whose loops are too small for a pin says so — "the loops are 72 µm across,
  a pin needs 90 µm; pins fit from about 210 µm tall (est.)" — with a *Make it 210 µm tall* button.
- **Check a .prg.** Drop the .prg VMTools wrote on the Export sheet: "2,430 features, as predicted", or what differs.
  The calibration box prints and counts one feature; its text does not (no more freezing its layer).
- **Run sheet:** each band's height above band 1 and its step from the band before.
- **Assumptions** (Presets & inks): every value the checks assume, measured or assumed, with its date. Under a verdict
  whose layer height or angle is not measured: "Layer 1.7–2.3 µm, angle 35–45° (est.): strict 3/65 fail · as set 1/55
  · lenient 1/48" — what fails if they are off.
- **Calibration coupon: new rows** for what the checks now assume — ledges, the Arc's printed width, a wall read at
  10 / 25 / 50 layers, and a gap comb 50 layers tall. *Fit a measured preset* writes them into your preset, each
  marked measured; a 1.5 sheet fits exactly as before. The pad spirals are drawn in 30° arcs, so the coupon's .lsp is
  about 0.6 MB (it was 1.7 MB, which AutoCAD refused with "error 65536").
- **The designs 1.5 offered are tried again.** Where 1.6 holds a room under a roof open on columns (the Benchy's
  cabin) and no such design prints, it also tries the room as it is — as 1.5 did — and says how much of the room the
  support fills. A run now tries at least every option 1.5 tried, even when an earlier one already prints.
- **Known limit: supports under a ceiling over open space.** Under a tabletop between legs the support is built as a
  tree from each leg — a cone, a column, then an upside-down pyramid at the critical angle up to the ceiling. Every
  layer stands within one step of the layer below, so it prints by the rule, but it is a poor answer for such a part:
  printed upside down (*Turn it*), made solid, or called unprintable as designed is better. A geometry check that
  recognises a ceiling over open space and offers those instead is planned. The design card's 3D view does not show
  this support well.
- **Known limit: "Hollow support"** is the name even where the support is too narrow to have a cavity (it is then
  solid).
- **Known limit: Benchy at 470 µm (preset 300)** gets two designs. The plain hollow support 1.5 offered is not offered:
  in 1.6 it leaves the top of the cabin window as a 16 µm flat span — a bridge — which fails.
- **Known limit: long runs.** Benchy at 470 µm takes about 40 minutes (1.5: about 9); the sand-dune pot about 10.
- **Known limit: the time left while slicing** (parts under 1,000 layers) can read as little as a third of the real
  time on a tall thin wall: the support check takes longer in 1.6 (a 650 µm bowl wall: 7.6 → 16.9 s of 41 s) and the
  bar's stage shares were set for 1.5. On the gate models it reads 0.4–3.3 × the real time left (ours).

## 1.6.0b1 — what prints, checked (test build, phase 1)

A test build of 1.6's first half: the program now judges what actually prints. Expect more honest warnings, and some
models that passed in 1.5 to show a layer or two that fails. Numbers marked (est.) are the program's own estimates.

- **A drop is as wide as it prints.** A pillar's drop prints one line wide or more (55 µm at preset 300) — a 30 µm
  pillar is drawn, checked and reported at that size. The Arc in the file is the nozzle's path; the deposit is wider.
- **Pillars, struts and walls are chosen by what lands on the model.** A section prints as one drop only where that
  drop covers most of it (75 %, est.); a leaning strut is judged across its own axis. Thin tubes print as walls, posts
  that are solid in your model stay solid, and nothing narrower than one line disappears: it prints one line wide,
  centred, and says so. Benchy and the propeller: no drop lands off the model any more.
- **A column follows its shape.** A tapering post or a dome's top prints each layer at its own width.
- **Overhangs are measured on what prints.** A pillar head wider than its stem now fails. A one-layer step a little
  past what the angle allows is a warning that says how far it juts; a larger one fails. A column that leans too far
  is reported once, as too steep.
- **Small odd-shaped bits print inside their outline** instead of as one round drop that pokes past the layer below.
- **Optimized designs are checked the same way**, so a redesign never comes back with a failing layer. The lattice
  infill is offered again.
- **Clearance is measured edge to edge of what prints**, against your calibrated clearance (the gap comb).
- **Figures draw each drop at the size it prints.**
- **Designs reopen exactly as saved.** 3MF files are not read yet: export an STL.
- **A review line** (`ajslice review`): fails, warnings, drops off the model and how much prints outside it, in one line.

## 1.5.0 — closer to your model

- **One even wall under each loop.** Under a loop that sits on a pin, the part no longer gets a solid block below a
  curved body. The loop's fullest slice is extruded straight up from the part's base to that slice: one even wall,
  the same on every layer, with the hole open all the way down.
- **A thinner pad.** The pad a loop rests on is at most 10 layers (20 µm at preset 300; it was 56 µm). A part with a
  loop sits 20 µm above the part it hangs on.
- **Solid pins.** A pin up to the widest solid drop column is one column; a wider pin is a solid circular print (an
  outline and a fill), never a hollow ring. The joint coupon's pin row prints the same way.
- **The fit is checked as printed.** After the design is made, each pin and its hole are sliced and their deposit is
  measured layer by layer. A pin that would print short of the 15 µm clearance (est.) is made narrower; one that
  still would not fit prints loose and says why. Each link's line ends with its clearance as printed. The pin is sized
  from the hole as you modelled it (the support that narrowed it by a few µm is gone).
- **Outlines print where your model's surface is.** The outline bead now runs inside the outline for a whole part,
  decided once per part, not layer by layer, so a wall no longer steps out by half a line on some layers. Benchy:
  steps over 15 µm between neighbouring layers 7 → 1. Holes kept open for a pin keep their width as printed (the
  manta's tip holes printed 51 µm in 1.4.0; now their full 107 µm). Only a flat pad keeps its bead on the contour.
- **The preview draws a drop at the size it prints.** A drop column is drawn at its Arc radius plus half a droplet,
  as every check already counted it (a 77 µm pin reads 77 µm, not 47 µm).
- **Find a size keeps the shape.** A height is offered only when what prints there keeps the model's shape (outline
  match ≥ 70 %, est.); each row says "Shape kept: N %". The Benchy at 2 and 12 µm no longer "passes". A height where
  the model prints as it is also counts.
- **Five wider tries.** Find a size tries 0.1, 0.5, 1, 1.5 and 2 × the height you asked (in a box, 10 % of its height
  up to it), nearest first, at most 5 minutes each.
- **A clean start per model.** Opening another model or changing the preset clears Find a size.
- **Sizes for any model.** After a run, a size row offers *True to scale* (your size), two sizes in between (by scale
  or footprint) and *Design-optimized*: the smallest footprint where every bar and gap of your model prints as
  designed, checked by a real slice (coasters ×7.8, Benchy ×2.82, manta ×1 at preset 300, ours).
- **Simplified design.** A design that keeps under half of the model's openings says so in its name.
- **Fewer warnings that need no action.** Two features your model joins, where their beads already touch or within
  5 layers, are information, not a spacing warning (Benchy: 69 → 36). Two walls your model keeps apart are still a
  warning, however close. A widened bore's narrow layers are said once, in the bore's own line (Benchy: 75 → 27
  warning layers, still 0 FAIL).
- **Posts and chimneys say their size.** A post printed as drops keeps one radius all the way up where it fits;
  where that would narrow a window, it keeps its steps and the design says so. A bored column's line gives its width
  against the model's (Benchy's chimney ×2.4) and why no narrower column keeps its bore open.
- **3D view.** The height line stands at the plate corner nearest you and turns with the view. An optimized design no
  longer shows "% below 40°" (it was measured on its layer steps).
- **The support line says how far the support reaches** (coasters: 3 µm, not 4,034 µm).

## 1.4.0 — pins and holes, easier lattices, clearer steps

- **Jointed puts a pin in each loop your model already has.** Where one part's knob went through another part's loop,
  the knob is replaced by a straight flat strut and a pad on the substrate, with a round pin standing up through the
  loop's own hole. The loop part keeps its shape, its loop closed all the way down to its base (no open mouth at the
  bottom): it prints apart, and after the print you lower it over the pin, where it rests on the pad and turns. The pin is the hole's narrowest width less 15 µm all round (half a droplet,
  est.); the joint coupon's measured fit replaces that once printed. A part with a loop sits one pad (56 µm) above
  the part it hangs on. The summary gives each part's height as assembled. Nothing overhangs, and the parts made
  are the parts in your model. The manta at 400 µm, preset 300: "Jointed · 5 pins", 77 and 64 µm (est.). A link whose
  loop is too small for a pin prints loose and says how much it needs. A model whose links have no loop (a tab in a
  tunnel, say) gets a pin on a flat flange and a new hole in the other part, near the original joint.
- **The joint coupon's pin row** is now the same pin, standing in a ring whose hole is the pin plus 40–100 µm. The
  smallest fit at which the ring still turns is the fit every pin uses.
- **The scores count your parts.** A Jointed design was scored with its parts merged ("joins 6 bodies into 1"); each
  part is now counted as its own.
- **A simple lattice builder.** The Lattice page opens on a builder: pick the unit cell, set the critical angle (it
  starts at your preset's) and the pillar diameter, then move the pitch, height and cells sliders and watch a side and
  a top view change. The struts' angle, the cell, the tiers, the footprint and the print time (est.) follow as you
  move. Until you set a height it follows the cell; once you set one, the lattice fits as many whole cells as it can
  and steepens the struts slightly to fill it, never below your angle.
- **No errors for a lattice that can't print.** The slider you moved stops at the nearest value that prints, and one
  line says why ("Pitch raised to 90 µm so the pillars stand 60 µm apart."). Generate builds what you see. Every
  generator setting is still under Advanced (folded), with plainer labels.
- **The lattice card starts small:** 3 × 3 cells (about 2.2 h of printing, est.; it was 10 × 10, about 22 h). The size
  and time also show above Generate.
- **Battery check works for every lattice, node cells included.** It shows once *High surface area build* is ticked,
  with one line saying what it does next. If the lattice isn't generated yet, Generate runs first (Cancel stops it)
  and the Echem tab waits for it, then fills in; Run stays grey until there is something to run. Node cells on
  pillars get their transport from the diffusion map, and the card and the tab say so (and why there is no 3D cell).
- **Settings › Show Echem tab** has one line saying what it is. Ticking it opens the tab when a design is on screen,
  or says what to do first.
- **Find a size sits with the size.** In *Optimize for AJ* it is right under the height / scale / box, above
  *Lattice infill*, because it works for any shape. Its progress, *Stop*, the table of heights and *Use this size*
  open right there and the sheet scrolls to them, small window included. The caption says how long the search took.
  *Run* is alone at the bottom.
- **Lattice infill really runs from the app.** 1.3's Optimize sheet never passed your *Lattice infill* choice to the
  optimizer. Now it does, and when no lattice fits, one line says why ("walls thinner than 220 µm leave no room inside
  the skin"). An Optimize run with infill on takes longer.
- **Each step sits before the button that needs it.** Right above *Slice* there is a box showing your three values
  ("Droplet 30 µm · layer 2 µm · angle 40°"); tick it and Slice is ready. The print-records form waits until the
  registry folder is set; the coupon's *Save sheet / Save map* appear after Generate.
- **After a slice the bottom button is *Export…*** (it was a grey "Up to date"). When layers fail it is outlined, so
  *Optimize for AJ…* leads, and Export says first how many layers fail.
- ***Use A / Use B* without scrolling:** a bar at the bottom of the compare page.
- **Readable tabs.** *Flags* gives one row per run of layers ("Layers 1–199 · Column lean"), not 200 copies. *Lean* is
  now *Leaning parts*, in plain columns. *Notes* shows where each value comes from as a Setting / Value / Source
  table; the full sources stay in the saved summary.
- **µm and plain names.** File extents in µm; no file hash on the model card. *Max width* in the Optimize sheet is
  blank (no limit) unless you type one; it was 8 mm. "Fit in a box" in both places. "Preset 300" and "Ink: none" in
  the header.
- **Less repetition, easier reading.** One "Open a model" per screen; the empty library says how to fill it; no dead
  *Use the suggestion* button. Captions and greyed text are a step clearer in both themes, hints fit their fields,
  the band settings sit in two rows, and the 2D view's toggles are titled "Overlays".

## 1.3.0 — joints that move, infill, Echem

- **Jointed never prints solid.** Where no interlock fits, a link becomes a **pin hinge**: a round knob in a C-shaped
  socket. It prints in place when that leaves no new overhang (it turns, and lifts off only upward); otherwise the
  pin and the hole print apart and you set the part on its pin after printing. Where no pin fits, the parts print
  loose, and the line says how much room a joint would need. Each link gets one line, with the reasoning under
  *Why*, and a small map numbers the links. A printed-apart design is scored with its parts assembled. The manta at
  250 µm, preset 300: 2 pin hinges, 3 loose, no fused links (est.). The joint coupon has a pin-hinge row (gaps
  40–100 µm); the smallest gap that turns freely becomes the hinge's clearance.
- **Lattice infill in the app** (*Optimize for AJ* › *Lattice infill*: Off, Node or Diamond, 10–30 %, skin lines).
  Thick bodies get one extra design with a lattice inside a skin, offered only when it prints with no failed layer,
  and a cut-away slider shows the struts at any height. To make this work, the support check now counts the printed
  drops of a strut under a section as support (your OK); nothing else got looser. Where those drops hold only part of
  a jutting rim, the repair still builds its 1.2 chamfer under the whole rim. Thin-walled bodies get no infill
  design, and one line says why.
- **Echem tab** (Settings › Ink (electrode metrics) › *Show Echem tab*). For the current design: a diffusion map of a
  vertical cut (concentration, flow lines, dead-end pores, tortuosity τ, porosity ε, D_eff/D₀), a 3D unit cell for
  lattices, and the equations with this design's numbers. The battery check moved here, and adds the electrolyte
  concentration and local state of charge through the electrode over a discharge, with a time slider.
- **Optimize keeps your settings.** *Optimize for AJ* opens with the Size step's height, scale or box (with *Scale
  height separately*). Fill edges, print order, widen and growth from the settings column reach every redesign.
- **The box height is the height.** With *Scale height separately* ticked, the part is exactly the box's height: the
  coasters in a 4 × 4 mm × 150 µm box come out 150 µm (75 layers), not 100 µm. There is no 50-layer minimum any more,
  in the box, the suggested size or *Find a size*.
- **Find a size.** A button in *Optimize for AJ*: real runs at up to 8 heights, a table of what printed and what
  failed at each, and *Use this size* at the printable height closest to the one you asked for. If nothing prints,
  the closest attempt is shown read-only with a warning that names the likely cause. A suggested height that was
  never run says "estimate — not tested" and has a *Test it* button. The Eiffel, asked at 500 µm: printable up to
  354 µm, not at 420 µm (est.).
- **Shorter print paths.** The nearest-first path is now improved over the whole layer and used only when it is
  shorter; each layer still starts at the same corner. Coasters at 4 × 4 mm: 4.8 % less travel (est.).
- **Progress bars** while a model loads and while the slice is estimated.
- **Less text.** Buttons are at most 3 words, labels 6, captions one line; the explanations moved to tooltips, *Why*
  / *Details* sections and the user guide. The Size step's fit is one line. Estimates are marked "est." everywhere,
  tooltips included. A test opens every screen in both themes and checks these rules.
- **Smaller fixes.** Electrode metrics use the printed drop size (the arc plus half a droplet). Battery grading never
  asks for a density below 1 %: it takes smaller steps or one uniform tier.
- **Not in 1.3:** a 3D diffusion solve of a whole STL design (the cut and the unit cell only); fitting the battery
  model to rate tests.

## 1.2.0 — Tartnik

- **The app is called Tartnik**, with your logo as its icon (window, taskbar, Start menu, installer). The launcher is
  `Tartnik.exe` and the installer `Tartnik_setup_1.2.0.exe`; it upgrades 1.1 in place and keeps your library, presets
  and settings. The Python package, the command line (`ajslice-cli`), `.ajslice` project files and your folders keep
  the name ajslice. Leftover notes (names, dates, decision numbers, version tags) are gone from the app's text; our
  own estimates say "(est.)" (written files keep "(ours)"); a few long buttons are shorter ("Slice as is").
- **Lattice cells build bottom to top.** The new **node** cell (first in the list, for pillar-strut and truss): the
  struts rise from the cell's bottom corners to one node at half the cell height, then fan out to the top corners.
  Its height follows from your critical angle (√2 · tan θc × the cell width for a square cell; the card shows it).
  A **diamond** cell (truss) is added, stretched in z so every strut leans at θc or more. `bcc` still opens as node.
- **High surface area build** (lattice card): a General and a Battery preset. The numbers — tortuosity, effective
  diffusivity of the pores, surface per volume, longest solid path — come from a table computed for each cell,
  angle and density. Battery grades 2–3 tiers along z, denser at the current collector (≈ 5 porosity points per
  step, bottom tier ε ≥ 0.3), with porosity = 1 − density × (1 − 0.27): ε_wall 0.27 is the FIB-SEM porosity of the
  printed LFP wall. It warns when a tier is thicker than 0.8 × H*, the thickness the electrolyte can feed at that
  C-rate.
- **Battery check, built in** (Battery preset → *Run battery check*): a PyBaMM DFN model of an LFP half-cell
  (Prada 2013 LFP, Li metal, Celgard 25 µm separator) on the card's tiers — utilization and energy per C-rate, the
  thickness at which utilization falls to 80 %, and how much of each tier is used. It runs in its own process with
  Cancel; PyBaMM's usage telemetry is switched off. A model, not calibrated to your ink: every parameter is listed
  with its source and can be edited. No rate-test fitting (PyBOP), as you asked.
- **Articulated models: both designs, every time.** *Jointed* now also offers joints **printed apart and assembled
  after** (a bayonet or dovetail, the parts on the same plate spaced by more than the clearance), checked to hold in
  the assembled pose; each link's line says how to assemble it. *Solid body* bridges the links — the gaps filled
  and the outer edges joined with a fillet ("Solid body (5 links bridged)").
- **Coaster cells.** Where the cells of a patterned body would close at the printable size, the openings are
  redesigned as a symmetric pattern — a ring of openings, symmetric clipped holes, or one centred opening with the
  size at which the full ring returns — never a lone off-centre dot.
- **Base pad** under parametric studies (pad, wavy wall, pillar grid, lattice): an optional circular 2D pad, 4 layers
  by default, the smallest circle around the design plus one line width (`--base-pad [N]`).
- **Calibration from ONE coupon image.** One Keyence colour-map image of the whole coupon (≤ 5 µm per pixel) and the
  colour bar's range: the app registers the coupon by its layout (rotation, mirror, scale), measures every feature
  and lists low-confidence rows for an optional zoom image. A Keyence CSV / Excel height export, when given, replaces
  the colour reading. Several images stay under *Advanced* (CLI: `calibrate-images --one`).
- **Lattice infill for solid bodies** (command line only, off by default: `optimize --infill node:0.15`): a skin plus
  a node-cell lattice inside, struts as drop columns. It is not offered yet: on real bodies the layers where struts
  meet the skin still FAIL, and a design with a FAIL layer is never shown.
- **Not in 1.2:** the 3D battery check (BESFEM) — it crashed on the lattice cells, took ≈ 14 min for one 1C discharge
  of the simplest cell and has no Windows build, so the 1D check stays the only one; the joint coupon's fit row
  for the assembly clearance.

## 1.1.1 — jointed links hold together

- **The manta's links hold (your report, 2026-11-04: "the mantas articulation is not attached").** 1.1.0's joints only
  roofed part of each tongue, so at preset 300 the wing tips dropped out and the tail lifted out. Every link your
  original holds now gets a joint that holds, checked before it is offered, in this order:
  1. the least change (the chevron or strut bracket) when it already holds the way your original does;
  2. a **hook from below turned over a lip** (your idea, 16:44): one part sends a post up from the substrate into a
     ring of the other, the gap open all round; the ring closes over the post's arm at the active angle, and the
     post's top grows out over the ring as a corbel at that angle. Locked: no straight way out;
  3. a plain hook from below (the ring's ceiling closes over the post): it holds sideways and one way up or down, and
     its line says which way it can still come off ("hooked: body 4 lifts straight off upward");
  4. else the link is fused, with the reason and the size at which a hook would fit (an estimate).
- **The hold check (ours).** Every straight way out of each part — up, down, 16 sideways, 48 at an angle — against the
  others, in a few seconds. Your original manta holds all 6 parts; 1.1.0's Jointed manta held none at 300 by this check
  (2 of 6 by a simpler 10-direction check).
- **Names count only links that hold.** "Jointed (5 of 5 links locked)", "Jointed (2 of 5 links locked, 3 hooked)",
  "Jointed (0 of 5 links move: 5 fused)". Parts your original leaves loose (FlyinProp's) stay apart and are named so:
  "Jointed (0 of 1 link move: separate parts, as in the original)" — it said "Jointed (1 of 1 link move)".
- **Never offered if it does not hold.** A Jointed design whose links do not hold as it says — in its own layers or as
  its STL reopens — is not offered, with why.
- **Your manta at 500 µm (ours):** preset 300 gives "Jointed (5 of 5 links locked)", every link a hook over a lip;
  its STL (21 MB) reopens with 0 FAIL and all 6 parts held. The hook stands taller than the wings (up to ≈ 484 µm;
  more material, as you allow). At 300-LFP the 161 µm gap needs ≈ 810 µm of height for even a plain hook, so the
  links are fused ("Jointed (0 of 5 links move: 5 fused)"), each saying it would hook at ≈ 875 µm tall (an estimate).
- Where your original's parts come apart and no style keeps them apart and printable at that size, they are fused as
  in 1.1.0, and the line says so.
- **Known limit:** FlyinProp at 300-LFP needs nearly all of its Jointed time budget (599.5 s of 600 s of optimizer
  CPU here, ours). On a slower or busy machine that output can stop; *Run it without the time limit* then gives it.

## 1.1.0 — every optimized design prints, and the tool runs like a lab instrument

### Your seven test notes (2026-11-01)
- **Preview without saving.** *Use this design* makes the optimized candidate the current, unsaved design ("Optimized
  design — not saved"). Nothing goes on disk until *Export…*; closing or opening another model asks to export or
  discard.
- **No FAIL in an optimized design.** A candidate with any FAIL layer in its own slice is never shown or exported.
  When nothing reaches 0 FAIL the app says why in one sentence and names what would work, with a number (a height in
  µm, a lower critical angle, or allowing removal); a larger size is named only with the height that was computed.
  `ajslice optimize` says the same with its own flags (`--height 580`, `--intent preserve`, `--preset 300`,
  `--allow-removal`, `--no-time-limit`) in its output and in `optimize_summary.json`. It never sends you back and
  forth between the two intents. WARN stays fine.
- **Why nothing came back, in plain words.** The sentence counts every design that was made (those that still failed
  and those that closed an opening), names the cause without flag codes ("thin pillars lean too far at layers
  138–139"), and *Try N µm tall* takes you to the height it names. When every redesign stopped on its time budget it
  says so and offers *Run it without the time limit* on that page too (`--no-time-limit` on the command line).
- Each redesign now gets 240 s of optimizer CPU time instead of 180 s (you asked, 2026-11-04), because a redesign that starts
  from the kept design elements takes longer (Benchy at 300-LFP, solid: 139 s before, over 180 s now; ours). It did
  not bring back a Benchy redesign at 500 µm (see *Benchy* below).
- **Design elements are kept.** Doors, windows, see-through openings, holes and bores stay open in the app's own
  slice of every candidate: narrower or pointed is fine, filled is not. A candidate that would close one is repaired
  or not offered. An element too small to print at that size, or a hollow under a flat roof, is said in a plain line
  with a number (e.g. "open at about 830 µm tall"). Names never claim openings a design does not keep.
- **Rooms, recesses and designed holes, as you decided on 2026-11-03.** A room an opening looks into (a cabin) is kept
  open where a support for it prints: its ceiling stands on a column with corbelled capitals and its windows and doors
  become pointed arches (a vault alone cannot close a closed hollow: measured, a 15–16 µm jut where 4–7 µm is allowed);
  where none prints at that size it is filled, and the line says why with the number; a room a support fills in part
  says which layers ("open up to layer 191, its top (layers 192–220) filled by the support"). The room has one name
  everywhere: *Room under a roof* (a design changed only by it: "Room kept open"). A socket (a blind pocket open to
  the substrate) is kept clear when its pointed roof prints, and offered with a column in it anyway, said plainly ("it
  no longer takes a pin"), with the layers the clear version fails and where its roof closes; a candidate whose own
  walls narrow the socket says so with the width ("280 → 180 µm across at its mouth"). Shallow recesses such as
  lettering may be filled, said in one line with the count (in the bottom face: "like lettering cut into the base").
  A hole the original prints closed is widened to the smallest printable opening with a wall and kept; only one no
  redesign can open is filled, with its numbers.
- **Each candidate's pane lists its design elements** with the numbers, e.g. "Side opening, layers 138–164: narrower,
  16 % open in print (65 % before)", "Bore, layers 193–249: opened, 95 % open in print (0 % before)" — a bore the
  original printed closed is "opened", also when only its wall was thickened. A design changed only by an opened bore
  is named for it ("Bore opened + support"), never "No change". *What changed* and the exported `summary.json` show no
  "—" placeholders, no unchanged "a → a" and no "-0" in a coordinate; the solid body's "volume kept" is said as the
  volume match (IoU) it is.
- **Benchy's chimney.** A bore the slicer would print as one drop per layer is widened to the smallest printable
  opening with a wall round it, so the cap is supported and the bore stays open.
- **Benchy's thin hull walls print.** A wall thinner than one printed line that is joined to a wider part of its layer
  (Benchy's hull sides at 500 µm, about 20 µm) used to get no path at all. With *Widen features thinner than one trace*
  on (the default) it prints as one trace along its middle; with it off, the layer says the walls are skipped and how
  wide they are. A trace that comes closer than the clearance to another part of its layer gets a CLEARANCE warning,
  as any other path does (Benchy: the hull sides 14–33 µm from the cabin and stern walls).
- **A strut printed as one drop that covers only part of its section is a WARN** (your answer of 2026-11-04). The
  single drop stays exactly as it was; where it covers less than 75 % `[ASSUMED]` of the strut's section, each such
  layer says to slow the print speed well down there, one sentence per run of layers with the share covered, in the
  inspector, the layer panel, the command line and the optimizer (its *Before* pane, the no-candidate page and
  `optimize_summary.json`). The print-time estimate does not include the
  slowdown (its factor is not known yet) and says so. Benchy at 500 µm, at 300 and 300-LFP alike: 30 layers in 3 runs
  — the cabin-floor bracket at layers 44–51 (49–50 % covered), the bow at 112–131 (14–74 %), small struts at 164–165
  (39–71 %) (ours).
- **One active process profile.** The header preset and your values (droplet, layer height, critical angle) are what
  the verdict, the diagnosis, the optimizer, the joint coupon, the export and the report use.
- **Struts lean at the critical angle of the print or more** ("if 40 degrees, than 40 degrees or MORE").
- **Watch it print + Save as video.** The deposition animation follows the print order layer by layer; *Save as
  video* writes it (imageio-ffmpeg).
- **Multi-layer pads.** Set the number of layers (or the height); each layer's arc start rotates (the golden angle
  by default) so the shutter on / off points never stack.
- **Articulated models get exactly two outputs:** a *Solid body* version (links fused) and a *Jointed* version with
  open printed joints (chevron, or a strut bracket where a chevron cannot capture) in the slice, the 3D view and the
  exported STL. Each gets its own time budget (600 s of optimizer CPU time [ASSUMED]); when one still stops, its pane
  says why and offers *Run it without the time limit*.
- **The two articulated outputs in the intent's order:** *Solid / max infill* lists the Solid body first, *Preserve*
  the Jointed one. The Jointed version never calls itself fused, and names LFP only on an LFP profile. A missing half's
  pane says both were tried and why this one could not be made, and offers a way on only when the app computed one.
- **A clean exported STL that reopens as designed.** Only the real bodies, each closed and facing outward; a closed
  void (a hollow support's cavity) belongs to the body around it, so the note reads "1 body, with 7 closed voids
  inside", never "3 bodies". Before writing, Export reopens every mesh it would write — the exact one too — and checks
  that every layer comes back within a tenth of a trace of the design and that the slice adds no FAIL; where it would,
  those layers are rebuilt and checked again, and if nothing passes no STL is written and the sheet says why (`ajslice optimize` prints one error line for
  that candidate and still writes the others). Every STL Export wrote in the release check reopens at ×1 with 0 FAIL
  (the manta, the trash bin, the coasters, Benchy at 580 µm; QA3); the LFP jointed manta is 41 MB (was
  146 MB) and the jointed manta at 300 24 MB (was 40 MB) (ours). The header marks it as an ajslice design, so a
  reopened file is not offered for optimizing again and does not shift.
- **A strut held by its own support no longer pinches the STL.** A leaning strut's straight side has exactly its drop's
  outline once on every layer; where the layer's support holds that drop, the surface touched itself there in an edge
  used by 4 faces, and Export refused the mesh as "not closed" (the truss tower's hollow support at 60°: 17 such
  edges). Such a mesh is now rebuilt with its leaning struts 50 nm wider, closed, and then checked on reopen as
  before; a mesh without such an edge is not rebuilt and is byte for byte the same (ours).
- **Only a design Export can write is offered.** A candidate that prints is sliced once more as its STL reopens (no
  strut the slicer is told about: an STL cannot carry one); a design whose struts hold only in this app's own slice is
  redesigned or not offered, and the notes say why with the layers ("the struts hold only as printed by this app;
  reopened as an STL, layers 77–93 would fail"). A mesh whose 1 µm simplification cut a sliver's tip off the design and
  fails beside it is rebuilt exact over the whole cut: FlyinProp's Jointed at 300-LFP now exports in 433 s (17.5 MB,
  reopens with 0 FAIL) where Export refused it after 1,397 s. The thin-wall centrelines run without networkx with an
  identical result (the `.lsp` of Benchy at 500 µm byte for byte the same, the graph work ×6.8 faster); the Export note
  counts the bodies the design counts and names a small separate piece as one ("6 bodies and 1 small piece apart from
  them (0.94 % …)") (ours). The synthetic truss tower at preserve now gets no candidate: its leaning struts hold only
  as this app prints them, and every redesign tried fails as an STL (known limit).
- **The same input gives the same result.** The element redesign's room ridge (`skimage.morphology.medial_axis`)
  broke pixel ties at random on every run, which moved the room's column sites and so whether Benchy's cabin could be
  kept at 580 µm: one candidate in one run, none in the next, and the command line and the app disagreed in QA3. It is
  seeded now, as is the lattice raster's (F9's finding, ours). The command line also passes the model's name as the app
  does.
- **A reopened design opens at its own size** (×1, its own height), not at the size suggestion — the suggestion is
  still shown and is applied only when you ask.
- **Benchy (note 2; you settled it on 2026-11-04).** At 500 µm there is no redesign that keeps its window / door and
  stern hole. The app says why and offers *Try N µm tall*, an estimate: the size at which the thin
  pillar that failed would be wide enough. At 300-LFP, solid, that is *Try 800 µm tall*, and at 800 µm three of its
  redesigns run past the 240 s budget (400 layers), so none is offered. Type 580 µm instead: it gives one ("Thicker
  strokes + solid support", its STL reopens with 0 FAIL; 1.1.0 re-test, ours). 800 µm without the time limit is
  untried. (Documented as a known limit; a size suggestion verified upfront arrived in 1.1.1.)

### Parametric lattices
- *Parametric → Lattice* and `gen lattice`: pillar-strut micro-lattices, trusses and cellular walls; you set the
  cell counts, the card shows the overall print time (ours) and warns above 1 h [ASSUMED].
- Designed junctions (struts with their pillars, X crossings) skip CLEARANCE / CONVERGE; one INFO line says how many.

### Calibration from photos
- *Calibration → From images…* and `calibrate-images`: optical / Keyence / SEM photos of a printed coupon → its
  filled measurement sheet, overlays and provenance; heights from the colour map relative to the local substrate.
  The images are read where they are and never changed.

### Professional software
- **Projects** (`.ajslice`): the model, the active profile, settings, the chosen optimized design, notes and history;
  open / save / recent; undo / redo (Ctrl+Z / Ctrl+Y).
- **Windows installer** (per user, no admin rights): Start-menu entries, `.ajslice` file association, an uninstaller
  in *Apps & features* that keeps your library, presets and records. The portable ZIP stays. The installer is not
  code-signed: the first start shows "Windows protected your PC" → *More info* → *Run anyway*.
- **About** shows the version, build date, git ref, the preset table and every library's licence (from the installed
  packages); *What's new* (this page). **No update check in 1.1:** the app never
  reads a release feed.
- **The optimizer runs in its own process:** Cancel ends it at once and a memory spike cannot take the app down.
- **Diagnostics:** *Help → Save diagnostics…* writes a zip (log, versions, settings, last summary; no geometry unless
  ticked).
- **Presets & inks** (⋯ menu): the built-in presets (read only) and yours, each value with where it came from
  (measured, borrowed, assumed, yours); *Use*, *Duplicate & edit*, *Diff*, *Import* / *Export*. A coupon or photo fit
  makes a new version (`_v02`, …) and never overwrites one. **Your inks are one table you fill in** (Presets & inks ›
  Inks): a row per ink — ink_id, name, dried density, solids fraction, the optional active fraction, notes — that you
  add and delete; empty cells stay [MISSING] (no typical value is ever filled in). It is a CSV in the app's own data
  (Import / Export CSV); your registry's `inks.csv` is only read, its ink_ids suggested. Values kept by an earlier
  build (`inks.json`) are moved into the table once.
- **Print report (PDF):** *Export → Also write a print report*, or *Report…*: the design views, the profile with its
  sources, the checks in plain words, print time (ours), what the optimizer changed, the electrode metrics and the
  SHA-256 of every file written.
- **User guide** (`docs/USER_GUIDE.md`, also as a PDF in the package): **F1** opens it at the section for what is on
  screen; ⓘ on every panel. *Keyboard shortcuts* moved to **Ctrl+/** and lists every key the app has.

### Records and batch runs
- **Batch runs** (`ajslice batch`, *Batch…*): a folder or list of STLs through slice or optimize with the active
  profile and one size; each file in its own process, one at a time; resumable; `batch_summary.csv` + `.html`.
  Nothing is written per file unless you keep the outputs.
- **Print records:** each export keeps a pending record next to the `.lsp`. *Log this print…* (or `ajslice records
  log`) shows the exact row and appends it to your `registry/prints.csv` after you confirm it; existing rows are never
  edited and empty fields stay empty. The focusing ratio is shown, computed from the flows, and never stored. The
  *Prints* tab lists and filters the rows.

## 1.0.0
- The v1.0 optimizer (*Optimize for AJ…*, `ajslice optimize`), the joint coupon and the desktop app as tested by the maintainer
  on 2026-11-01. See docs/PLAN_v1.0.md.
