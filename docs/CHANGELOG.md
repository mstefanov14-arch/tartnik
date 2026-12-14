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

## 1.2.0 – 1.6.0 — earlier history (brief)

- **1.4.0 – 1.6.0:** Print-in-place loop-pin sizing, calibration coupon expansion (stepped wall ladder, tall gap comb, Arc stroke row, ledges), assumptions catalogue, and porous-electrode Echem diffusion maps.
- **1.2.0 – 1.3.x:** Tartnik desktop branding, parametric micro-lattices (`gen lattice`), PyBaMM LFP battery check, *Find a size*, single-image calibration, and compact UI text.

## 1.1.0 — brief history

- Design-preserving geometry optimizer (`optimize`), articulated joints, `.ajslice` projects, **Batch runs** (`ajslice batch`), print records, and Windows packaging.

## 1.0.0 — initial optimizer and desktop release

- Initial design-preserving optimizer, dense spiral pads, trimmed wavy walls, calibration coupon fitting (`calibrate-fit`), coverage maps, and native PySide6 desktop app.
