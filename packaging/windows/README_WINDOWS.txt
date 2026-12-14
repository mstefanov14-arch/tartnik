Tartnik (ajslice) __VERSION__ for Windows (64-bit) — portable, nothing to install
==================================================================================

What this is
  A self-contained copy of Tartnik (the ajslice package): its own Python (__PYTHON__), every library it needs (the versions the test
  suite ran against), the ajslice source with its tests, and two launchers. Nothing is installed, no admin rights,
  no internet needed. To remove it, delete the folder.
  Tartnik.exe opens the desktop app — a normal Windows application window (Qt). No browser, no local web server,
  no console window. (Tartnik is the app's name from 1.2; the package, the command line and .ajslice files keep
  the ajslice name.)

Installer or ZIP (v1.1)
  Tartnik_setup___VERSION__.exe installs the same program for your Windows account only (no admin rights) in
  %LOCALAPPDATA%\Programs\ajslice, with Start-menu entries (Tartnik, Tartnik command line), .ajslice project files
  and an uninstaller in Settings > Apps (it keeps your structure library, presets and settings unless you tick the
  box). The installer is not code-signed: Windows SmartScreen says "Windows protected your PC" the first time ->
  "More info" -> "Run anyway". An upgrade over an older install keeps your data. Details: app\docs\INSTALL.md.
  The steps below are for the portable ZIP.

First time
  1. Before extracting: right-click the ZIP -> Properties -> tick "Unblock" (if shown) -> OK.
     (Otherwise Windows marks every file as "from the internet" and asks about each program.)
  2. Extract the whole ZIP to a short local path, e.g.  C:\ajslice\  or your Documents folder.
     Not inside a cloud-synced folder (syncing thousands of small files slows everything down).
  3. Double-click  Tartnik.exe .
     If Windows SmartScreen says "Windows protected your PC": click "More info" -> "Run anyway"
     (the launcher is not code-signed).
  4. The Tartnik window opens (the very first start can take up to a minute while Python and matplotlib build their
     caches). Close the window to quit. Nothing listens on the network.
  5. The 3D views need OpenGL 2.1 or newer (any GPU driver from the last decade; over Remote Desktop it may be
     missing) — without it they show a short message and the 2D layer view still works.

Files
  Tartnik.exe        the desktop app (a native window; no console)
  ajslice-cli.exe    the command line, e.g. in PowerShell / cmd:
                       & "C:\ajslice\ajslice-cli.exe" slice part.stl --nozzle 300 --droplet 30 --layer 2 --crit 40 --auto-scale --out out\part
                       & "C:\ajslice\ajslice-cli.exe" slice part.stl --nozzle 300 --droplet 30 --layer 2 --crit 40 --max-width 5000 --max-depth 5000 --max-height 200 --separate-height --out out\part
                       & "C:\ajslice\ajslice-cli.exe" gen coupon --nozzle 300 --droplet 30 --layer 2 --crit 40 --out out\coupon
                       & "C:\ajslice\ajslice-cli.exe" calibrate-fit out\coupon\Calibration_Coupon_measurements.csv --id 300-MYINK --out my_nozzles.json
                       & "C:\ajslice\ajslice-cli.exe" multi part.stl --segments 300:40,300-NMC:top --out out\mm
                     (1.7.1: multi-material, one .lsp per segment and a run sheet; command line only.
                     A large .lsp is written as functions <name>-part-001, -002, ...; in AutoCAD you still type
                     the name, which is the file's name.)
                       & "C:\ajslice\ajslice-cli.exe" --help
  ajslice.cmd,       the same two launchers as plain scripts — use these if an .exe is blocked by a company
  ajslice-cli.cmd    policy or antivirus; ajslice.cmd also shows the app's messages in a console (troubleshooting)
  selftest.cmd       runs the ajslice test suite on THIS computer with THIS bundle (__TESTS__; ~10–30 min).
                     Results: selftest_report.xml next to it. Tests that need a browser driver are skipped
                     (the legacy Streamlit app was retired in 1.7.2 in favour of the desktop app); the desktop-app
                     tests open windows briefly.
  selftest.cmd quick the short check (1.7): the battery check, the fast tests (the same set as the build's fast
                     tier) and one slice of a test shape into %TEMP%\tartnik_selftest_quick. It ends with ONE line,
                     "SELFTEST QUICK: PASS" or "SELFTEST QUICK: FAIL - <the step that failed>", and does not wait
                     for a key (run it from a console to read it). Results: selftest_quick_report.xml next to it.
                     About 2 minutes on the build machine; not timed on Windows yet.
  library\           the structure library the app saves to (created on first start; AJSLICE_LIBRARY overrides)
  app\               ajslice __VERSION__ (source, docs, tests) — app\README.md is the full manual
  python\            the bundled Python and libraries (do not edit)

Your own nozzle presets (e.g. from the calibration coupon)
  Set AJSLICE_NOZZLES to the JSON that `calibrate-fit --out` wrote, then start Tartnik.exe from that console:
      $env:AJSLICE_NOZZLES = "C:\ajslice\my_nozzles.json" ; & "C:\ajslice\Tartnik.exe"
  (the desktop app's Calibration panel can also fit a filled sheet and save the preset table).

If something goes wrong
  - The app writes its messages to %LOCALAPPDATA%\ajslice\ajslice_gui.log; if it stops with an error a message box
    says so. ajslice.cmd starts the same app with a console that shows every message — copy it for troubleshooting.
  - "python\python.exe is not next to this program": the ZIP was not fully extracted — extract the whole folder.
  - Windows and this package: built in the cloud for Windows x64 from the official sources. The v0.5.3 selftest on a
    Windows laptop passed 707 of 746 tests; the other 32 were Linux assumptions in the tests (bash, os.getloadavg,
    SIGINT, "/" in paths, a machine-speed threshold, maths-library noise in a fixture hash, brotli) — fixed in v0.5.4.
    Expected now: everything passes except the tests that need Blender (bpy), a browser driver or pip/internet.
    [VERIFY on this run]
  - A CLI run stops with Ctrl+C or Ctrl+Break and writes nothing (exit 2).
  - v0.6: size-to-fit (max width / depth / height, + "scale height separately" for flat parts) and features thinner
    than one trace widened to one trace with the pattern's gaps checked (GAP) — app\README.md, "Size-to-fit and thin
    features". Untick "Widen features thinner than one trace" (or --thin drop) for the v0.5 behaviour.
  - v0.7: the measured "300-NMC" preset (from the NMC calibration coupon), growth matching for walls / fills, the
    STEP lean rule and a faster print order with travel time at 12 mm/s — app\README.md, "Measured NMC preset, growth
    matching, faster print order". Sidebar: "Match wall / fill growth…", "Print order within a layer".
  - v0.8: the desktop app (no browser) — README.md "The desktop app (v0.8)"; fill edges (Auto / Inset / Full coverage) and a
    0.2 s per feature shutter-time baseline in the print times ([ASSUMED], from approximate run times).

Built __BUILT__ from ajslice __VERSION__ (git __COMMIT__). Python: __PYTHON_SRC__.
Third-party licenses: THIRD_PARTY_NOTICES.txt (v1.1: generated by the build from each bundled package's own metadata —
Qt / PySide6 under the LGPL v3 as separate, replaceable DLLs; the ffmpeg executable inside imageio-ffmpeg as its own
strings state it), python\LICENSE.txt, each library's *.dist-info\ folder, app\ajslice\gui\fonts\ (SIL OFL 1.1),
app\ajslice\gui\icons\LICENSE_lucide.txt (ISC). The app's About shows them.
