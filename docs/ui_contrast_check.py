"""WCAG 2.x contrast ratios of the UI colour tokens in docs/UI_DESIGN_BRIEF.md §5.1 (v2, CMU palette; ours, 2026-10-26).
Run: python docs/ui_contrast_check.py — text needs >= 4.5:1, UI components / icons / indicators >= 3:1.
CMU values: brand.cmu.edu (core: Carnegie Red, Black, Iron Gray, Steel Gray, White; Tartan / Campus secondaries)."""


def lum(h):
    h = h.lstrip("#"); r, g, b = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def cr(a, b):
    la, lb = sorted([lum(a), lum(b)], reverse=True)
    return (la + 0.05) / (lb + 0.05)


# (token, colour, minimum ratio, role) checked against every surface of the theme
THEMES = {
    "dark": dict(surfaces=["#000000", "#121212", "#1C1C1C"], checks=[
        ("text", "#FFFFFF", 4.5), ("text-2", "#E0E0E0", 4.5), ("text-muted", "#8C8C8F", 4.5),
        ("outline Iron Gray", "#6D6E71", 3.0), ("ok text", "#1AA059", 4.5), ("ok icon Green Thread", "#009647", 3.0),
        ("warn Gold Thread", "#FDB515", 4.5), ("fail text", "#F1545F", 4.5), ("fail icon Scots Rose", "#EF3A47", 3.0)]),
    "dark (bg / surface only)": dict(surfaces=["#000000", "#121212"], checks=[
        ("brand indicator Carnegie Red", "#C41230", 3.0)]),
    "light": dict(surfaces=["#FFFFFF", "#F2F2F2"], checks=[
        ("text", "#000000", 4.5), ("text-2", "#3A3A3A", 4.5), ("text-muted Iron Gray", "#6D6E71", 4.5),
        ("brand Carnegie Red", "#C41230", 4.5), ("ok", "#007839", 4.5), ("warn text", "#86600B", 4.5),
        ("fail Skibo Red", "#941120", 4.5)]),
}
PAIRS = [("white on Carnegie Red (primary button)", "#FFFFFF", "#C41230", 4.5),
         ("black on Gold Thread (warn fill, light)", "#000000", "#FDB515", 4.5)]

if __name__ == "__main__":
    bad = 0
    for theme, t in THEMES.items():
        print(f"== {theme}")
        for name, col, need in t["checks"]:
            rs = [cr(col, bg) for bg in t["surfaces"]]
            ok = min(rs) >= need; bad += not ok
            print(f"  {'ok ' if ok else 'LOW'} {name:30s} {col}  min {min(rs):5.2f} (needs {need})")
    for name, fg, bg, need in PAIRS:
        r = cr(fg, bg); ok = r >= need; bad += not ok
        print(f"  {'ok ' if ok else 'LOW'} {name:40s} {r:5.2f} (needs {need})")
    print("Carnegie Red vs Scots Rose (brand vs fail):", round(cr("#C41230", "#EF3A47"), 2), "- icon + word carry it")
    raise SystemExit(1 if bad else 0)
