"""Schematic preview of the city grid, written only to build/01-layout/.

    python units/01-layout/plan.py [--variant 2] [--frames 115 250 279] [--street-z Z]
    python units/01-layout/plan.py --sphere      # city in the hero ball, rounds 2 and 3
    python units/01-layout/plan.py --screening   # wider ball band of round 4, kept and candidate

Top: plan with rows, cross streets, the street domain of 04, the row-0 passage and setback
forecourts, the reflected view of the first and last panel frame and the line of sight to
the hero ball at the hero frames. Bottom: the reflection of the lot boxes for the panel
frames from view.py, nearest house first, darker when nearer, row 0 warmer, with the
central band, the mullion axes from core.contract and the hero ball. The ground level comes
from spec.continuity unless --street-z overrides it. This is a diagram, not a render.
"""
import argparse
import copy
import importlib.util
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load(path, name):
    loader = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


def shade(t, warm=False, side=False):
    """Grey ramp from near (dark) to far (light), t in [0, 1]; row 0 warmer, sides darker."""
    v = int(46 + 150 * max(0.0, min(1.0, t))) - (22 if side else 0)
    return f"rgb({v + (26 if warm else 0)},{v + (8 if warm else 0)},{v + (0 if warm else 18)})"


SPHERE_COLOURS = {"row0": (120, 78, 50), "row1": (70, 80, 105), "deeper": (95, 105, 130), "sky": (22, 30, 52),
                  "street": (40, 42, 46), "ground": (70, 78, 66), "frame": (5, 5, 5), "interior": (150, 140, 110),
                  "void": (230, 0, 200), "away": (255, 255, 255), "miss": (255, 255, 255)}


def sphere(spec, view, screening=False):
    """Close-up frames of the sphere band, zoomed: rounds 2 and 3, or the wider band of round 4
    with the kept plan and the candidate that was not applied."""
    layout, path = view.L, view.L.camera_path(spec)
    if screening:
        plans = (("round 3 kept", layout.plan(spec)), ("round 4 candidate", layout.plan(spec, lift=layout.SECOND_ROW_CANDIDATE)))
        frames, band, zoom = view.SCREENING, view.SCREEN_BAND, 3
    else:
        plans = (("round 2", layout.plan(spec, setbacks=layout.ROUND2_SETBACKS)), ("round 3", layout.plan(spec)))
        frames, band, zoom = view.CLOSEUP, view.SPHERE_BAND, 4
    pad = 18
    out, cw, ch = [], 0, 0
    for r, (name, plan) in enumerate(plans):
        for c, f in enumerate(frames):
            mirror = view.sphere_view(spec, plan["lots"], f, band=band, path=path)
            cw, ch = len(mirror["cols"]) * zoom, len(mirror["rows"]) * zoom
            ox, oy = pad + c * (cw + pad), 30 + r * (ch + 40)
            for i, u in enumerate(mirror["cols"]):
                for j, v in enumerate(mirror["rows"]):
                    kind, hit, _ = mirror["grid"][(u, v)]
                    t = 0 if not hit or not hit[3] else max(0.0, min(1.0, (hit[3] - 55) / 280)) * 0.8
                    rgb = tuple(int(x + (235 - x) * t) for x in SPHERE_COLOURS[kind])
                    out.append(f'<rect x="{ox + i * zoom}" y="{oy + j * zoom}" width="{zoom}" height="{zoom}" fill="rgb{rgb}"/>')
            if f == frames[-1]:
                au = (view.ACCENT[0] - mirror["cols"][0]) * view.PIXELS[0] * zoom + ox
                av = (view.ACCENT[1] - mirror["rows"][0]) * view.PIXELS[1] * zoom + oy
                out.append(f'<circle cx="{au:.1f}" cy="{av:.1f}" r="{view.accent_clearance(mirror) * zoom:.1f}" '
                           f'fill="none" stroke="#ffd34d" stroke-width="2"/>')
            share = mirror["share"]
            out.append(f'<text x="{ox}" y="{oy + ch + 14}" font-size="12">{name} · {f}: row 0 {share.get("row0", 0):.0%}, '
                       f'row 1 {share.get("row1", 0):.0%}, deeper {share.get("deeper", 0):.0%}, sky {share.get("sky", 0):.0%}, '
                       f'void {share.get("void", 0):.1%}</text>')
    width, height = pad + len(frames) * (cw + pad), 30 + len(plans) * (ch + 40)
    title = (f"hero ball, band u {band[0]}, v {band[1]} at {view.PIXELS[0]}x{view.PIXELS[1]}, x{zoom}; "
             f"yellow: free radius around the accent {view.ACCENT} at {frames[-1]}; diagram, not a render")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="sans-serif">'
            f'<rect width="{width}" height="{height}" fill="#fff"/><text x="{pad}" y="20" font-size="14">{title}</text>'
            + "".join(out) + "</svg>\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=int, default=None, choices=(1, 2))
    parser.add_argument("--frames", type=int, nargs="+", default=[115, 250, 279])
    parser.add_argument("--street-z", type=float, default=None)
    parser.add_argument("--sphere", action="store_true")
    parser.add_argument("--screening", action="store_true")
    args = parser.parse_args()
    spec = json.loads((ROOT / "spec" / "shot.json").read_text(encoding="utf8"))
    view = load(HERE / "view.py", "unit_01_view_plan")
    if args.sphere or args.screening:
        target = ROOT / "build" / "01-layout"
        target.mkdir(parents=True, exist_ok=True)
        name = target / ("screening.svg" if args.screening else "sphere.svg")
        name.write_text(sphere(spec, view, screening=args.screening), encoding="utf8")
        print(f"sphere band -> {name.relative_to(ROOT)}")
        return
    layout = view.L
    contract = load(ROOT / "core" / "contract.py", "unit_01_contract_plan")
    if args.street_z is not None:
        spec = copy.deepcopy(spec)
        street = dict(layout.FALLBACK["street"], **spec.get("continuity", {}).get("street", {}))
        street["road_z"] = args.street_z - street["curb"]
        spec.setdefault("continuity", {})["street"] = street
    variant = args.variant or layout.VARIANT
    plan = layout.plan(spec, variant)
    lots, rows = plan["lots"], plan["rows"]
    shot = layout.continuity(spec)
    path = layout.camera_path(spec)
    cam = spec["camera"]
    k = cam["sensor"] / cam["lens"]
    far = rows[-1]["back"]
    span = max(row["extent"] for row in rows) + 40
    scale = 1.4
    W, H = int(2 * span * scale), int((-far + 30) * scale)
    px = lambda x: (x + span) * scale
    py = lambda y: (10 - y) * scale
    out = [f'<rect x="0" y="0" width="{W}" height="{H}" fill="#f4f2ee"/>',
           f'<rect x="0" y="{py(-8):.1f}" width="{W}" height="{(-8 - shot["street_end_y"]) * scale:.1f}" fill="#d9d2c4"/>',
           f'<text x="8" y="{py(-30):.1f}" font-size="14">street domain of 04, y {shot["street_end_y"]:g} ... -8</text>',
           f'<line x1="0" y1="{py(0):.1f}" x2="{W}" y2="{py(0):.1f}" stroke="#2a6" stroke-width="2"/>',
           f'<text x="8" y="{py(0) - 4:.1f}" font-size="14">glass y=0 · variant {variant}</text>']
    for c in plan["crossings"]:
        x0, x1 = max(c["x0"], -span), min(c["x1"], span)
        if x1 > x0:
            out.append(f'<rect x="{px(x0):.1f}" y="{py(shot["street_end_y"]):.1f}" width="{(x1 - x0) * scale:.1f}" '
                       f'height="{(rows[-1]["front"] - shot["street_end_y"]) * -scale:.1f}" fill="#e3ddd0"/>')
    for p in plan["passages"]:
        out.append(f'<rect x="{px(p["x0"]):.1f}" y="{py(p["front"]):.1f}" width="{(p["x1"] - p["x0"]) * scale:.1f}" '
                   f'height="{(p["front"] - p["back"]) * scale:.1f}" fill="#f2d7a6" stroke="#b07a20"/>')
    for block in plan["blocks"]:
        for ident, setback in block["setbacks"].items():
            lot = next(l for l in lots if l["id"] == ident)
            out.append(f'<rect x="{px(lot["x"] - lot["width"] / 2):.1f}" y="{py(block["front"]):.1f}" '
                       f'width="{lot["width"] * scale:.1f}" height="{setback * scale:.1f}" fill="none" '
                       f'stroke="#b07a20" stroke-dasharray="3 2"/>')
    top = max(lot["height"] for lot in lots)
    for lot in lots:
        x0, y1 = lot["x"] - lot["width"] / 2, lot["y"] + lot["depth"] / 2
        out.append(f'<rect x="{px(x0):.1f}" y="{py(y1):.1f}" width="{lot["width"] * scale:.1f}" '
                   f'height="{lot["depth"] * scale:.1f}" fill="{shade(1 - lot["height"] / top)}"/>')
    for row in rows:
        out.append(f'<text x="6" y="{py(row["front"]) - 4:.1f}" font-size="13">'
                   f'row {row["row"]}{" closed" if row["closed"] else ""}, front y={row["front"]:g}</text>')
    for f, color in zip((args.frames[0], args.frames[-1]), ("#c33", "#36c")):
        x, y, _, s = path[f - 1]
        for u in (0.0, 1.0):
            d = -far - y
            out.append(f'<line x1="{px(x):.1f}" y1="{py(-y):.1f}" x2="{px(x + (u - 0.5 + s) * d * k):.1f}" '
                       f'y2="{py(far):.1f}" stroke="{color}" stroke-width="1.2"/>')
    for f, (x, y, slope) in layout.hero_sight(spec, path).items():
        d = -rows[2]["back"] - y
        out.append(f'<line x1="{px(x):.1f}" y1="{py(-y):.1f}" x2="{px(x + slope * d):.1f}" y2="{py(rows[2]["back"]):.1f}" '
                   f'stroke="#c58b00" stroke-width="1.6"/>')
    out.append(f'<text x="{W - 8}" y="{H - 10}" font-size="13" text-anchor="end">gold: line of sight to the '
               f'hero ball at {", ".join(map(str, layout.HERO_FRAMES))}; red/blue: frames {args.frames[0]} and {args.frames[-1]}</text>')
    pw, ph, gap = 560, 315, 24
    panel_y = H + 30
    n = 280
    for i, f in enumerate(args.frames):
        pose = path[f - 1]
        mirror = view.View(spec, lots, pose)
        ox = gap + i * (pw + gap)
        out.append(f'<svg x="{ox}" y="{panel_y}" width="{pw}" height="{ph}" viewBox="0 0 1 0.5625" '
                   f'preserveAspectRatio="none"><rect width="1" height="0.5625" fill="#1d2433"/>')
        for u in view.columns(n):
            pieces = mirror.column(u)
            ground = pieces[0][1] if pieces else 0.5
            out.append(f'<rect x="{u - 0.5 / n:.5f}" y="{ground * 0.5625:.5f}" width="{1 / n + 1e-4:.5f}" '
                       f'height="{(1 - ground) * 0.5625:.5f}" fill="#30333a"/>')
            for a, b, depth, ident, face in pieces:
                t = (depth - 58) / (-far - 58)
                out.append(f'<rect x="{u - 0.5 / n:.5f}" y="{a * 0.5625:.5f}" width="{1 / n + 1e-4:.5f}" '
                           f'height="{(b - a) * 0.5625:.5f}" fill="{shade(0.1 + 0.75 * t, mirror.row[ident] == 0, face != "front")}"/>')
        (u0, u1), (v0, v1) = view.BAND
        out.append(f'<rect x="{u0}" y="{v0 * 0.5625:.4f}" width="{u1 - u0}" height="{(v1 - v0) * 0.5625:.4f}" '
                   f'fill="none" stroke="#9fd" stroke-width="0.0015" stroke-dasharray="0.008 0.006"/>')
        for e in spec["panes"]["edges"]:
            u = contract.screen_x(f, e)
            if 0 <= u <= 1:
                out.append(f'<line x1="{u:.5f}" y1="0" x2="{u:.5f}" y2="0.5625" stroke="#e8c070" stroke-width="0.004"/>')
        uc, vc, r = view.hero_disc(spec, pose)
        if 0 <= uc <= 1:
            out.append(f'<circle cx="{uc:.5f}" cy="{vc * 0.5625:.5f}" r="{r:.5f}" fill="#d9a521"/>'
                       f'<circle cx="{uc:.5f}" cy="{vc * 0.5625:.5f}" r="{r * view.HERO_RING:.5f}" fill="none" '
                       f'stroke="#d9a521" stroke-width="0.0012"/>')
        out.append('</svg>')
        m = view.metrics(spec, lots, f, path)
        hero = "" if not m["hero"] else f", ball face {m['hero']['nearest']:.1f} m"
        out.append(f'<text x="{ox}" y="{panel_y + ph + 18}" font-size="14">frame {f}: row 0 {m["row0"]:.0%} of '
                   f'the band{hero}, ground z={shot["ground_z"]:g}</text>')
    total_w = max(W, gap + len(args.frames) * (pw + gap))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="{panel_y + ph + 34}" '
           f'font-family="sans-serif">' + "".join(out) + "</svg>\n")
    target = ROOT / "build" / "01-layout"
    target.mkdir(parents=True, exist_ok=True)
    name = target / f"plan-v{variant}.svg"
    name.write_text(svg, encoding="utf8")
    print(f"{len(lots)} lots, variant {variant} -> {name.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
