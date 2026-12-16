"""Schematic preview of the city grid, written only to build/01-layout/plan.svg.

    python units/01-layout/plan.py [--street-z -9]

Top: plan with rows, corridors, cross streets, the street domain of 04 and the reflected
view at the first, middle and last frame. Bottom: front faces of the lots projected through
the glass reflection for the same frames, painted far to near, with the mullion axes from
core.contract. The street level is an assumption of this preview, not part of the contract.
This is a layout diagram, not a render: no materials, light, side faces or Blender.
"""
import argparse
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


def shade(t):
    """Grey ramp from near (dark) to far (light), t in [0, 1]."""
    v = int(40 + 150 * max(0.0, min(1.0, t)))
    return f"rgb({v},{v},{v + 18})"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--street-z", type=float, default=-9.0)
    args = parser.parse_args()
    spec = json.loads((ROOT / "spec" / "shot.json").read_text(encoding="utf8"))
    layout = load(HERE / "layout.py", "unit_01_layout_plan")
    contract = load(ROOT / "core" / "contract.py", "unit_01_contract_plan")
    plan = layout.plan(spec)
    lots, rows = plan["lots"], plan["rows"]
    cam = spec["camera"]
    k = cam["sensor"] / cam["lens"]
    frames = (1, (spec["frames"] + 1) // 2, spec["frames"])
    far = rows[-1]["back"]
    span = max(row["extent"] for row in rows) + 40
    scale = 1.4
    W = int(2 * span * scale)
    H = int((-far + 30) * scale)
    px = lambda x: (x + span) * scale
    py = lambda y: (10 - y) * scale
    out = [f'<rect x="0" y="0" width="{W}" height="{H}" fill="#f4f2ee"/>',
           f'<rect x="0" y="{py(-8):.1f}" width="{W}" height="{(47 * scale):.1f}" fill="#d9d2c4"/>',
           f'<text x="8" y="{py(-30):.1f}" font-size="14">street domain of 04, y -55 ... -8</text>',
           f'<line x1="0" y1="{py(0):.1f}" x2="{W}" y2="{py(0):.1f}" stroke="#2a6" stroke-width="2"/>',
           f'<text x="8" y="{py(0) - 4:.1f}" font-size="14">glass y=0</text>']
    for c in plan["crossings"]:
        x0, x1 = max(c["x0"], -span), min(c["x1"], span)
        if x1 <= x0:
            continue
        out.append(f'<rect x="{px(x0):.1f}" y="{py(-55):.1f}" width="{(x1 - x0) * scale:.1f}" '
                   f'height="{(rows[-1]["front"] + 55) * -scale:.1f}" fill="#e3ddd0"/>')
    top = max(lot["height"] for lot in lots)
    for lot in lots:
        x0, y1 = lot["x"] - lot["width"] / 2, lot["y"] + lot["depth"] / 2
        out.append(f'<rect x="{px(x0):.1f}" y="{py(y1):.1f}" width="{lot["width"] * scale:.1f}" '
                   f'height="{lot["depth"] * scale:.1f}" fill="{shade(1 - lot["height"] / top)}"/>')
    for row in rows:
        out.append(f'<text x="6" y="{py(row["front"]) - 4:.1f}" font-size="13">'
                   f'row {row["row"]}{" closed" if row["closed"] else ""}, front y={row["front"]:g}</text>')
    for f, color in zip(frames, ("#c33", "#36c", "#a5a")):
        x, y, _, s = contract.pose(f)
        for u in (0.0, 1.0):
            d = -far - y
            out.append(f'<line x1="{px(x):.1f}" y1="{py(-y):.1f}" x2="{px(x + (u - 0.5 + s) * d * k):.1f}" '
                       f'y2="{py(far):.1f}" stroke="{color}" stroke-width="1.5"/>')
        out.append(f'<text x="{px(x + s * 300 * k):.1f}" y="{py(far) + 22:.1f}" font-size="13" fill="{color}" '
                   f'text-anchor="middle">frame {f}</text>')
    # Reflection panels.
    pw, ph, gap = 560, 315, 24
    panel_y = H + 30
    sh = cam["sensor"] * 9 / 16
    for n, f in enumerate(frames):
        x, y, z, s = contract.pose(f)
        ox = gap + n * (pw + gap)
        out.append(f'<svg x="{ox}" y="{panel_y}" width="{pw}" height="{ph}" viewBox="0 0 1 0.5625" '
                   f'preserveAspectRatio="none"><rect width="1" height="0.5625" fill="#1d2433"/>')
        faces = sorted(lots, key=lambda lot: lot["y"] + lot["depth"] / 2)
        for lot in faces:
            yf = lot["y"] + lot["depth"] / 2
            d = -yf - y
            u0 = 0.5 - s + (lot["x"] - lot["width"] / 2 - x) / (d * k)
            u1 = 0.5 - s + (lot["x"] + lot["width"] / 2 - x) / (d * k)
            v0 = 0.5625 * (0.5 - (args.street_z + lot["height"] - z) * cam["lens"] / (d * sh))
            v1 = 0.5625 * (0.5 - (args.street_z - z) * cam["lens"] / (d * sh))
            if u1 < 0 or u0 > 1:
                continue
            t = (-yf - 58) / (-far - 58)
            out.append(f'<rect x="{u0:.5f}" y="{v0:.5f}" width="{u1 - u0:.5f}" height="{v1 - v0:.5f}" '
                       f'fill="{shade(0.15 + 0.6 * t)}" stroke="#1d2433" stroke-width="0.0015"/>')
        for e in spec["panes"]["edges"]:
            u = contract.screen_x(f, e)
            if 0 <= u <= 1:
                out.append(f'<line x1="{u:.5f}" y1="0" x2="{u:.5f}" y2="0.5625" stroke="#e8c070" stroke-width="0.004"/>')
        horizon = 0.5625 * 0.5
        out.append(f'<line x1="0" y1="{horizon}" x2="1" y2="{horizon}" stroke="#6a7" stroke-width="0.0015" '
                   f'stroke-dasharray="0.01 0.01"/></svg>')
        out.append(f'<text x="{ox}" y="{panel_y + ph + 18}" font-size="14">frame {f}: reflection of front '
                   f'faces, street z={args.street_z:g} (preview assumption), mullion axes in amber</text>')
    total_w = max(W, gap + 3 * (pw + gap))
    total_h = panel_y + ph + 34
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="{total_h}" '
           f'font-family="sans-serif">' + "".join(out) + "</svg>\n")
    target = ROOT / "build" / "01-layout"
    target.mkdir(parents=True, exist_ok=True)
    (target / "plan.svg").write_text(svg, encoding="utf8")
    print(f"{len(lots)} lots -> {(target / 'plan.svg').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
