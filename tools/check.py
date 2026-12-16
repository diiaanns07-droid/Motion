"""Portable preflight. Does not execute plug-ins or require Blender."""
import argparse
import ast
import sys
from pathlib import Path
sys.dont_write_bytecode = True
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "core"))
from contract import SPEC, UNITS, pose, spans, screen_x

parser = argparse.ArgumentParser()
parser.add_argument("--unit", type=int, choices=range(1,13))
args = parser.parse_args()
assert SPEC["frames"] % SPEC["preview_step"] == 0
assert len(UNITS) == len(set(UNITS)) == 12
states = SPEC["panes"]["states"]
assert len(states) == len(SPEC["panes"]["edges"])-1 == 4
prev = -10
solo = set()
overlaps = 0
for f in range(1, SPEC["frames"]+1):
    x,y,z,shift = pose(f)
    assert x>prev and y<0 and 0.8<z<1.9
    prev = x
    pieces = spans(f)
    assert abs(sum(b-a for a,b in pieces.values())-1)<1e-9
    assert len(pieces) in (1,2)
    if len(pieces)==1:
        solo.update(pieces)
    else:
        overlaps += 1
    assert screen_x(f,-4.8) < 0 and screen_x(f,4.8) > 1
assert solo == set(states)
print(f"PASS {SPEC['frames']} frames, {len(solo)} stages, {overlaps} split frames")
for path in sorted(root.glob("*/*.py")) + sorted(root.glob("units/*/*.py")):
    ast.parse(path.read_text(encoding="utf8"), filename=str(path))
for i, slug in enumerate(UNITS, 1):
    assert (root/"tasks"/(slug+".md")).is_file() and (root/"units"/slug/"README.md").is_file()
    script, function = {1:("layout.py","layout"),7:("materials.py","make_materials"),
                        11:("index.html",None),12:("sound.py",None)}.get(i,("build.py","build"))
    p = root/"units"/slug/script
    if not p.exists():
        if i==args.unit:
            raise SystemExit(f"Missing {p.relative_to(root)}")
        continue
    if function:
        tree = ast.parse(p.read_text(encoding="utf8"))
        assert any(isinstance(n,ast.FunctionDef) and n.name==function for n in tree.body), p
    print(f"FOUND {slug}/{script}")
print("PASS assignments and source syntax. Render quality must be reviewed separately.")
