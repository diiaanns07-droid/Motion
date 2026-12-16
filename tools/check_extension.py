"""Check the timing of both film segments and print frame references for all units."""
import json
import math
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
from contract import SPEC, project, screen_x
from extension import MARKS, camera_at, project_uv, reflection_ray

hero = SPEC["continuity"]["hero"]["center"]
hold = MARKS["hold"]
last = MARKS["closeup_last"]
assert hold == SPEC["frames"] == 288
assert MARKS["closeup_first"] == hold+1 and last-hold == 144
assert MARKS["string_attack"] == MARKS["home_center"]
for x,name in zip(SPEC["panes"]["edges"][1:-1], ["drawing_center","finish_center","home_center"]):
    assert abs(screen_x(MARKS[name],x)-.5) < 0.00002
assert 48000 % SPEC["fps"] == 0
assert (MARKS["chime"]-hold-1)*800 == 50400
print("48 kHz samples/channel", hold*800, "+", (last-hold)*800, "=", last*800)
values = []
for f in range(1,last+1):
    eye,axis,shift,lens,d = camera_at(f)
    uv = project_uv(f,hero)
    hit,direction = reflection_ray(f,*uv)
    assert math.dist(eye,hero) > SPEC["continuity"]["hero"]["radius"]
    assert abs(math.dist(hit,hero) - SPEC["continuity"]["hero"]["radius"]) < 1e-9
    assert math.dist(direction,tuple((x-y)/d for x,y in zip(eye,hero))) < 1e-8
    if f <= hold:
        assert math.dist(uv,project(f,hero)) < 1e-12
    else:
        assert d < values[-1][0] and lens >= values[-1][1]
        assert 0 < uv[0] < 1 and 0 < uv[1] < 1
    values.append((d,lens,eye,uv))
assert math.dist(values[-1][3],(.5,.5)) < 1e-12
for plane in SPEC["continuity"]["glass_y"]:
    inside = next(i for i,v in enumerate(values,1) if v[2][1] > plane)
    print("First camera centre beyond",plane,"at",inside)
for f in (207,235,250,279,288,289,320,336,340,348,352,360,372,384,408,432):
    d,lens,eye,uv=values[f-1]
    print("%3d   UV %.5f %.5f   depth %.4f m   lens %.2f mm" % (f,*uv,d,lens))
if "--json" in sys.argv:
    print(json.dumps([dict(frame=i,uv=v[3]) for i,v in enumerate(values,1) if i>=235]))
print("PASS coordinate and timing checks only")
