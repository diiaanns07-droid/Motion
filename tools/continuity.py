"""Audit projected geometry on the camera clock without loading external units."""
import math
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
from contract import SPEC, pose, car_origin, project, screen_x, spans

def crossing(fn):
    lo, hi = 1.0, float(SPEC["frames"])
    sign = fn(lo)
    assert sign * fn(hi) < 0
    for _ in range(52):
        mid = (lo + hi) / 2
        if fn(mid) * sign > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2

def audit():
    c = SPEC["continuity"]
    fmax = SPEC["frames"]
    frames = range(1, fmax + 1)
    edges = SPEC["panes"]["edges"][1:-1]
    cuts = [crossing(lambda f: screen_x(f, x) - 0.5) for x in edges]
    xmatch = crossing(lambda f: car_origin(f)[0] - pose(f)[0])
    near = min(frames, key=lambda f: math.dist(pose(f)[:3], car_origin(f)))
    print("Post crossings:", *(round(f, 3) for f in cuts))
    print("Car x alignment:", round(xmatch, 3), "| nearest sampled distance:", near)
    print("Samples per channel @48k:", fmax * 48000 // SPEC["fps"])
    assert all(abs(a - b) < 0.05 for a, b in zip(cuts, [81.245,144.5,207.755]))
    assert 190.5 < xmatch < 190.52 and near == 199
    assert c["sofa"]["x"][1] < c["tree"]["center"][0] - c["tree"]["radius"]
    assert c["table"]["center_xy"][1] + c["table"]["size_xy"][1] / 2 < c["sofa"]["y"][0]
    street = c["street"]
    delta = street["direction"] * street["speed_kmh"] / (3.6 * SPEC["fps"])
    for f in frames:
        for x in edges:
            assert math.isclose(screen_x(f,x), project(f,(x,0,1))[0], abs_tol=1e-10)
        if f > 1:
            assert abs(car_origin(f)[0] - car_origin(f-1)[0] - delta) < 1e-12
        assert all(math.isfinite(v) for v in project(f, car_origin(f), mirror=True))
        if f in (1,81,115,144,145,173,207,208,250,279,288):
            print("%3d" % f, "+".join(spans(f)), "car UV", tuple(round(t,3) for t in
                  project(f,car_origin(f),mirror=True)), "hero UV",
                  tuple(round(t,3) for t in project(f,c["hero"]["center"])))
    print("PASS camera, projection and handoff coordinates. No unit code or pixels tested.")

if __name__ == "__main__":
    audit()
