"""Optional camera move from the hold to the gold ornament. No Blender dependency."""
from math import dist, exp, log, pi, sin, sqrt

if __package__:
    from .contract import SPEC, pose
else:
    from contract import SPEC, pose

C = SPEC["continuity"]
MARKS = C["marks"]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def unit(v):
    length = sqrt(dot(v, v))
    if not length:
        raise ValueError("Zero length vector")
    return tuple(x / length for x in v)


def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


def diff(a, b):
    return tuple(x-y for x,y in zip(a,b))


def lerp(a, b, t):
    return tuple(x + (y-x)*t for x,y in zip(a,b))


def camera_at(frame):
    """Location, unit forward, horizontal shift, lens mm and focus distance."""
    if not 1 <= frame <= MARKS["closeup_last"]:
        raise ValueError("Frame outside the film")
    hold = MARKS["hold"]
    hero = C["hero"]["center"]
    lens = SPEC["camera"]["lens"]
    x,y,z,shift = pose(min(frame, hold))
    start = (x,y,z)
    if frame <= hold:
        return start, (0.,1.,0.), shift, lens, dist(start, hero)
    end = C["closeup"]["end_xyz"]
    t = (frame-hold) / (MARKS["closeup_last"]-hold)
    u = t*t*t*(10+t*(6*t-15))
    d0, d1 = dist(start, hero), dist(end, hero)
    p = (d0-d0*exp(log(d1/d0)*u))/(d0-d1)
    x,y,z = lerp(start, end, p)
    dx,dz = C["closeup"]["arc_xz"]
    bend = sin(pi*p)**2
    eye = (x+dx*bend, y, z+dz*bend)
    blend = 1-(1-u)**4
    forward = unit(lerp((0.,1.,0.), unit(diff(hero,eye)), blend))
    lens += (C["closeup"]["end_lens_mm"]-lens)*u
    return eye, forward, shift*(1-blend), lens, dist(eye,hero)


def project_uv(frame, point, aspect=16/9):
    """Image fraction from top left, before any CSS crop."""
    eye,forward,shift,lens,_ = camera_at(frame)
    right = unit(cross(forward, (0.,0.,1.)))
    up = cross(right,forward)
    delta = diff(point,eye)
    depth = dot(forward, delta)
    if depth <= 0:
        raise ValueError("Point behind camera")
    scale = lens/(SPEC["camera"]["sensor"]*depth)
    return (.5-shift+dot(right,delta)*scale, .5-dot(up,delta)*scale*aspect)


def reflection_ray(frame, u, v, aspect=16/9):
    """Geometric ray leaving a perfect sphere. Ignores visibility, glass and roughness."""
    eye,forward,shift,lens,_ = camera_at(frame)
    right = unit(cross(forward,(0.,0.,1.)))
    up = cross(right,forward)
    s = SPEC["camera"]["sensor"]/lens
    inc = unit(tuple(a+s*((u-.5+shift)*b+(.5-v)*c/aspect)
                     for a,b,c in zip(forward,right,up)))
    center = C["hero"]["center"]
    off = diff(eye,center)
    b = dot(inc,off)
    disc = b*b-dot(off,off)+C["hero"]["radius"]**2
    if disc < 0 or b >= 0:
        return None
    k = -b-sqrt(disc)
    if k <= 0:
        return None
    hit = tuple(a+k*d for a,d in zip(eye,inc))
    n = unit(diff(hit,center))
    return hit, tuple(d-2*dot(inc,n)*x for d,x in zip(inc,n))
