"""Shapes and places of the galaxies: ovals like petals, and conferences that have workshops in common.

In simple words. A workshop held with several conferences in different years is ONE circle that lies partly
inside every one of them (the owner's rule of 2026-12-21). One circle can do that only where these conferences
stand side by side, so conferences with common workshops are moved next to each other. They must not cover each
other: they meet in their common workshops and nowhere else (the owner's rule of 2026-12-22).
Three conferences that do not overlap at all can have at most two circles in common that lie in all three (the puzzle of
three houses and three wells: more than that cannot be drawn without crossings). NeurIPS, ICLR and ICML have four, and
some fifty workshops in twos. So conferences with many common workshops may overlap in a narrow belt along their border:
only common workshops lie there, no other workshop and none of the people (see `others` in spread, and squeeze_hosts
in build_combined.py). Such places come from a long search and are kept in data/petals.json.
Galaxies in the sky all have different shapes, and so have these: a galaxy is a smooth oval that is a little narrower
at one end, like an egg. Its shape follows its inner part, the biggest group of co-authors (see core_shape); one
with common workshops is as long and thin as they need (see petals), and lies like a petal of a flower.
Example: SC and HPDC lie side by side, their common workshops (WORKS, FTXS) in a row between them; ICS comes with its
end to one end of this row, where ROSS lies, held with all three.

How: every wish (no overlap, each workshop partly inside, ...) is a number that is 0 when the wish is fulfilled. The sum
of the squares is made as small as possible (L-BFGS), from many different starts, and the best result wins.
"""
import math
import random

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

SHUT = 0.4         # neighbours leave less than this share of the room its people need in the middle of a conference: see people_room
IN_MIN = 0.1       # with less than this share of its area inside one of its conferences a common workshop is reported
STEPS = 72         # an outline is given in this many directions ...
FINE = 180         # ... and that of a long thin galaxy in this many
FULL = 2.3         # a long narrow workshop: 2 = an ellipse, more = its ends are rounder
THIN = (0.55, 0.78)  # an oval is at least and at most this wide, compared with its length
EGG = 0.16         # ... and one end may be narrower by up to this share
PETAL = 0.5        # a conference with common workshops is about this wide, compared with its length ...
SLIM = 0.36        # ... and not thinner than this
BOW = 0.13         # a straight side of an outline is bent outwards by this share of its length
CURVE = 20         # an outline is made smooth by averaging it with itself turned by up to this many degrees
BULGE = 0.72       # the outline of a conference without common workshops comes in to at least this share of its radius ...
ROUND = 0.93       # ... and is a circle when it would come in to no less than this
SLIT = 110         # the gap between two conferences with a common workshop
AWAY = 900         # ... and between two others of the same group
GAP = 140          # empty space between two conferences without common workshops (besides the glow)
UNIT = 1000.0


def components(shared):
    """The groups of conferences linked by common workshops: [{conferences}, ...]."""
    out = []
    for hs in shared.values():
        new = set(hs)
        for g in [g for g in out if g & new]:
            new |= g
            out.remove(g)
        out.append(new)
    return sorted(out, key=lambda g: sorted(g))


def pairs_of(shared):
    """The pairs of conferences that have a workshop in common."""
    return {frozenset((a, b)) for hs in shared.values() for a in hs for b in hs if a != b}


def core_shape(pts):
    """The shape of a galaxy from its inner part `pts` [(x, y)] (its biggest group of co-authors): [the direction of its
    length in degrees, its width compared with its length, how much narrower one end is]. Example: a group twice as
    long as wide gives an oval lying the same way."""
    P = np.array(sorted(pts), dtype=float)
    if len(P) < 3:
        P = np.array([[0.0, 0.0], [1.0, 0.0], [0.3, 0.4]])
    P = P - P.mean(0)
    P = P[np.hypot(P[:, 0], P[:, 1]) <= np.quantile(np.hypot(P[:, 0], P[:, 1]), 0.9) + 1e-9]      # (without the far ends)
    P = P - P.mean(0)
    xx, yy, xy = (P[:, 0] ** 2).mean(), (P[:, 1] ** 2).mean(), (P[:, 0] * P[:, 1]).mean()
    a = 0.5 * math.atan2(2 * xy, xx - yy)
    big, small = (xx + yy) / 2 + math.hypot((xx - yy) / 2, xy), (xx + yy) / 2 - math.hypot((xx - yy) / 2, xy)
    wide = min(THIN[1], max(THIN[0], (max(small, 0) / max(big, 1e-9)) ** 0.8))
    along = P @ np.array([math.cos(a), math.sin(a)])
    lean = float((along ** 3).mean() / max(big, 1e-9) ** 1.5)          # one long tail: that end is the narrow one
    if lean < 0:
        a += math.pi
    return [round(math.degrees(a) % 360, 1), round(float(wide), 3), round(min(EGG, 0.05 + 0.2 * abs(lean)), 3)]


def free_shape(pts):
    """The outline of a new conference without common workshops (the owner's rule of 2026-12-22: the map looks best when
    some galaxies are round, some oval, some roundish with several bulges). It follows the people of its biggest group
    `pts` [(x, y)]: how far they reach in each direction, made smooth. A group that reaches equally far everywhere
    gives a circle, a long one an oval, one with several lumps a round shape with several bulges.
    Returns how far it reaches in STEPS even directions, 1 = the furthest."""
    P = np.array(sorted(pts), dtype=float)
    if len(P) < 50:                         # too few people to see a shape
        return [1.0] * STEPS
    P = P - np.median(P, 0)
    d, a = np.hypot(P[:, 0], P[:, 1]), np.arctan2(P[:, 1], P[:, 0])
    t = 2 * math.pi * np.arange(STEPS) / STEPS
    far = np.empty(STEPS)
    for k in range(STEPS):                  # the people within 20 degrees of this direction; without the far ends
        near = np.abs((a - t[k] + math.pi) % (2 * math.pi) - math.pi) < math.radians(20)
        far[k] = np.quantile(d[near], 0.85) if near.sum() > 4 else np.nan
    far = np.where(np.isnan(far), np.nanmedian(far), far)
    wave = np.fft.rfft(far)
    wave[1] = 0                             # (only a shift)
    wave[5:] = 0                            # up to four bulges, no small dents
    far = np.fft.irfft(wave, STEPS)
    far = far / far.max()
    if far.min() > ROUND:
        return [1.0] * STEPS
    deep = min(2 * (1 - far.min()), 1 - BULGE)      # drawn twice as deep, to be seen from afar, but not too deep
    return [round(float(1 - (1 - v) * deep / (1 - far.min())), 3) for v in far]


def oval(core, steps=STEPS):
    """The outline of an egg `core` (see core_shape): how far it reaches in `steps` even directions, 1 = the furthest."""
    a, wide, egg = math.radians(core[0]), core[1], core[2]
    t = 2 * math.pi * np.arange(720) / 720
    x, y = np.cos(t), wide * np.sin(t) * (1 - egg * np.cos(t))          # narrower towards +x
    return around(np.stack([x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)], 1), steps=steps)


def outline(core):
    """The outline of a conference with common workshops. One with a sharp end (see `overlap`) needs twice as many
    directions: with few of them the sharp end is cut off, and a workshop that lies there would be outside.
    Example: HVU and MAR, held with NeurIPS and CVPR, lie at the sharp end of NeurIPS."""
    return oval(core, FINE if core[2] < 0.3 else 2 * FINE)


def long_oval(turn, wide):
    """The outline of a common workshop that is long and narrow (`thin` in galaxies.json, see `chain`): turned by `turn`
    degrees, `wide` times as wide as long, with round ends (an oval whose sides are a little fuller than those of an ellipse).
    Example: TTU was held with CVPR, ICLR and ICML, and 468 people came. A round galaxy that reaches all three was as large
    as a conference with 30 000 people; an oval 5 000 long and 1 200 wide reaches them too."""
    a, t = math.radians(turn), 2 * math.pi * np.arange(1440) / 1440
    x, y = (np.sign(f(t)) * np.abs(f(t)) ** (2 / FULL) for f in (np.cos, np.sin))
    y = wide * y
    return around(np.stack([x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)], 1), steps=2 * FINE)


def chain(x, y, r, turn=0.0, wide=None):
    """The circles [(x, y, r)] that cover a workshop galaxy, for the question "is there room next to it?": one circle, or, for a
    long narrow one (see long_oval), a row of small ones along its length."""
    if not wide:
        return [(x, y, r)]
    out, a = [], math.radians(turn)
    for k in range(-7, 8):
        u = (1 - wide * wide) * k / 7
        q = wide * math.sqrt(max(wide * wide, 1 - u * u / (1 - wide * wide)))
        out.append((x + r * u * math.cos(a), y + r * u * math.sin(a), 1.05 * r * q))
    return out


def body(g):
    """The same for a workshop of galaxies.json."""
    return chain(g["x"], g["y"], g["r"], g["turn"], g["thin"][1]) if "thin" in g else [(g["x"], g["y"], g["r"])]


def around(P, bow=0.0, steps=STEPS):
    """How far the smallest shape without dents around the points P reaches in `steps` even directions from (0, 0).
    `bow`: its long straight sides are bent outwards, like the sides of a drop, by this share of their length."""
    P = P[ConvexHull(P).vertices]
    if bow:
        Q = np.roll(P, -1, 0)
        d = Q - P
        out = np.stack([d[:, 1], -d[:, 0]], 1)[np.hypot(d[:, 0], d[:, 1]) > 0.2]          # (the hull runs anticlockwise)
        P0, d = P[np.hypot(d[:, 0], d[:, 1]) > 0.2], d[np.hypot(d[:, 0], d[:, 1]) > 0.2]
        P = np.concatenate([P] + [P0 + k * d + 4 * k * (1 - k) * bow * out for k in np.arange(1, 16) / 16])
        P = P / np.maximum(1.0, np.hypot(P[:, 0], P[:, 1]))[:, None]                      # (not out of the full circle)
        P = P[ConvexHull(P).vertices]
    Q = np.roll(P, -1, 0)
    t = 2 * math.pi * np.arange(steps) / steps
    # every side of the hull is a straight line n * p = c; the outline is the nearest of them in each direction
    n = np.stack([Q[:, 1] - P[:, 1], P[:, 0] - Q[:, 0]], 1)
    c = (n * P).sum(1)
    d = np.cos(t)[:, None] * n[:, 0] + np.sin(t)[:, None] * n[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        far = np.where(d > 1e-12, c / d, np.inf).min(1)
    return np.minimum(1.0, far)


def curved(P):
    """The shape without dents around the points P, made smooth: the average of the shape and of its copies turned by
    -CURVE ... +CURVE degrees around (0, 0). Straight sides become arcs and corners become round."""
    a = 2 * math.pi * np.arange(360) / 360
    reach = (np.cos(a)[:, None] * P[:, 0] + np.sin(a)[:, None] * P[:, 1]).max(1)             # how far it reaches in 360 directions
    for _ in range(2):                                                                        # (two short averages: no corner is left)
        reach = np.mean([np.roll(reach, k) for k in range(-CURVE // 2, CURVE // 2 + 1)], 0)
    slope = (np.roll(reach, -1) - np.roll(reach, 1)) * 360 / (4 * math.pi)
    return np.stack([reach * np.cos(a) - slope * np.sin(a), reach * np.sin(a) + slope * np.cos(a)], 1)


def stretched(core, g, shops, free=None):
    """The outline of the galaxy g with the inner part `core` (or with the outline `free`, see free_shape), reaching its full radius towards each workshop of
    `shops`: like a drop, never with a dent. Returns (the outline, the direction in degrees)."""
    far, tips = oval(core) if free is None else np.array(free, dtype=float), []
    for w in shops:
        dx, dy = w["x"] - g["x"], w["y"] - g["y"]
        a, half = math.atan2(dy, dx), math.asin(min(1.0, w["r"] / max(math.hypot(dx, dy), 1e-9))) + 0.03
        tips += [(math.cos(a + k * half / 4), math.sin(a + k * half / 4)) for k in range(-4, 5)]
    if tips:
        t = 2 * math.pi * np.arange(STEPS) / STEPS
        ring = lambda: np.stack([far * np.cos(t), far * np.sin(t)], 1)                       # noqa: E731
        far = around(np.concatenate([ring(), np.array(tips)]), BOW)
        far = around(np.concatenate([curved(ring()), np.array(tips)]))
    return [round(float(v), 3) for v in far], round(core[0], 1)


def edge(g, ux, uy):
    """How far the galaxy g reaches from its centre in the direction (ux, uy) of length 1: its radius "r", less where
    its "shape" says so (see oval, stretched)."""
    r = g["r"]
    if g.get("shape"):
        n = len(g["shape"])
        k = (math.atan2(uy, ux) / (2 * math.pi) % 1) * n
        i, f = int(k) % n, k - int(k)
        r *= g["shape"][i] * (1 - f) + g["shape"][(i + 1) % n] * f
    return r


def holds(g, x, y, r=0.0):
    """Does the point (x, y), or the whole circle of radius r around it, lie inside the galaxy g?"""
    dx, dy = x - g["x"], y - g["y"]
    if r:
        if math.hypot(dx, dy) + r > g["r"]:
            return False
        if not g.get("shape"):
            return True
        return all(holds(g, x + r * math.cos(k * math.pi / 12), y + r * math.sin(k * math.pi / 12)) for k in range(24))
    d = math.hypot(dx, dy)
    return d < 1e-9 or d <= edge(g, dx / d, dy / d)


def part_inside(g, w):
    """The share of the area of the workshop w that lies inside the galaxy g (counted on 300 even points)."""
    n = 300
    pts = [(w["r"] * math.sqrt((k + 0.5) / n), k * 2.399963) for k in range(n)]
    pts = [(d * math.cos(a), d * math.sin(a)) for d, a in pts]
    if "thin" in w:             # (a long narrow one: the circle is pressed together across its length, then turned)
        c, s, q = math.cos(math.radians(w["turn"])), math.sin(math.radians(w["turn"])), w["thin"][1]
        pts = [(u * c - q * v * s, u * s + q * v * c) for u, v in pts]
    return sum(holds(g, w["x"] + u, w["y"] + v) for u, v in pts) / n


def beyond(px, py, x, y, c, s, a, b, egg):
    """How far the points (px, py) lie outside the egg (centre x, y; its length lies along (c, s); half its length a,
    half its width b): about the distance to its edge, below 0 inside. Works on whole arrays."""
    dx, dy = px - x, py - y
    u = (dx * c + dy * s) / a
    side = b * (1 - egg * np.clip(u, -1.6, 1.6))
    v = (dy * c - dx * s) / side
    f = np.sqrt(u * u + v * v) + 1e-9
    return (f - 1) * f / np.sqrt((u / a) ** 2 + (v / side) ** 2 + 1e-18)


def off_edge(g, px, py):
    """The same for a galaxy g with the egg "core" = [direction in degrees, width / length, egg]."""
    t = math.radians(g["core"][0])
    return beyond(px, py, g["x"], g["y"], math.cos(t), math.sin(t), g["r"], g["r"] * g["core"][1], g["core"][2])


def least(cost, z, rounds):
    """The minimum of `cost` near z; cost takes many z at once, so that the slope is measured by small steps."""
    n, h = len(z), 1e-5
    steps = np.concatenate([np.eye(n), -np.eye(n)]) * h

    def both(z):
        v = cost(np.concatenate([z[None], z + steps]))
        return v[0], (v[1:n + 1] - v[n + 1:]) / (2 * h)
    return minimize(both, z, jac=True, method="L-BFGS-B", options={"maxiter": rounds, "maxfun": 2 * rounds})


def petals(area, shops, shared, egg=0.1, starts=60, begin=None):
    """Places and shapes for one group of conferences with common workshops (see components), like petals of a flower.

    area: conference -> the root of (half its length x half its width): its size, which is kept while the shape
    changes; shops: common workshop -> its radius; shared: workshop -> its conferences.
    begin: ({conference: galaxy}, {workshop: (x, y)}) to start from instead of `starts` random places.
    Returns ({conference: {"x", "y", "r", "core"}}, {workshop: (x, y)})."""
    H, W = sorted(area), sorted(shops)
    nh, nw = len(H), len(W)
    R, r = np.array([area[h] for h in H]) / UNIT, np.array([shops[w] for w in W]) / UNIT
    own = np.array([[h in shared[w] for h in H] for w in W])
    k0, k1 = -0.5 * math.log(PETAL), -0.5 * math.log(SLIM)
    duo = [(i, j) for i in range(nh) for j in range(nh) if i != j]
    A, B = np.array([d[0] for d in duo]), np.array([d[1] for d in duo])
    gap = np.array([SLIT if (own[:, i] & own[:, j]).any() else AWAY for i, j in duo]) / UNIT
    two = [(i, j) for i in range(nw) for j in range(i)]
    P, Q = np.array([d[0] for d in two], int), np.array([d[1] for d in two], int)
    t = 2 * math.pi * np.arange(72) / 72
    ct, st = np.cos(t), np.sin(t) * (1 - egg * np.cos(t))

    def cost(z, hard=1.0, every=1):
        Z, S = z[:, :4 * nh].reshape(-1, nh, 4), z[:, 4 * nh:].reshape(-1, nw, 2)
        x, y, c, s = Z[..., 0], Z[..., 1], np.cos(Z[..., 2]), np.sin(Z[..., 2])
        long = np.clip(Z[..., 3], -1, 1.5)
        a, b = R * np.exp(long), R * np.exp(-long)
        # no conference covers another one: 72 points of the edge of each stay outside every other
        ex, ey = a[..., None] * ct[::every], b[..., None] * st[::every]
        X, Y = x[..., None] + ex * c[..., None] - ey * s[..., None], y[..., None] + ex * s[..., None] + ey * c[..., None]
        at = lambda v: v[:, B, None]                                                                 # noqa: E731
        d = beyond(X[:, A], Y[:, A], at(x), at(y), at(c), at(s), at(a), at(b), egg)
        e = hard * (np.maximum(0, gap[None, :, None] - d) ** 2).sum((1, 2))
        # the middle of a common workshop lies near the edge of each of its conferences, and it stays out of the others
        at = lambda v: v[:, None]                                                                    # noqa: E731
        d = beyond(S[:, :, None, 0], S[:, :, None, 1], at(x), at(y), at(c), at(s), at(a), at(b), egg)
        rr = r[None, :, None]
        miss = np.maximum(0, d - 0.3 * rr) ** 2 + 8 * np.maximum(0, d - 0.4 * rr) ** 2 + np.maximum(0, -d - 0.35 * rr) ** 2
        e += 12 * (miss * own).sum((1, 2)) + 6 * (np.maximum(0, rr + 0.25 - d) ** 2 * ~own).sum((1, 2))
        if two:
            e += 12 * hard * (np.maximum(0, r[P] + r[Q] + 0.1 - np.hypot(S[:, P, 0] - S[:, Q, 0], S[:, P, 1] - S[:, Q, 1])) ** 2).sum(1)
        # not thinner than needed, and close together
        k = Z[..., 3]
        e += ((0.25 * (k - k0) ** 2 + 20 * np.maximum(0, k - k1) ** 2 + 20 * np.maximum(0, -k) ** 2) * R ** 2).sum(1)
        return e + 0.002 * ((x - x.mean(1, keepdims=True)) ** 2 + (y - y.mean(1, keepdims=True)) ** 2).sum(1)

    def start(seed):
        rng, z = random.Random(seed), np.zeros(4 * nh + 2 * nw)
        for i in range(nh):
            z[4 * i:4 * i + 4] = [rng.gauss(0, 1.6 * R.max()), rng.gauss(0, 1.6 * R.max()), rng.uniform(0, 2 * math.pi), k0]
        for w in range(nw):
            m = np.mean([z[4 * i:4 * i + 2] for i in range(nh) if own[w, i]], 0)
            z[4 * nh + 2 * w:4 * nh + 2 * w + 2] = m + [rng.gauss(0, 0.8), rng.gauss(0, 0.8)]
        return z
    if begin:
        tops, seats = begin
        best = [np.array([v for h in H for v in (tops[h]["x"] / UNIT, tops[h]["y"] / UNIT, math.radians(tops[h]["core"][0]),
                                                 -0.5 * math.log(tops[h]["core"][1]))] + [v / UNIT for w in W for v in seats[w]])]
    else:
        # (first roughly, with every fourth point; then the best ones better)
        tried = sorted((least(lambda z: cost(z, 1.0, 4), start(s), 200) for s in range(starts)), key=lambda m: m.fun)
        best = [m.x for m in tried[:4]]
    z = min((least(cost, z, 300) for z in best), key=lambda m: m.fun).x
    z = least(lambda z: cost(z, 40.0), z, 600).x
    out = {}
    for i, h in enumerate(H):           # (plain Python numbers: numpy rounds a little differently)
        x, y, turn, k = (float(v) for v in z[4 * i:4 * i + 4])
        out[h] = {"x": round(x * UNIT, 1), "y": round(y * UNIT, 1), "r": round(float(R[i]) * math.exp(k) * UNIT, 1),
                  "core": [round(math.degrees(turn) % 360, 1), round(math.exp(-2 * k), 3), egg]}
    S = z[4 * nh:].reshape(nw, 2) * UNIT
    return out, {w: (round(float(S[i, 0]), 1), round(float(S[i, 1]), 1)) for i, w in enumerate(W)}


def overlap(g, o, steps=FINE):
    """The points (x, y) of the edge of the galaxy o that lie inside the galaxy g (both eggs, see off_edge)."""
    t, turn = 2 * math.pi * np.arange(steps) / steps, math.radians(o["core"][0])
    u, v = np.cos(t), o["core"][1] * np.sin(t) * (1 - o["core"][2] * np.cos(t))
    x = o["x"] + o["r"] * (u * math.cos(turn) - v * math.sin(turn))
    y = o["y"] + o["r"] * (u * math.sin(turn) + v * math.cos(turn))
    inside = off_edge(g, x, y) < 0
    return list(zip(x[inside].tolist(), y[inside].tolist()))


def people_room(g, need, taken, others):
    """Where the people of the conference g live when its neighbours cover much of its middle: the biggest oval inside g that
    keeps out of the conferences `others` overlapping it and of the circles `taken` [(x, y, r)] (common workshops).
    need: the area its people want; the oval gets no bigger than that. None when the middle of g is free enough: then the
    people live there, as in all other conferences.
    Example: IJCAI has common workshops with all its eight neighbours, so NeurIPS and CVPR reach far over it. An oval in the
    exact middle of IJCAI had room for one seventh of its people; the free part lies a little aside.
    Returns [along, across, turn, length, width / length]: the place of its centre and its turn as seen from g (in units of
    its size, along and across g), so that it moves and turns together with g."""
    turn, wide = math.radians(g["core"][0]), g["core"][1]
    near = 1.0
    for o in others:
        for x, y in overlap(g, o):
            u, v = x - g["x"], y - g["y"]
            d = math.hypot(u, v) or 1.0
            near = min(near, d / edge({**g, "shape": oval(g["core"]).tolist()}, u / d, v / d))
    if math.pi * g["r"] ** 2 * wide * near ** 2 > SHUT * need:
        return None
    t = np.arange(48) * math.pi / 24
    ring = np.stack([np.cos(t), np.sin(t)])
    gap = 0.01 * g["r"]
    at = lambda u, v: (g["x"] + g["r"] * (u * math.cos(turn) - v * math.sin(turn)),                     # noqa: E731
                       g["y"] + g["r"] * (u * math.sin(turn) + v * math.cos(turn)))

    def free(x, y):
        room = np.minimum(-off_edge(g, x, y), np.min([off_edge(o, x, y) for o in others], 0))
        for a, b, r in taken:
            room = np.minimum(room, np.hypot(x - a, y - b) - r)
        return room > gap

    def longest(u, v, q, w):
        """The biggest length of an oval at (u, v), turned by q degrees, of the form w, that stays free (in steps of 1/100)."""
        a, b = ring[0], w * ring[1]
        c, d = math.cos(math.radians(q)), math.sin(math.radians(q))
        size = np.arange(1, 101)[:, None] / 100
        ok = free(*at(u + size * (a * c - b * d), v + size * (a * d + b * c))).all(1)
        return (100 if ok.all() else int(np.argmin(ok))) / 100
    best, most = (0.0,), math.sqrt(need / (math.pi * g["r"] ** 2))
    us, vs = np.meshgrid(np.arange(-0.9, 0.91, 0.05), np.arange(-0.9, 0.91, 0.1) * wide)
    inner = free(*at(us, vs))
    for u, v in zip(us[inner].tolist(), vs[inner].tolist()):
        for q in range(0, 180, 15):
            for w in (0.3, 0.45, 0.65, 0.9):
                n = min(longest(u, v, q, w), most / math.sqrt(w))
                best = max(best, (n * n * w, u, v, q, w, n))
    if len(best) == 1:
        return None
    for step in (0.02, 0.01, 0.005):                    # and a little better round the best one
        _, u, v, q, w, _ = best
        for du in (-step, 0, step):
            for dv in (-step, 0, step):
                for dq in (-200 * step, 0, 200 * step):
                    for dw in (-5 * step, 0, 5 * step):
                        if 0.2 <= w + dw <= 1:
                            n = min(longest(u + du, v + dv, q + dq, w + dw), most / math.sqrt(w + dw))
                            best = max(best, (n * n * (w + dw), u + du, v + dv, q + dq, w + dw, n))
    _, u, v, q, w, n = best
    return [round(float(u), 4), round(float(v), 4), round(q % 180, 1), round(float(n), 4), round(float(w), 3)]


def live_in(g):
    """The oval in the middle of the galaxy g where its own people live, as a galaxy of its own (see people_room);
    g itself (the same form, smaller, is used then) when it has no such place."""
    if not g.get("room"):
        return g
    u, v, q, n, w = g["room"]
    turn = math.radians(g["core"][0])
    core = [round((g["core"][0] + q) % 360, 1), w, 0.0]
    return {"x": g["x"] + g["r"] * (u * math.cos(turn) - v * math.sin(turn)), "y": g["y"] + g["r"] * (u * math.sin(turn) + v * math.cos(turn)),
            "r": g["r"] * n, "core": core, "shape": oval(core).tolist()}


def spread(g, sizes, taken, middle, tries=4, begin=None, others=()):
    """Places for the workshops inside the galaxy g (an egg, see off_edge), spread evenly over the ring between its edge
    and its middle, the same egg `middle` times as big, which belongs to its own people.
    sizes: workshop -> radius; taken: [(x, y, r)] circles that are there already.
    They push each other away until the smallest gap between them is as big as it can be: 50, 80, 120, ...
    begin: the places of the last build {workshop: (x, y)}: then a new workshop starts in the emptiest spot of the ring,
    the old ones only make room for it, and nothing is spread anew (the reader finds them where they were).
    others: the conferences that overlap g in a belt of common workshops: the workshops of g stay out of them.
    Returns {workshop: (x, y)}, or None when they do not fit."""
    W = sorted(sizes, key=lambda w: (-sizes[w], w))
    n = len(W)
    if not n:
        return {}
    r = np.array([sizes[w] for w in W]) / UNIT
    T = np.array([[(x - g["x"]) / UNIT, (y - g["y"]) / UNIT, q / UNIT] for x, y, q in taken] or [[1e3, 1e3, 0.0]])
    here = {**g, "x": 0.0, "y": 0.0, "r": g["r"] / UNIT}
    core = {**here, "r": here["r"] * middle}
    if g.get("room"):           # its people live a little aside (see people_room)
        core = live_in(here)
        core["r"] *= middle
    away = [{**o, "x": (o["x"] - g["x"]) / UNIT, "y": (o["y"] - g["y"]) / UNIT, "r": o["r"] / UNIT} for o in others]
    I, J = np.triu_indices(n, 1)

    def cost(z, pad):
        """The sum of the squares of all overlaps, and its slope."""
        X = z.reshape(n, 2)
        G = np.zeros((n, 2))
        D = X[I] - X[J]
        d = np.hypot(D[:, 0], D[:, 1]) + 1e-9
        m = np.maximum(0, r[I] + r[J] + pad - d)
        push = (-2 * m / d)[:, None] * D
        np.add.at(G, I, push)
        np.add.at(G, J, -push)
        D = X[:, None] - T[None, :, :2]
        dt = np.hypot(D[..., 0], D[..., 1]) + 1e-9
        mt = np.maximum(0, r[:, None] + T[:, 2] + pad - dt)
        G += ((-2 * mt / dt)[..., None] * D).sum(1)
        e = (m ** 2).sum() + (mt ** 2).sum()
        for egg, sign, room in [(here, 1, r + min(pad, 0.09)), (core, -1, r + pad)] + [(o, -1, r + min(pad, 0.09)) for o in away]:
            f = lambda x, y: np.maximum(0, room + sign * off_edge(egg, x, y))                       # noqa: E731,B023
            q = f(X[:, 0], X[:, 1])
            e += (q ** 2).sum()
            for k, (hx, hy) in enumerate(((1e-5, 0), (0, 1e-5))):
                G[:, k] += 2 * q * (f(X[:, 0] + hx, X[:, 1] + hy) - f(X[:, 0] - hx, X[:, 1] - hy)) / 2e-5
        return e, G.ravel()

    def settle(z, pad):
        m = minimize(cost, z, args=(pad,), jac=True, method="L-BFGS-B", options={"maxiter": 600, "maxfun": 900})
        return m.x, m.fun < 1e-6
    turn, wide = math.radians(g["core"][0]), g["core"][1]
    found = None
    if begin:
        at = {i: ((begin[w][0] - g["x"]) / UNIT, (begin[w][1] - g["y"]) / UNIT) for i, w in enumerate(W) if w in begin}
        grid = [(x, y) for x in np.arange(-here["r"], here["r"], 0.1) for y in np.arange(-here["r"], here["r"], 0.1)]
        for i in range(n):
            if i not in at:
                busy = [(*at[k], r[k]) for k in sorted(at)] + [tuple(t) for t in T]
                room = lambda x, y: min([math.hypot(x - a, y - b) - q for a, b, q in busy]              # noqa: E731,B023
                                        + [-float(off_edge(here, x, y))] + [float(off_edge(o, x, y)) for o in [core] + away])
                at[i] = max(grid, key=lambda xy: (room(*xy), xy))
        z, ok = settle(np.array([v for i in range(n) for v in at[i]]), 0.05)
        if not ok:
            return None
        X = z.reshape(n, 2) * UNIT
        return {w: (round(float(X[i, 0]) + g["x"], 1), round(float(X[i, 1]) + g["y"], 1)) for i, w in enumerate(W)}
    for seed in range(tries):
        rng = random.Random(seed)
        # the start: evenly round the ring (the golden angle, so that big ones do not stand together)
        z = []
        for i in range(n):
            a, f = 2.399963 * i + seed, here["r"] * (middle + (1 - middle) * rng.uniform(0.25, 0.75))
            u, v = f * math.cos(a), f * wide * math.sin(a)
            z += [u * math.cos(turn) - v * math.sin(turn), u * math.sin(turn) + v * math.cos(turn)]
        if others:
            # a belt cuts the ring in parts, and a workshop that starts in the belt or in a part that is full cannot get
            # out: so the big ones first, each in the emptiest spot
            X = np.arange(-here["r"], here["r"], here["r"] / 60)
            X = np.stack(np.meshgrid(X, X), 2).reshape(-1, 2)
            room = np.minimum(-off_edge(here, X[:, 0], X[:, 1]), np.min([off_edge(o, X[:, 0], X[:, 1]) for o in [core] + away], 0))
            room = np.minimum(room, np.min(np.hypot(X[:, None, 0] - T[:, 0], X[:, None, 1] - T[:, 1]) - T[:, 2], 1))
            X, room = X[room > 0], room[room > 0]
            z = []
            for i in range(n):
                k = int(np.argmax(np.minimum(room, 2.5 * r[i]) * np.array([rng.uniform(0.8, 1) for _ in room])))
                z += X[k].tolist()
                room = np.minimum(room, np.hypot(X[:, 0] - X[k, 0], X[:, 1] - X[k, 1]) - r[i])
        z, ok = settle(np.array(z), 0.05)
        if ok:
            found = z
            break
    if found is None:
        return None
    best = 0.05
    for pad in (0.08, 0.12, 0.17, 0.23, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.3):
        z, ok = settle(found, pad)
        if not ok:
            break
        found = z
        best = pad
    # still more even: they push each other from further away, then the smallest gap is made good again
    for wide_pad in (2.0, 3.0, 2.0):
        z, ok = settle(settle(found, wide_pad * best)[0], best)
        if ok:
            found = z
    X = found.reshape(n, 2) * UNIT
    return {w: (round(float(X[i, 0]) + g["x"], 1), round(float(X[i, 1]) + g["y"], 1)) for i, w in enumerate(W)}


def arrange(bodies, frame=1.6, starts=40):
    """New places for whole groups of galaxies on the map: a group moves and turns as one piece, a galaxy of its own only
    moves. No two come closer than their circles allow, everything moves as little as it can (big ones less), and
    the map stays about as wide as a screen (16 : 10).
    bodies: name -> {"discs": [(x, y, r), ...], "turns": may it turn, "hold": how much it wants to stay}; the bodies
    with "new" have changed: when there is a place for them without moving anything else, only they move. Example:
    CVPR grew when its 312 workshops came, and moved away from the others; they stayed where they were.
    A body with "far" looks for its place on the whole map, not only near where it is now (a group with a new conference).
    Returns {name: (centre x, centre y, dx, dy, turn in radians)}: turn around the centre, then move by (dx, dy)."""
    names = sorted(bodies)
    n = len(names)
    mid = {b: np.average([d[:2] for d in bodies[b]["discs"]], axis=0, weights=[d[2] ** 2 for d in bodies[b]["discs"]]) for b in names}
    D = np.array([[*(np.array(d[:2]) - mid[b]) / UNIT, d[2] / UNIT, i] for i, b in enumerate(names) for d in bodies[b]["discs"]])
    own = D[:, 3].astype(int)
    M = np.array([mid[b] for b in names]) / UNIT
    turns, hold = np.array([bool(bodies[b]["turns"]) for b in names]), np.array([bodies[b]["hold"] for b in names])
    I, J = np.triu_indices(len(D), 1)
    keep = own[I] != own[J]
    I, J = I[keep], J[keep]

    new = np.array([bool(bodies[b].get("new")) for b in names])
    # how far from its place a body starts to look for a better one
    reach = [float(max(np.ptp(M[:, 0]), np.ptp(M[:, 1]))) / 2 if bodies[b].get("far") else 3 for b in names]

    def cost(z, I=I, J=J):
        Z = z.reshape(-1, n, 3)
        a = (Z[..., 2] * turns)[:, own]
        X = (M + Z[..., :2])[:, own, 0] + D[:, 0] * np.cos(a) - D[:, 1] * np.sin(a)
        Y = (M + Z[..., :2])[:, own, 1] + D[:, 0] * np.sin(a) + D[:, 1] * np.cos(a)
        e = (np.maximum(0, D[I, 2] + D[J, 2] - np.hypot(X[:, I] - X[:, J], Y[:, I] - Y[:, J])) ** 2).sum(1)
        e += (hold * (Z[..., 0] ** 2 + Z[..., 1] ** 2)).sum(1)
        w = (X + D[:, 2]).max(1) - (X - D[:, 2]).min(1)
        h = (Y + D[:, 2]).max(1) - (Y - D[:, 2]).min(1)
        return e + 0.12 * np.maximum(w / frame, h) + 0.02 * (w / frame + h)

    def start(seed):
        rng, z = random.Random(seed), np.zeros((n, 3))
        for i in range(n):
            if seed:
                z[i] = [rng.gauss(0, reach[i]), rng.gauss(0, reach[i]), rng.uniform(-math.pi, math.pi) if turns[i] else 0.0]
        return z.ravel()
    z = None
    if new.any() and not new.all():
        # (only the numbers of the bodies that move, and only the pairs of circles whose distance can change: with NeurIPS,
        # ICLR, CVPR and their workshops the search took more than ten minutes, now less than one)
        some = np.repeat(new, 3)
        touched = new[own[I]] | new[own[J]]

        def part(y):
            y = np.atleast_2d(y)
            z = np.zeros((len(y), 3 * n))
            z[:, some] = y
            return cost(z, I[touched], J[touched])
        best = min((least(part, start(s)[some], 150) for s in range(starts)), key=lambda m: m.fun)
        z = np.zeros(3 * n)
        z[some] = least(part, best.x, 1500).x
        z = z.reshape(n, 3)
        a = (z[:, 2] * turns)[own]
        X = (M + z[:, :2])[own, 0] + D[:, 0] * np.cos(a) - D[:, 1] * np.sin(a)
        Y = (M + z[:, :2])[own, 1] + D[:, 0] * np.sin(a) + D[:, 1] * np.cos(a)
        moved = new[own[I]] | new[own[J]]
        if (D[I, 2] + D[J, 2] - np.hypot(X[I] - X[J], Y[I] - Y[J]))[moved].max(initial=0) > 0.15:
            z = None                                                        # no room: everything makes room, as below
    if z is None:
        best = min((least(cost, start(s), 150) for s in range(starts)), key=lambda m: m.fun)
        z = least(cost, best.x, 1500).x.reshape(n, 3)
    return {b: tuple(float(v) for v in (*mid[b], z[i, 0] * UNIT, z[i, 1] * UNIT, z[i, 2] * turns[i])) for i, b in enumerate(names)}


# ---------------------------------------------------------------- the size of a galaxy follows the number of its people
PERSON = 13000     # room on the map (area) for one person of a conference; people of its workshops count too, everyone once
PLAIN = 0.68       # the outline of a conference without a ring of workshops has about this share of the full circle
AIR = 5000         # empty space between conferences without common workshops: they stand loosely, not in one heap (the
                   # owner's wish of 2026-12-28); for all of them see even_sizes, for a new one free_spot in build_combined.py
ENOUGH = 1.05      # a galaxy that would grow by less than this stays as it is
GROW = 200         # they get larger in this many small steps


def fair_size(n):
    """The size (root of half the length x half the width) of a conference with n people. Example: ISCAS with 50 232
    people gets 14 418; SAC with 20 339 people, 2.5 times fewer, gets 2.5 times less area: 9174."""
    return math.sqrt(PERSON * n / math.pi)


def outline_area(g):
    """The area inside the outline of a galaxy of galaxies.json."""
    s = np.array(g["shape"])
    return float(0.5 * (s * np.roll(s, -1)).sum() * math.sin(2 * math.pi / len(s)) * g["r"] ** 2)


def even_sizes(saved, visitors):
    """Make the galaxies that are drawn too small for their people larger (the owner's wish of 2026-12-27: sizes in
    proportion to the number of people), and push the others apart until all have AIR around them. Run with
    `python3 tools/build_combined.py --sizes`; later builds keep the result, and a new conference gets its fair size at once.
    Run it again when conferences with common workshops got new places: only those too close to each other move.

    In simple words: conferences that belong together (common workshops, a common event) and all their workshops are one
    piece. A piece with too little room for its people is enlarged like a photograph: everything in it keeps its
    place inside the picture. Nothing gets smaller. Then pieces that would cover each other are pushed apart, both by the
    same way; the biggest piece stays where it is.
    `saved`: galaxies.json; `visitors`: {conference: number of its people with those of its workshops}.
    Returns `saved` with the new places and sizes."""
    gal = {g["c"]: g for g in saved["galaxies"]}
    lies_in = {c: [g[k] for k in ("in", "in2") if k in g] + g.get("ins", []) for c, g in gal.items()}
    tops = [c for c in sorted(gal) if not lies_in[c]]
    groups = components({c: hs for c, hs in lies_in.items() if hs} | {("one", c): [c] for c in tops})
    pieces, t = [], 2 * math.pi * np.arange(STEPS) / STEPS
    for group in groups:
        tops_in = [c for c in sorted(group) if not lies_in[c]]
        shops = [c for c in sorted(gal) if lies_in[c] and lies_in[c][0] in group]
        size = {c: outline_area(gal[c]) for c in tops_in}
        x, y = (sum(gal[c][k] * size[c] for c in tops_in) / sum(size.values()) for k in "xy")
        # what others must keep away from: the conferences, and the workshops that stick out of all of them
        body = []
        for c in tops_in:
            g, k = gal[c], len(gal[c]["shape"])
            rim = np.interp(t, 2 * math.pi * np.arange(k + 1) / k, [*g["shape"], g["shape"][0]])
            body.append((g["x"] - x, g["y"] - y, g["r"] * rim))
        for c in shops:
            g = gal[c]
            if any(not any(holds(gal[h], g["x"] + g["r"] * math.cos(v), g["y"] + g["r"] * math.sin(v)) for h in tops_in) for v in t[::6]):
                body.append((g["x"] - x, g["y"] - y, np.full(STEPS, g["r"])))
        n = sum(visitors.get(c, 0) for c in tops_in)
        pieces.append({"all": tops_in + shops, "x0": x, "y0": y, "x": x, "y": y, "n": n, "body": body,
                       "u": np.array([v[0] for v in body]), "v": np.array([v[1] for v in body]), "q": np.array([v[2].max() for v in body]),
                       "f": max(1.0, math.sqrt(PERSON * n / sum(size.values())))})
    for p in pieces:
        p["f"] = p["f"] if p["f"] > ENOUGH else 1.0
    big, air = max(pieces, key=lambda p: p["n"]), 0.0
    want = [p["f"] for p in pieces]

    def deepest(p, q):
        """How far two pieces are too close, and in which direction the second one has to go."""
        dx = (q["x"] + q["f"] * q["u"])[None, :] - (p["x"] + p["f"] * p["u"])[:, None]
        dy = (q["y"] + q["f"] * q["v"])[None, :] - (p["y"] + p["f"] * p["v"])[:, None]
        close = np.hypot(dx, dy) < p["f"] * p["q"][:, None] + q["f"] * q["q"][None, :] + air
        best = (0.0, 1.0, 0.0)
        for i, j in zip(*np.nonzero(close)):
            a, b, d = p["f"] * p["body"][i][2], q["f"] * q["body"][j][2], math.hypot(dx[i, j], dy[i, j]) or 1.0
            for one, two, ox, oy in ((a, b, -dx[i, j], -dy[i, j]), (b, a, dx[i, j], dy[i, j])):      # rim of one inside two?
                u, v = one * np.cos(t) + ox, one * np.sin(t) + oy
                rim = np.interp(np.arctan2(v, u) % (2 * math.pi), np.append(t, 2 * math.pi), np.append(two, two[0]))
                deep = float((rim + air - np.hypot(u, v)).max())
                if deep > best[0]:
                    best = (deep, dx[i, j] / d, dy[i, j] / d)
        return best
    for turn in range(3000):
        # they grow little by little, so that neighbours stay neighbours
        grown = min(1.0, (turn + 1) / GROW)
        for p, f in zip(pieces, want):
            p["f"] = 1 + (f - 1) * grown
        air = AIR * grown
        moved = grown < 1
        for i, p in enumerate(pieces):
            for q in pieces[i + 1:]:
                deep, dx, dy = deepest(p, q)
                if deep <= 1:
                    continue
                moved, step = True, min(deep, 1500) * 0.6 + 1
                share = 0.0 if p is big else 1.0 if q is big else 0.5
                p["x"] -= dx * step * share; p["y"] -= dy * step * share
                q["x"] += dx * step * (1 - share); q["y"] += dy * step * (1 - share)
        if not moved:
            break
        if turn >= 3 * GROW and turn % GROW == 0:
            # still too close: the one with less people is shut in between others (IWQoS between ICCAD, NeurIPS and ACL on
            # 2026-12-28). It goes to the free place nearest to where it was
            p, q = min(((p, q) for i, p in enumerate(pieces) for q in pieces[i + 1:] if deepest(p, q)[0] > 1),
                       key=lambda two: min(two[0]["n"], two[1]["n"]), default=(None, None))
            if p:
                p = min((p, q), key=lambda v: v["n"])
                x, y = p["x0"], p["y0"]
                for far in range(1, 200):
                    for k in range(48):
                        p["x"], p["y"] = x + 500 * far * math.cos(math.pi * k / 24), y + 500 * far * math.sin(math.pi * k / 24)
                        if all(q is p or deepest(p, q)[0] <= 1 for q in pieces):
                            break
                    else:
                        continue
                    break
    else:
        print("WARNING: even_sizes found no room for all galaxies")
    out, how = {}, {}
    for p in pieces:
        for c in p["all"]:
            g, f = dict(gal[c]), p["f"]
            g["x"], g["y"] = (round(float(p[k] + (g[k] - p[k + "0"]) * f), 1) for k in "xy")
            g["r"] = round(g["r"] * f, 1)
            # ("own" of a conference with a ring of workshops tells how its people were laid out: it stays)
            ring = "own" in g and not lies_in[c]
            if "own" in g and not ring:
                g["own"] = round(g["own"] * f, 1)
            out[c], how[c] = g, 1.0 if ring else f
    pos = {}
    for k, (x, y) in saved["pos"].items():
        c = saved["home"][k]
        g, h, f = gal[c], out[c], how[c]
        pos[k] = [round(h["x"] + (x - g["x"]) * f, 1), round(h["y"] + (y - g["y"]) * f, 1)]
    return {**saved, "pos": pos, "galaxies": [out[g["c"]] for g in saved["galaxies"]]}
