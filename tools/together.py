"""Places for conferences that have workshops in common.

In simple words. A workshop held with several conferences in different years is ONE circle that lies partly
inside every one of them (the owner's rule of 2026-12-21). One circle can do that only where these conferences
stand side by side: put three coins on a table so that they touch, and a small coin laid on the middle covers
the edge of each. So conferences with common workshops are moved next to each other, their edges may cover
each other a little, and the common workshops lie on the seam. Example: SC, HPDC and ICS stand together, and
ROSS (held with all three) lies where they meet.

How: every wish is a distance between two centres that must not be too small or too big (see wishes). The sum of
the squares of all misses is made as small as possible (L-BFGS), from many different starts, and the best result
wins. Everything else on the map is heavy in proportion to its area: the big galaxies stay where they are, a small
one that is in the way gives way.
"""
import math
import random

import numpy as np
from scipy.optimize import minimize

DIP = 0.3          # a common workshop should lie at least this share of its width inside each of its conferences
DIP_MIN = 0.15     # ... and with less than this the places are worked out again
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


def dip(g, w):
    """How much of its width the workshop w lies inside the conference g (both {"x", "y", "r"})."""
    return (g["r"] + w["r"] - math.hypot(g["x"] - w["x"], g["y"] - w["y"])) / (2 * w["r"])


def settled(tops, shops, shared, touch=()):
    """Are all places good enough: each common workshop partly inside each of its conferences and clear of
    everything else, and no conference on top of another one?"""
    far = lambda a, b: math.hypot(a["x"] - b["x"], a["y"] - b["y"])       # noqa: E731
    if any("x" not in shops[w] for w in shared):
        return False
    pair = {frozenset((a, b)) for hs in shared.values() for a in hs for b in hs if a != b}
    for a in tops:
        for b in tops:
            if a < b:
                g, h, both = tops[a], tops[b], frozenset((a, b))
                need = max(g["r"] + h["mid"], h["r"] + g["mid"]) if both in pair else g["r"] + h["r"] - 2 if both in touch \
                    else 1.15 * (g["out"] + h["out"]) + GAP - 5
                if far(g, h) < need:
                    return False
    return all(dip(tops[h], shops[w]) >= DIP_MIN for w, hs in shared.items() for h in hs) and \
        all(far(shops[a], shops[b]) >= shops[a]["r"] + shops[b]["r"] for a in shared for b in shared if a < b) and \
        all(far(shops[w], g) >= shops[w]["r"] + (g["mid"] if h in hs else g["out"]) for w, hs in shared.items() for h, g in tops.items())


def wishes(tops, shops, shared, touch):
    """[(a, b, smallest distance, biggest distance, weight), ...] for the centres of a and b."""
    big = 1e9
    pair = {frozenset((a, b)) for hs in shared.values() for a in hs for b in hs if a != b}
    names, out = sorted(tops), []
    for i, a in enumerate(names):
        ra, ma = tops[a]["r"], tops[a]["mid"]
        for b in names[i + 1:]:
            rb, mb = tops[b]["r"], tops[b]["mid"]
            if frozenset((a, b)) in pair:
                out.append((a, b, ra + rb, big, 0.03))                              # better not cover each other
                out.append((a, b, max(ra + mb, rb + ma) + 100, big, 3))             # never the people in the middle
            elif frozenset((a, b)) in touch:
                out.append((a, b, ra + rb, ra + rb, 3))
            else:
                out.append((a, b, 1.15 * (tops[a]["out"] + tops[b]["out"]) + 1.5 * GAP, big, 1))
    todo = sorted(shared)
    for i, w in enumerate(todo):
        rw = shops[w]["r"]
        for v in todo[i + 1:]:
            out.append((w, v, rw + shops[v]["r"] + 60, big, 3))
        for h in names:
            g = tops[h]
            if h in shared[w]:
                out.append((h, w, g["mid"] + rw + 30, g["r"] + rw - 2 * rw * DIP, 3))
            else:
                out.append((h, w, g["out"] + rw + GAP, big, 1))
    return out


def bring_together(tops, shops, shared, touch=(), starts=200, frame=1.6):
    """New places for the conferences and for the common workshops.

    tops: conference -> {"x", "y", "r", "mid", "out"} (mid: the radius of the middle that belongs to its own people, no
    common workshop goes there; out: the radius with the workshops that stick out of it); shops: common workshop -> {"r"} and, when it has a place already, {"x", "y"};
    shared: workshop -> its conferences; touch: pairs of conferences that must touch (DSD and SEAA).
    starts: how many starts are tried besides the present places. Returns ({conference: (x, y)}, {workshop: (x, y)})."""
    names = sorted(tops) + sorted(shared)
    at = {n: i for i, n in enumerate(names)}
    n_top = len(tops)
    W = wishes(tops, shops, shared, touch)
    A, B = np.array([at[w[0]] for w in W]), np.array([at[w[1]] for w in W])
    lo, hi, k = (np.array([float(w[j]) for w in W]) for j in (2, 3, 4))
    groups = components(shared)
    linked = {h for g in groups for h in g}
    X0 = np.array([[tops[n]["x"], tops[n]["y"]] if n in tops else [0.0, 0.0] for n in names])
    # heavy = stays: by area; the conferences that have to come together are ten times lighter
    hold = np.array([0.0 if n in shared else (4e-5 if n in linked else 4e-4) * (tops[n]["r"] / 2000) ** 2 for n in names])
    glow = np.array([1.15 * tops[n]["out"] for n in names[:n_top]])

    def score(z):
        X = z.reshape(-1, 2) * UNIT
        D = X[B] - X[A]
        d = np.hypot(D[:, 0], D[:, 1]) + 1e-9
        near, far = np.maximum(0, lo - d), np.maximum(0, d - hi)
        grad = np.zeros_like(X)
        pull = (2 * k * (far - near) / d)[:, None] * D / UNIT
        np.add.at(grad, B, pull)
        np.add.at(grad, A, -pull)
        off = X - X0
        grad += 2 * hold[:, None] * off / UNIT
        e = (k * (near ** 2 + far ** 2)).sum() + (hold * (off ** 2).sum(1)).sum()
        # the whole map in a wide screen (16 : 10): a small price for making its frame bigger
        c = X[:n_top]
        ends = [(c[:, 0] + glow).argmax(), (c[:, 0] - glow).argmin(), (c[:, 1] + glow).argmax(), (c[:, 1] - glow).argmin()]
        w = c[ends[0], 0] + glow[ends[0]] - c[ends[1], 0] + glow[ends[1]]
        h = c[ends[2], 1] + glow[ends[2]] - c[ends[3], 1] + glow[ends[3]]
        p = 0.02
        if w / frame > h:
            grad[ends[0], 0] += p / frame; grad[ends[1], 0] -= p / frame
        else:
            grad[ends[2], 1] += p; grad[ends[3], 1] -= p
        return e / UNIT ** 2 + p * max(w / frame, h) / UNIT, grad.ravel()

    def begin(seed):
        X = X0.copy()
        rng = random.Random(seed)
        if seed:
            for g in groups:
                big = rng.choice(sorted(g))          # this one stays, the others start around it
                for h in sorted(g - {big}):
                    a, d = rng.uniform(0, 2 * math.pi), rng.uniform(0.8, 2.0) * (tops[big]["r"] + tops[h]["r"])
                    X[at[h]] = X0[at[big]] + [d * math.cos(a), d * math.sin(a)]
            for n in names[:n_top]:
                if n not in linked:
                    s = 6e6 / tops[n]["r"] / 2
                    X[at[n]] += [rng.gauss(0, s), rng.gauss(0, s)]
        for w, hs in sorted(shared.items()):
            if not seed and "x" in shops[w]:
                X[at[w]] = [shops[w]["x"], shops[w]["y"]]
                continue
            m = np.mean([X[at[h]] for h in hs], 0)
            X[at[w]] = m + [rng.gauss(0, 2500), rng.gauss(0, 2500)]
        return X.ravel() / UNIT

    best = min((minimize(score, begin(s), jac=True, method="L-BFGS-B", options={"maxiter": 250}) for s in range(starts + 1)),
               key=lambda m: m.fun)
    best = minimize(score, best.x, jac=True, method="L-BFGS-B", options={"maxiter": 3000, "maxfun": 6000})
    X = best.x.reshape(-1, 2) * UNIT
    place = {n: (round(float(X[at[n]][0]), 1), round(float(X[at[n]][1]), 1)) for n in names}
    return {n: place[n] for n in tops}, {w: place[w] for w in shared}
