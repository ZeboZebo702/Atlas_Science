"""Build the combined atlas of all conferences.

Input:  data/sources.yaml       which conference atlases to read
        sources/<id>.json       their exchange files (tools/fetch_sources.py copies them)
        data/people.yaml        our own decisions about people of DIFFERENT conferences
        data/layout.json        positions of the circles (kept between builds)
        data/galaxies.json, data/places/   the same for the "galaxies" layout (layout: galaxies in sources.yaml)
        data/petals.json        places of a group of conferences found by a long search (see ready_plans)
Output: docs/atlas.js, docs/parts/   data for the viewer (the same page as in every conference atlas)
        data/people.csv         one line per person: conferences, papers, other spellings
        data/across.md          people who took part in more than one conference
        docs/tables/*.gz        these two again, packed, for the site
        data/stats.json         totals
Of these only data/stats.json is kept in the repository (with the places in data/): GitHub makes the rest when it
publishes the site (.github/workflows/publish.yml), because every new conference changes nearly all of it.

How people of two conferences become one person (in simple words):
1. Inside one conference the conference atlas has already decided who is who.
   We never join two people that one conference keeps apart.
2. Same ORCID or same dblp id: one person. Two different dblp ids: never joined by name.
3. The same name (ignoring accents, dots and case), as a name or as one of the other
   spellings: one person.
4. A short spelling ("R. Drechsler") is joined to a full one ("Rolf Drechsler") of another
   conference only when there is exactly one way to do it, the same rule as inside an atlas.
5. data/people.yaml can join ("same") or keep apart ("different") people of two conferences;
   ids there are "<conference id>/<person id>", for example "iwls/name:rolf-drechsler".

Run:  python3 tools/build_combined.py            (keeps old positions; a new conference: only its galaxy is laid out)
      python3 tools/build_combined.py --settle   (new places for the conferences with common workshops and for the
                                                  workshops inside the crowded ones; the people stay as they are)
      python3 tools/build_combined.py --layout   (new positions for everyone, the whole universe; needs networkx)
      python3 tools/build_combined.py --sizes    (galaxies too small for their people get larger, those too close go apart)
"""
import bisect
import cmath
import collections
import concurrent.futures
import csv
import gzip
import hashlib
import itertools
import json
import math
import os
import pathlib
import re
import sys
import zlib

import numpy as np

from atlas_lib import CONFIDENCE, ROLE_KINDS, TALK_KINDS, WORK_KINDS, fold, load_yaml, name_key, name_parts, write_json
from build_atlas import OTHER_WORK, PAIR, Union, given_compatible, has_initial, layout, short_given, stamp_page
from together import (AIR, GAP as BETWEEN, IN_MIN, PLAIN, arrange, body, chain, components, core_shape, edge, even_sizes, fair_size, free_shape, holds,
                      live_in, long_oval, off_edge, outline, oval, overlap,
                      part_inside, people_room, petals, spread, stretched)


def galaxy_layout(people, edges, home, nconf, ties, hosts=None):
    """The "universe" layout: every conference is a galaxy in its own part of the map.

    A person lives in the galaxy of the conference where he or she has most papers (home).
    Inside a galaxy the usual layout is used: the big group of co-authors in the middle,
    small groups and people without co-authors around it. Galaxies that share many people
    are placed near each other (`ties`: people who took part in both, see galaxy_ties).
    A workshop held inside a conference (`hosts`, see galaxy_hosts) is put into its host galaxy.
    Returns the positions and, for each galaxy, its centre and radius."""
    pos, size = {}, {}
    local = {}
    mine, links = by_galaxy(people, edges, home, range(nconf))
    for c in range(nconf):
        lc = one_galaxy(mine[c], links[c])
        if lc:
            local[c], size[c] = lc
    hosts = {w: hs for w, hs in (hosts or {}).items() if w in local and hs[0] in local}
    tie = collections.Counter({(a, b): w for a, b, w in ties})
    # a hosted workshop moves with its host: the host gets room for it, the workshop is put in at the end
    room = {c: outer_radius(c, size, hosts) for c in local}
    for w, (h, _) in hosts.items():
        for t, n in [(b if a == w else a, n) for (a, b), n in list(tie.items()) if w in (a, b)]:
            if t != h:
                tie[tuple(sorted((h, t)))] += n
    gs = sorted((c for c in local if c not in hosts), key=lambda c: -room[c])
    centre = {}
    # start on a spiral, the biggest galaxy in the middle, then let ties pull and sizes push
    for k, c in enumerate(gs):
        a, r = 2.4 * k, (0 if k == 0 else 1.2 * room[gs[0]] + 300 * math.sqrt(k))
        centre[c] = [r * math.cos(a), r * math.sin(a)]
    gap = 140
    for step in range(600):
        f = {c: [0.0, 0.0] for c in gs}
        for i, a in enumerate(gs):
            for b in gs[i + 1:]:
                dx, dy = centre[b][0] - centre[a][0], centre[b][1] - centre[a][1]
                d = math.hypot(dx, dy) or 1e-6
                want = 1.2 * (room[a] + room[b]) + gap
                w = tie.get(tuple(sorted((a, b))), 0)
                if d < want:                                  # too close: push apart
                    m = (want - d) * 0.5
                elif w:                                        # tied galaxies: pull a little closer
                    m = -min(d - want, 1.0 * (d - want) * min(1.0, w / 50))
                else:
                    m = 0
                f[a][0] -= dx / d * m; f[a][1] -= dy / d * m
                f[b][0] += dx / d * m; f[b][1] += dy / d * m
        for c in gs:
            centre[c][0] += 0.5 * f[c][0]; centre[c][1] += 0.5 * f[c][1]
    # The pull of tied galaxies can win over the push, and then galaxies lie on top of each other.
    # So finish with pushes only, until no two galaxies (with the glow the page draws, 1.15 x radius) overlap.
    # The smaller galaxy moves more, so the big ones stay where the ties put them.
    for step in range(5000):
        moved = False
        for i, a in enumerate(gs):
            for b in gs[i + 1:]:
                dx, dy = centre[b][0] - centre[a][0], centre[b][1] - centre[a][1]
                d = math.hypot(dx, dy)
                need = 1.15 * (room[a] + room[b]) + gap
                if d >= need:
                    continue
                if d < 1e-6:
                    dx, dy, d = 1.0, 0.0, 1.0
                m, wa = need - d + 1, room[b] ** 2 / (room[a] ** 2 + room[b] ** 2)
                centre[a][0] -= dx / d * m * wa; centre[a][1] -= dy / d * m * wa
                centre[b][0] += dx / d * m * (1 - wa); centre[b][1] += dy / d * m * (1 - wa)
                moved = True
        if not moved:
            break
    # two conferences held together touch each other (the second one moves), see touch_pairs
    pairs = host_pairs(hosts)
    if pairs:
        near = {c: {"x": centre[c][0], "y": centre[c][1], "r": room[c]} for c in gs}
        moved2 = touch_pairs(near, pairs, size)
        if moved2:
            push_free(near, moved2, pairs)
        for c in gs:
            centre[c] = [near[c]["x"], near[c]["y"]]
    placed = {c: {"x": centre[c][0], "y": centre[c][1], "r": size[c]} for c in local if c in centre}
    placed.update({w: {"x": 0.0, "y": 0.0, "r": size[w]} for w in hosts})
    for w, (x, y) in nest_galaxies(placed, hosts, ties).items():
        centre[w] = [x, y]
    gs = sorted(local, key=lambda c: -size[c])
    for c in gs:
        for p, (x, y) in local[c].items():
            pos[p] = [round(centre[c][0] + x, 1), round(centre[c][1] + y, 1)]
    galaxies = [{"c": c, "x": round(centre[c][0], 1), "y": round(centre[c][1], 1), "r": round(size[c], 1),
                 "n": len(local[c]), **inside(c, hosts)} for c in gs]
    links = [[a, b, w] for (a, b), w in sorted(tie.items())]
    return pos, galaxies, links


def by_galaxy(people, edges, home, galaxies):
    """The people and the co-author links of every galaxy of `galaxies`, sorted out in one pass over the data
    (looking through all links again for each of 300 new workshops took 12 minutes on 2026-12-22)."""
    mine = {c: {} for c in galaxies}
    for p in people:                                        # a dict keeps the order: same result every build
        if home[p] in mine:
            mine[home[p]][p] = people[p]
    links = {c: collections.Counter() for c in galaxies}
    for (a, b), w in sorted((k, w) for k, w in edges.items() if home.get(k[0]) in mine and home[k[0]] == home.get(k[1])):
        links[home[a]][a, b] = w
    return mine, links


def one_galaxy(mine, e):
    """Lay out one galaxy on its own (its people and links, see by_galaxy): positions around (0, 0) and the
    radius, or None when it is empty."""
    if not mine:
        return None
    lp = layout(mine, e, {}, True)
    xs, ys = [v[0] for v in lp.values()], [v[1] for v in lp.values()]
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    local = {p: (x - cx, y - cy) for p, (x, y) in lp.items()}
    return local, max(math.hypot(x, y) for x, y in local.values()) + 30


def inside(c, hosts, common=None):
    """The note a hosted workshop galaxy carries in atlas.js: in = host galaxy, share = how much is inside;
    ins = the other conferences it was held with, when it lies partly inside several (see common_workshops). `common`: what common_workshops gave for these hosts, when it is known:
    asked for thousands of times, it is not worked out again."""
    if c not in hosts:
        return {}
    also, more = getattr(hosts[c], "also", None), (common_workshops(hosts) if common is None else common).get(c, [])[1:]
    return {"in": hosts[c][0], "share": round(hosts[c][1], 3), **({"in2": also} if also is not None else {}),
            **({"ins": more} if more else {})}


def hosts_in(g):
    """All conferences a workshop galaxy (as in galaxies.json) lies in: [] for a galaxy of its own."""
    return [g[k] for k in ("in", "in2") if k in g] + g.get("ins", [])


def common_workshops(hosts):
    """Workshops held with several conferences of the map in different years: {workshop: [its conferences, the one
    it met with most often first]}. Each is ONE circle lying partly inside all of them, so these conferences stand
    next to each other (see together.py). Example: ROSS met with SC, HPDC and ICS and lies where the three meet."""
    out = {}
    for w, hs in hosts.items():
        more = [o for o, _ in sorted(getattr(hs, "others", {}).items(), key=lambda x: (-x[1], x[0])) if o not in hosts]
        if more and hs[0] not in hosts and getattr(hs, "also", None) is None:
            out[w] = [hs[0]] + more
    return out


def ready_plans(common, ids):
    """Places for whole groups of conferences that were found by a long search and are kept in data/petals.json:
    [({conference: {"x", "y", "r", "core"}}, {workshop: {"x", "y", "r"}}), ...], only for groups that have the same
    conferences and the same common workshops as in the file.

    A build looks for good places for a minute; for some groups that is not enough. Example: JSSPP was held with
    SIGMETRICS, HPDC and ICS, and Feedback Computing with ACSOS and SIGMETRICS, so SC, ICS, SIGMETRICS and ACSOS must
    stand in a ring round HPDC. The common workshops in the file may be larger than their people need, to reach
    all their conferences. Those with "thin" are long narrow ovals (see long_oval in together.py): they reach as far with much
    less room. "thin" = [their direction in degrees, as seen from their first conference, width / length], "r" = half the length."""
    f = DATA / "petals.json"
    index = {cid: c for c, cid in enumerate(ids)}
    out = []
    for plan in json.loads(f.read_text(encoding="utf-8")) if f.exists() else []:
        tops = {index.get(h): {k: g[k] for k in ("x", "y", "r", "core")} for h, g in plan["conferences"].items()}
        shops = {index.get(w): g for w, g in plan["workshops"].items()}
        now = {w: hs for w, hs in common.items() if set(hs) & set(tops)}
        if set(now) == set(shops) and all(set(hs) == {index.get(h) for h in shops[w]["in"]} for w, hs in now.items()):
            out.append((tops, shops))
    return out


ROOMY = 1.9        # a conference with many common workshops may be up to this many times as big as its people need
FRAME = 1.6        # the map is seen in a wide screen: width : height = 16 : 10 (see free_spot)
SPREAD = 3.0       # how much a new galaxy avoids making that frame bigger, against being near its friends
GAP = 140          # empty space between two galaxies (besides their glow, 1.15 x radius)
MIN_STEP = 16      # a galaxy laid out now has a radius of at least 30 + MIN_STEP x root of all its people
REDO_SHARE = 0.2   # a kept galaxy is laid out again when more than this share of its people are new in it
CROWD = 3          # a host with more workshops than this inside it packs them (see crowded, pack_workshops)
OVAL = 0.62        # an oval has about this share of the area of the full circle in which its people were laid out
MIDDLE = 0.72      # ... which is at most this share as long and as wide as the host
FILL = 0.55        # workshops inside a host cover about this share of the ring around the middle
RIM = 0.9          # people of a conference with "even" who were laid out further out than this have no co-authors in the big group
SIDES = 48         # ... and the directions in which they are spread one by one (see nearer)
EVEN = 0.6         # how evenly the people of a conference with a "free" outline are spread (0 = as laid out, 1 = fully)
# A workshop held with a crowded host at least this share of its years is packed inside it like one held with it
# always (SNTA: 6 of 7 times with HPDC); below it, it sticks out of the edge by the years held elsewhere.
PART = 0.75


def apart(a, b):
    """How far apart the centres of two galaxies must be so that their glows do not touch."""
    return 1.15 * (a["r"] + b["r"]) + GAP


def load_topics():
    """data/topics.yaml: the topics (base colours) and the words that find them in a title."""
    out = []
    for t in (load_yaml(DATA / "topics.yaml", {}) or {}).get("topics") or []:
        words = [w.strip() for w in str(t.get("words") or "").split(",") if w.strip()]
        out.append({"id": t["id"], "name": t["name"],
                    "re": [re.compile(r"(?<![a-z0-9])" + w, re.I) for w in words],
                    # all words at once: a quick "none of them", so that they are tried one by one only when needed
                    "any": re.compile(r"(?<![a-z0-9])(?:" + "|".join(words or ["(?!)"]) + ")", re.I)})
    return out


def topic_of(title, topics):
    """The topic of a paper: the one whose words are found most often in its title (the first one on a tie),
    or -1 when no word is found. Example: "A fast floating-point multiplier for FPGAs" has 2 words of
    "Computer arithmetic" (floating-point, multiplier) and 1 of "FPGA": its topic is computer arithmetic."""
    best, k = 0, -1
    for i, t in enumerate(topics):
        if not t["any"].search(title):
            continue
        n = sum(1 for r in t["re"] if r.search(title))
        if n > best:
            best, k = n, i
    return k


class Host(tuple):
    """(host galaxy, share) of a workshop galaxy, as a pair, with two more fields: `also` = a second host
    galaxy when the workshop belongs to two conferences held together (None otherwise); `others` = the
    other conferences of the map it was held with in other years, {galaxy: share} (see galaxy_hosts)."""
    def __new__(cls, h, share, also=None, others=None):
        t = super().__new__(cls, (h, share))
        t.also = also
        t.others = dict(others or {})
        return t


def galaxy_hosts(confs, ids):
    """Workshops held inside a conference: {workshop galaxy: (host galaxy, share)}.

    A conference atlas marks an edition held together with another conference with `host: <its id>`
    (exchange.json, editions[].host). share = editions held there / editions with a programme:
    1 = always held there (the workshop galaxy lies fully inside the host galaxy), 0.5 = half of
    the times (it sticks out by half), and so on. Example: the Reed-Muller Workshop met with ISMVL
    in 10 of its 17 editions with a programme, so its galaxy is 10/17 inside the ISMVL galaxy.
    An event shared by TWO conferences held together names both (`host: dsd seaa`): the two host
    galaxies touch each other, and the event's galaxy lies where they touch, half in each (the second
    host is `also` of the pair, see Host and touch_pairs). Example: the joint Work in Progress session
    of DSD and SEAA lies half in the DSD galaxy and half in the SEAA galaxy.
    A workshop held with several conferences of the map in different years lies in the one it was held
    with most often (on a tie: the one it was held with last) and at the same time in all the others
    (`others`, see common_workshops). Example: WORKS met with HPDC in 2006-07 and with SC from 2008 on:
    SC is its first host (17 of 19 times), HPDC the other one, and its circle lies partly in both."""
    index = {cid: i for i, cid in enumerate(ids)}
    out = {}
    for c, ex in enumerate(confs):
        eds = [e for e in ex["editions"] if e.get("programme")]
        names = [str(e.get("host") or "").split() for e in eds]
        by = collections.Counter(index[h] for hs in names for h in hs[:1] if h in index and index[h] != c)
        if eds and by:
            last = {}
            for e, hs in zip(eds, names):
                if hs and hs[0] in index:
                    last[index[hs[0]]] = max(last.get(index[hs[0]], 0), int(e.get("year") or 0))
            h, n = min(by.items(), key=lambda x: (-x[1], -last.get(x[0], 0), x[0]))
            two = collections.Counter(index[hs[1]] for hs in names
                                      if len(hs) > 1 and hs[0] in index and index[hs[0]] == h and hs[1] in index)
            also = min(two.items(), key=lambda x: (-x[1], x[0]))[0] if two else None
            others = {o: k / len(eds) for o, k in sorted(by.items()) if o != h}
            out[c] = Host(h, n / len(eds), also, others)
    return out


def held_within(confs, ids):
    """Events held within other events of the map, even if only once: {event: [[the other event, meetings], ...]}.

    The list "Events" of the page shows them under the event they were held within ("with 39 events inside").
    Every meeting marked `host` counts, also one without a programme (galaxy_hosts looks only at meetings with a
    programme, because it places circles). A meeting held within a meeting that was itself held within a third
    event counts for both. Example: SCOPES 2002 was held with LCTES 2002, and LCTES 2002 with PLDI 2002, so
    SCOPES belongs to LCTES and to PLDI."""
    index = {cid: i for i, cid in enumerate(ids)}
    names = lambda e: {index[h] for h in str(e.get("host") or "").split() if h in index}      # noqa: E731
    at = collections.defaultdict(set)              # (event, year) -> the events it was held within that year
    for c, ex in enumerate(confs):
        for e in ex["editions"]:
            at[c, e["year"]] |= names(e)
    out = {}
    for c, ex in enumerate(confs):
        n = collections.Counter()
        for e in ex["editions"]:
            seen, todo = set(), names(e)
            while todo:
                seen |= todo
                todo = {g for h in todo for g in at.get((h, e["year"]), ())} - seen
            n.update(seen - {c})
        if n:
            out[c] = [[h, k] for h, k in sorted(n.items())]
    return out


def nest_offset(rh, rw, share):
    """Distance from the centre of a host galaxy (radius rh) to the centre of a workshop galaxy
    (radius rw) that lies inside it by `share` of its width: share 1 = fully inside, 0 = touching."""
    return max(0.0, rh + rw - 2 * share * rw) if rw <= rh else rh * (1 - share)


def nest_galaxies(placed, hosts, ties, stay=None, new=(), seated=None):
    """Put every hosted workshop galaxy into (or partly into) its host galaxy. The workshop sticks out
    towards the other galaxies it shares most people with (or straight up, with none). Two workshops
    inside one host are spread evenly around it (two of them on opposite sides): the one least inside
    takes its place first (where it sticks out matters most), the others follow at equal angles, each
    turning a little (5 degrees at a time, both ways) if it would still touch another.
    `placed`: galaxy -> {"x", "y", "r"} (hosts placed already). `stay`: workshop -> (x, y), the places of the
    last build. `seated`: workshops that have their places already (held with several conferences, or in a
    crowded host: see common_workshops, seat_workshops).
    Returns {workshop: (x, y)}, those of `seated` too."""
    out = dict(seated or {})
    stay = stay or {}
    tie = collections.Counter({(a, b): w for a, b, w in ties})
    two = lambda v: getattr(hosts[v], "also", None) is not None      # noqa: E731
    # does the workshop w at (x, y) stay clear of the other galaxies and of the workshops sticking out of them?
    clear = lambda w, x, y, need=apart: all(                           # noqa: E731
        math.hypot(x - ox, y - oy) >= need(placed[w], placed[o])
        for o in placed if o != hosts[w][0] and o != w and (o not in hosts or (o in out and hosts[o][0] != hosts[w][0]))
        for ox, oy in [out.get(o) or (placed[o]["x"], placed[o]["y"])])
    # events of two conferences first: their side (towards the second host) is fixed
    for w, (h, share) in sorted(hosts.items(), key=lambda x: (not two(x[0]), x[1][1], -placed.get(x[0], {"r": 0})["r"], x[0])):
        if h not in placed or w not in placed or w in out:
            continue
        g, me = placed[h], placed[w]
        h2 = getattr(hosts[w], "also", None)
        if h2 is not None and h2 in placed:
            # an event of two conferences held together: half inside the first host, on the line
            # between the centres of the two hosts, sticking out towards the second host (which
            # touches the first one there, see touch_pairs: so it is half in each)
            g2 = placed[h2]
            dx, dy = g2["x"] - g["x"], g2["y"] - g["y"]
            dd = math.hypot(dx, dy) or 1.0
            m = nest_offset(g["r"], me["r"], share / 2)
            out[w] = (round(g["x"] + dx / dd * m, 1), round(g["y"] + dy / dd * m, 1))
            continue
        # an old workshop keeps its place (see update_galaxies), if no galaxy has come to stand there
        if w in stay and clear(w, *stay[w], lambda a, b: a["r"] + b["r"]):
            out[w] = stay[w]
            continue
        d = nest_offset(g["r"], me["r"], share)
        pull = [(t, n) for (a, b), n in sorted(tie.items()) for t in [b if a == w else a if b == w else None]
                if t is not None and t not in (w, h) and t in placed and t not in hosts]
        vx = sum(n * (placed[t]["x"] - g["x"]) / (math.hypot(placed[t]["x"] - g["x"], placed[t]["y"] - g["y"]) or 1)
                 for t, n in pull)
        vy = sum(n * (placed[t]["y"] - g["y"]) / (math.hypot(placed[t]["x"] - g["x"], placed[t]["y"] - g["y"]) or 1)
                 for t, n in pull)
        if math.hypot(vx, vy) < 1e-9:
            vx, vy = 0.0, -1.0
        a0 = math.atan2(vy, vx)
        sibs = [(out[v], placed[v]["r"]) for v in out if hosts[v][0] == h and not two(v)]
        if sibs:     # spread the workshops of one host evenly around it: two of them on opposite sides
            n = sum(1 for v in hosts if hosts[v][0] == h and v in placed and not two(v))
            (fx, fy), _ = sibs[0]
            a0 = math.atan2(fy - g["y"], fx - g["x"]) + 2 * math.pi * len(sibs) / n
        sibs += [(out[v], placed[v]["r"]) for v in out if hosts[v][0] == h and two(v)]   # do not cover them
        best = None
        for k in range(73):
            a = a0 + math.radians(5 * ((k + 1) // 2) * (1 if k % 2 else -1))
            x, y = g["x"] + d * math.cos(a), g["y"] + d * math.sin(a)
            if all(math.hypot(x - sx, y - sy) >= me["r"] + sr + 60 for (sx, sy), sr in sibs) \
                    and (w not in new or clear(w, x, y)):
                best = (x, y)
                break
        x, y = best or (g["x"] + d * math.cos(a0), g["y"] + d * math.sin(a0))
        out[w] = (round(x, 1), round(y, 1))
    return out


def crowded(hosts, common=()):
    """Hosts whose workshops get places of their own (see seat_workshops): those with more than CROWD workshops inside
    them (events of two conferences not counted), and all conferences with common workshops (`common`): these are long
    thin ovals, so a workshop put near the edge of a circle (see nest_galaxies) would lie outside them.
    Examples: HPDC, with some 30 workshops always held together with it; ISFPGA, which shares SCCM with FPL and has
    three small workshops."""
    n = collections.Counter(h for w, (h, _) in hosts.items() if getattr(hosts[w], "also", None) is None and w not in common)
    petal = {h for hs in common.values() for h in hs} if common else set()
    return {h for h, k in n.items() if k > CROWD or h in petal}


def petal_size(own_r, ws_r):
    """The size of an oval galaxy (the root of half its length x half its width): room for its own people, laid out in
    a circle of radius `own_r`, in the middle, and round them a ring for the workshops inside it (`ws_r`: [(radius,
    share inside)]). Example: DATE (own radius 6359) with 36 small workshops gets 5900, about 8300 x 4200."""
    return math.sqrt(OVAL * own_r * own_r + sum((r + 60) ** 2 * s for r, s in ws_r) / FILL)


def lies(placed, w, h):
    """How a long narrow common workshop w lies (see long_oval in together.py): (its turn in degrees, width / length), or (0,
    None) for the others. "thin" in galaxies.json gives the turn as seen from its first conference h, so that it turns with it."""
    turn, wide = placed[w].get("thin", (0.0, None))
    return ((placed[h]["core"][0] + turn) % 360 if wide else 0.0), wide


def seat_workshops(h, placed, hosts, stay, seated, nudge=False):
    """Places for the workshops of one crowded host galaxy h (those held with it only; the ones held with several
    conferences have their places already, in `seated`, like the workshops of the hosts done before).

    1. When all workshops of the last build (`stay`) still have a good place, they keep it.
    2. A workshop held with h only some of its years (share below PART) sticks out of the edge by the share of the
       others, on the side where it has most room.
    3. The others are spread evenly inside, over the ring round the people of h (see spread in together.py).
       With `nudge` the old ones may move a little from their places to make room for a new one.
    None of them covers another one or another conference. Returns {workshop: (x, y)}, or None when there is no room."""
    g = placed[h]
    mine = sorted((w for w in hosts if hosts[w][0] == h and w not in seated and getattr(hosts[w], "also", None) is None),
                  key=lambda w: (-placed[w]["r"], w))
    tops = [o for c, o in sorted(placed.items()) if c not in hosts and c != h]
    done = [o for w, (x, y) in sorted(seated.items()) for o in chain(x, y, placed[w]["r"], *lies(placed, w, hosts[w][0]))]
    out = {}
    partly = lambda w: hosts[w][1] < PART                              # noqa: E731

    def free(x, y, r, gap, top_gap=None):
        return all(math.hypot(x - ox, y - oy) >= r + orr + gap for ox, oy, orr in done) and \
            (top_gap is None or all(off_edge(o, x, y) >= r + top_gap if o["c"] in ovals else
                                    math.hypot(x - o["x"], y - o["y"]) >= r + o["r"] + top_gap for o in tops))
    ovals = {o["c"] for o in tops if "own" in o}
    # the conferences that overlap h in a belt of common workshops (see together.py): the others stay out of the belt
    # ("over": its people live across the empty tips of its neighbours, so do its workshops: IJCAI)
    belt = [] if "over" in g else [o for o in tops if "own" in o and math.hypot(o["x"] - g["x"], o["y"] - g["y"]) < o["r"] + g["r"] and overlap(g, o)]

    def put(w, x, y):
        out[w] = (round(x, 1), round(y, 1))
        done.append((*out[w], placed[w]["r"]))
    for w in mine:
        if w in stay and (partly(w) or not nudge) and free(*stay[w], placed[w]["r"], 20, 20 if partly(w) else None) and \
                (partly(w) or off_edge(g, *stay[w]) <= 5 - placed[w]["r"]
                 and all(off_edge(o, *stay[w]) >= placed[w]["r"] - 5 for o in belt)):
            put(w, *stay[w])
    # points along the edge, with the direction straight out
    turn, wide, egg = math.radians(g["core"][0]), g["core"][1], g["core"][2]
    rim = []
    for k in range(360):
        t = 2 * math.pi * k / 360
        u, v = math.cos(t), wide * math.sin(t) * (1 - egg * math.cos(t))
        du, dv = -math.sin(t), wide * (math.cos(t) - egg * math.cos(2 * t))
        n = math.hypot(du, dv)
        rot = lambda a, b: (a * math.cos(turn) - b * math.sin(turn), a * math.sin(turn) + b * math.cos(turn))     # noqa: E731
        (x, y), (nx, ny) = rot(u, v), rot(dv / n, -du / n)
        rim.append((g["x"] + g["r"] * x, g["y"] + g["r"] * y, nx, ny))
    for w in sorted((w for w in mine if partly(w) and w not in out), key=lambda w: (-(1 - hosts[w][1]) * placed[w]["r"], w)):
        r, best = placed[w]["r"], None
        side = [(x, y) for x, y, q in done if abs(off_edge(g, x, y)) < q]
        # (where it fits nowhere: up to a quarter of its width deeper in, then further out)
        for by in [0, -0.08, -0.16, -0.24, 0.08, 0.16, 0.24]:
            for ex, ey, nx, ny in rim:
                d = r - 2 * r * (hosts[w][1] - by)
                x, y = ex + nx * d, ey + ny * d
                if free(x, y, r, 40, GAP):
                    room = min([math.hypot(x - a, y - b) for a, b in side], default=0.0)
                    if best is None or room > best[0] + 1e-6:
                        best = (room, x, y)
            if best:
                break
        if best is None:
            return None
        put(w, best[1], best[2])
    rest = {w: placed[w]["r"] for w in mine if w not in out}
    if rest:
        # the middle for the people of h: as big as in their own layout, a little less when there is no room
        full = math.sqrt(OVAL * g["own"] ** 2 / (g["r"] ** 2 * wide))
        if "room" not in g:             # neighbours that reach far over h: its people live a little aside of the middle
            g["room"] = people_room(g, OVAL * math.pi * g["own"] ** 2, done, belt) if belt else None
        for f in (0.94, 0.88, 0.82, 0.76, 0.7, 0.64, 0.58, 0.52, 0.46) if g["room"] else (1.0, 0.94, 0.88, 0.82, 0.76):
            found = spread(g, rest, done, (1.0 if g["room"] else min(MIDDLE, full)) * f, begin=stay if nudge else None, others=belt)
            if found:
                return {**out, **found}
        return None
    return out


def outer_radius(c, r, hosts, apart_from=()):
    """The radius a galaxy needs, around its own centre, to hold the workshops held inside it.
    An event of two conferences is left out: it sticks out into the gap towards its second host.
    So are the workshops in `apart_from`: those of a crowded host and those held with several conferences have
    places of their own (see seat_workshops, together.py), and no galaxy is moved for the part sticking out."""
    return max([r[c]] + [nest_offset(r[c], r[w], s) + r[w] for w, (h, s) in hosts.items()
                         if h == c and w in r and w not in apart_from and getattr(hosts[w], "also", None) is None])


def frame_height(boxes):
    """The height of the smallest frame of the screen's shape (width : height = FRAME) that holds all
    `boxes` (x0, y0, x1, y1). It says how big the whole map looks when it is fitted into the screen."""
    if not boxes:
        return 0.0
    w = max(b[2] for b in boxes) - min(b[0] for b in boxes)
    h = max(b[3] for b in boxes) - min(b[1] for b in boxes)
    return max(w / FRAME, h)


def free_spot(r, placed, ties):
    """A place for a new galaxy of radius r: free of all galaxies in `placed`, close to the galaxies it
    shares most people with (`ties`: galaxy -> weight), and such that the whole map stays even.

    In simple words: the map is shown in a wide screen (16 : 10). A new galaxy should first fill the
    empty room of that screen (left and right, in gaps between galaxies) and only then make the map
    bigger. So every possible place gets a score:
        score = mean distance to its friends (weighted by shared people) + SPREAD x growth of the screen frame
    and the place with the smallest score wins. Example: a place just above the top galaxy makes the
    map taller (growth > 0), a place at the same distance on the left side, where the screen still has
    room, does not (growth 0): the left side wins.
    We try points on rings around every galaxy (72 directions, rings 0.5 r apart), AIR away from all others."""
    me = {"r": r}
    near = {t: w for t, w in sorted(ties.items()) if t in placed and w > 0}
    tw = sum(near.values())
    glow = lambda x, y, rr: (x - 1.15 * rr, y - 1.15 * rr, x + 1.15 * rr, y + 1.15 * rr)   # noqa: E731
    boxes = [glow(g["x"], g["y"], g["r"]) for g in placed.values()]
    f0 = frame_height(boxes)
    box = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    best = None
    for c in sorted(placed, key=lambda c: (-ties.get(c, 0), -placed[c]["r"], c)):
        g = placed[c]
        for ring in range(40):
            d = apart(g, me) + AIR + ring * 0.5 * r
            for k in range(72):
                a = 2 * math.pi * k / 72
                x, y = g["x"] + d * math.cos(a), g["y"] + d * math.sin(a)
                if any(math.hypot(x - h["x"], y - h["y"]) < apart(h, me) + AIR for h in placed.values()):
                    continue
                b = glow(x, y, r)
                grow = frame_height([box, b]) - f0
                score = (sum(w * math.hypot(x - placed[t]["x"], y - placed[t]["y"]) for t, w in near.items()) / tw
                         if tw else math.hypot(x - cx, y - cy)) + SPREAD * FRAME * grow
                if best is None or score < best[0] - 1e-9:
                    best = (score, x, y)
    return best[1], best[2]


def host_pairs(hosts):
    """The pairs of conferences held together that share an event (a workshop galaxy with two hosts):
    {frozenset((first host, second host)): (first host, second host)}."""
    return {frozenset((hs[0], hs.also)): (hs[0], hs.also) for w, hs in sorted(hosts.items())
            if getattr(hs, "also", None) is not None}


def touch_pairs(placed, pairs, size):
    """Two conferences held together (they share an event) touch each other: the second host galaxy is
    moved along the line between the centres until its edge touches the edge of the first one. Their
    shared event is then put where they touch, half in each (see nest_galaxies). Example: SEAA is moved
    to touch DSD, and the joint Work in Progress session lies half in DSD and half in SEAA.
    Returns the galaxies that moved."""
    moved = set()
    for h, h2 in pairs.values():
        if h not in placed or h2 not in placed:
            continue
        g, g2 = placed[h], placed[h2]
        dx, dy = g2["x"] - g["x"], g2["y"] - g["y"]
        d = math.hypot(dx, dy) or 1.0
        want = size[h] + size[h2]
        if abs(d - want) <= 1:          # touching already (positions are rounded to 0.1)
            continue
        g2["x"], g2["y"] = round(g["x"] + dx / d * want, 1), round(g["y"] + dy / d * want, 1)
        moved.add(h2)
    return moved


def push_free(placed, free, pairs=None, near=()):
    """Push galaxies apart until no two of them (with their glow) overlap; only the galaxies in `free`
    move. Two conferences held together (`pairs`, see host_pairs) only need not to overlap; those of `near`
    (pairs with a workshop in common, see together.py) are left as they are."""
    pairs = pairs or {}
    for step in range(5000):
        moved_g = False
        for a in sorted(placed):
            for b in sorted(placed):
                if a >= b or (a not in free and b not in free) or frozenset((a, b)) in near:
                    continue
                ga, gb = placed[a], placed[b]
                dx, dy = gb["x"] - ga["x"], gb["y"] - ga["y"]
                d = math.hypot(dx, dy)
                pair = frozenset((a, b)) in pairs
                need = ga["r"] + gb["r"] - 1 if pair else apart(ga, gb)
                if d >= need:
                    continue
                if d < 1e-6:
                    dx, dy, d = 1.0, 0.0, 1.0
                m = need - d + 1
                wa = 0.0 if a not in free else (1.0 if b not in free else gb["r"] ** 2 / (ga["r"] ** 2 + gb["r"] ** 2))
                ga["x"] = round(ga["x"] - dx / d * m * wa, 1); ga["y"] = round(ga["y"] - dy / d * m * wa, 1)
                gb["x"] = round(gb["x"] + dx / d * m * (1 - wa), 1); gb["y"] = round(gb["y"] + dy / d * m * (1 - wa), 1)
                moved_g = True
        if not moved_g:
            break


def lay_petals(placed, groups, area, own, core, hosts, common, many, pairs, old_gal, redo, room, move, settle, plans=(), fair=None):
    """Places and shapes for the conferences with common workshops and for the crowded hosts (`groups`, each laid out as one
    piece: see petals in together.py), and places for the workshops inside them. Changes `placed`.

    A group whose places of the last build are still good keeps them. Otherwise it is laid out again, near its old
    place, or takes the places of `plans` (see ready_plans); a host without room for its workshops grows by 3% and
    all is done again. Then the whole map makes
    room for the groups laid out again (see arrange).
    Returns {workshop: (x, y)} for the common workshops and those of the crowded hosts."""
    seated, fresh = {}, []
    for group in groups:
        shared = {w: hs for w, hs in common.items() if hs[0] in group}
        mine = [w for w in hosts if hosts[w][0] in group and w not in shared and getattr(hosts[w], "also", None) is None
                and hosts[w][0] in many]
        size = {h: area[h] for h in group}
        good = not settle and all(h in old_gal and h not in redo and "own" in old_gal[h] for h in group) and all(
            w in old_gal and abs(old_gal[w]["r"] - placed[w]["r"]) < 0.05
            and [move(c) for c in hosts_in(old_gal[w])] == list(hs) for w, hs in shared.items())
        have = {h: old_gal[h]["r"] * math.sqrt(old_gal[h]["core"][1]) for h in group} if good else {}
        fair_now = {h: max(size[h], (fair or {}).get(h, 0)) for h in group}      # (see fair_size in together.py)
        good = good and all(0.98 * size[h] <= have[h] <= max(ROOMY * size[h], 1.3 * fair_now[h]) for h in group)
        start = None
        plan = next((p for p in plans if set(p[0]) == set(group)), None) if not good else None
        if plan:
            have = {h: g["r"] * math.sqrt(g["core"][1]) for h, g in plan[0].items()}
            if all(0.98 * size[h] <= have[h] <= ROOMY * size[h] for h in group) and \
                    all(abs(placed[w]["r"] - plan[1][w]["r"]) < 0.05 for w in shared):
                size = have
            else:
                plan = None
        if not good and not plan:
            size = fair_now
        if good:
            size = have
            start = ({h: old_gal[h] for h in group}, {w: (old_gal[w]["x"], old_gal[w]["y"]) for w in shared})
        elif shared and not settle and all(h in old_gal and h not in redo and "own" in old_gal[h] for h in group):
            # the same conferences, but a new common workshop (or one that grew): start from the old places, the new
            # workshop between its conferences. Example: QCCC came to ICS and HPDC on 2026-12-22; from random places the
            # group of SC, HPDC, ICS, ACSOS and SASO came out worse than it was: SC over HPDC, SASO over ACSOS
            between = lambda hs: tuple(sum(old_gal[h][k] for h in hs) / len(hs) for k in "xy")       # noqa: E731
            start = ({h: old_gal[h] for h in group},
                     {w: (old_gal[w]["x"], old_gal[w]["y"]) if w in old_gal and [move(c) for c in hosts_in(old_gal[w])] == list(hs)
                      else between(hs) for w, hs in shared.items()})
        stay = {w: (old_gal[w]["x"], old_gal[w]["y"]) for w in mine if good and w in old_gal and move(old_gal[w].get("in", -1)) == hosts[w][0]
                and abs(old_gal[w]["r"] - placed[w]["r"]) < 0.05}
        for _ in range(40):
            if good:
                tops, shops = start
                tops = {h: {**{k: tops[h][k] for k in ("x", "y", "r", "core")}, "room": tops[h].get("room")} for h in tops}
            elif plan:
                tops, shops = {h: dict(g) for h, g in plan[0].items()}, {w: (g["x"], g["y"]) for w, g in plan[1].items()}
            elif shared:
                tops, shops = petals(size, {w: placed[w]["r"] for w in shared}, shared, begin=start)
            else:
                (h,), shops = group, {}
                x, y = (placed[h][k] for k in "xy") if h in placed else (0.0, 0.0)
                tops = {h: {"x": x, "y": y, "r": round(size[h] / math.sqrt(core[h][1]), 1), "core": core[h]}}
            start, crowd = (tops, shops), {}
            local = {**{w: placed[w] for w in hosts}, **{h: {"c": h, "own": own[h], **tops[h], **({"over": 1} if old_gal.get(h, {}).get("over") else {})} for h in group}}
            seats = dict(shops)
            for h in sorted(group & many, key=lambda h: (-tops[h]["r"], h)):
                spots = seat_workshops(h, local, hosts, stay, seats)
                if spots is None and stay:              # no room between the old ones: they make a little room
                    spots = seat_workshops(h, local, hosts, stay, seats, nudge=True)
                if spots is None and stay:              # still none: all of them get new places
                    spots = seat_workshops(h, local, hosts, {}, seats)
                if spots is None:
                    crowd[h] = True
                    break
                seats.update(spots)
            if not crowd:
                break
            good, stay, plan = False, {}, None
            for h in crowd:
                size[h] *= 1.03
        for h in group:
            placed[h] = local[h]
        seated.update(seats)
        if not good:
            fresh.append(group)
    if not fresh:
        return seated
    # the whole map: a petal is covered by seven circles along its length, its workshops that stick out by one each
    weight = lambda c: (placed[c]["r"] / 2000) ** 2                                                # noqa: E731
    bodies, member = {}, {}
    for k, group in enumerate(groups):
        discs = []
        for h in sorted(group):
            g = placed[h]
            t, wide = math.radians(g["core"][0]), g["core"][1]
            for u in (-0.84, -0.6, -0.3, 0.0, 0.3, 0.6, 0.84):
                q = g["r"] * wide * math.sqrt(1 - u * u) * 1.12
                discs.append((g["x"] + u * g["r"] * math.cos(t), g["y"] + u * g["r"] * math.sin(t), q + BETWEEN))
            discs += [(*seated[w], placed[w]["r"] + BETWEEN) for w in sorted(seated) if hosts[w][0] == h and hosts[w][1] < PART]
        # (a group with a new conference need not stay near its old place: it goes where the map stays about as wide as
        # a screen. Example: CVPR with NeurIPS, 2026-12-22; held at its place, the two made the map twice as high as wide)
        far = not settle and any(h not in old_gal for h in group)
        bodies[f"petals {k}"] = {"discs": discs, "turns": True, "hold": 4e-5 * sum(weight(h) for h in group) * (0.01 if far else 1),
                                  "new": not settle and group in fresh, "far": far}
        member[f"petals {k}"] = sorted(group)
    for c in sorted(c for c in placed if c not in hosts and not any(c in g for g in groups)):
        two = next((sorted(p) for p in pairs if c in p), [c])
        if c == two[0]:                                 # (two conferences held together move together)
            bodies[f"galaxy {c}"] = {"discs": [(placed[o]["x"], placed[o]["y"], 1.15 * room[o] + BETWEEN / 2) for o in two], "turns": False,
                                     "hold": 4e-4 * sum(weight(o) for o in two)}
            member[f"galaxy {c}"] = two
    for name, (cx, cy, dx, dy, turn) in arrange(bodies).items():
        goto = lambda x, y: (round(cx + dx + (x - cx) * math.cos(turn) - (y - cy) * math.sin(turn), 1),       # noqa: E731,B023
                             round(cy + dy + (x - cx) * math.sin(turn) + (y - cy) * math.cos(turn), 1))      # noqa: B023
        for c in member[name]:
            placed[c]["x"], placed[c]["y"] = goto(placed[c]["x"], placed[c]["y"])
            if name.startswith("petals"):
                placed[c]["core"] = [round((placed[c]["core"][0] + math.degrees(turn)) % 360, 1), *placed[c]["core"][1:]]
        for w in seated:
            if hosts[w][0] in member[name]:
                seated[w] = goto(*seated[w])
    return seated


def update_galaxies(people, edges, home, ids, saved, ties, hosts=None, members=None, settle=False, visitors=None):
    """Add new conferences to the universe WITHOUT moving the galaxies that are already there.

    In simple words: when a new conference comes, only its own galaxy is laid out (this is the slow
    part, and its time depends on the size of that conference only), and it is put into a free place
    near the galaxies it shares most people with. All other galaxies keep their places.
    A person new in an old galaxy (or one whose home changed) stands next to a co-author there,
    or near its edge. An old galaxy is laid out again (in its own place) only when more than
    REDO_SHARE of its people are new in it. `python3 tools/build_combined.py --layout` still lays out
    the whole universe again, for a "general clean-up" now and then.
    A workshop held inside a conference (`hosts`, see galaxy_hosts) moves with its host: the host
    gets room for it, and the workshop galaxy (its people as they were) is put into the host galaxy.
    `members`: galaxy -> number of all its people (also those who live in another galaxy and are shown
    here as copies): a galaxy laid out now is made big enough for its copies too (a small workshop whose
    authors mostly live in its host has few people of its own, see MIN_STEP).
    Conferences with common workshops stand next to each other, and every common workshop is one circle partly
    inside all of them (see common_workshops, together.py). When these places are not good any more (a new
    conference, a new common workshop, a conference that grew), they are worked out again: this may move galaxies.
    `settle`: work them out again in any case, and give the crowded hosts new sizes too.
    `visitors`: conference -> number of its people with those of its workshops: a conference laid out now gets a size in
    proportion to it (see fair_size in together.py); its people are moved apart evenly.
    Returns the positions and the galaxies."""
    old_ids = saved.get("confs") or ids     # files from before 2026-12-07 have no list: the order was the same as now
    index = {cid: i for i, cid in enumerate(ids)}
    move = lambda c: index.get(old_ids[c]) if 0 <= c < len(old_ids) else None   # noqa: E731
    old_home = {p: move(c) for p, c in saved["home"].items()}
    old_gal = {move(g["c"]): g for g in saved["galaxies"] if move(g["c"]) is not None}
    count = collections.Counter(home.values())
    # a small workshop where nobody is at home (everybody has more papers in other conferences) is a galaxy too:
    # it holds only copies. Example: the workshop "3D from a Single Image" (2015, one paper of five people)
    for c in sorted(members or ()):
        count.setdefault(c, 0)
    moved = [p for p in people if old_home.get(p) != home[p] or p not in saved["pos"]]
    moved_in, is_moved = collections.Counter(home[p] for p in moved), set(moved)
    redo = sorted(c for c in count if c not in old_gal or moved_in[c] > REDO_SHARE * count[c])
    pos = {p: saved["pos"][p] for p in people if p not in is_moved and home[p] not in redo}
    placed = {c: {"c": c, "x": old_gal[c]["x"], "y": old_gal[c]["y"], "r": old_gal[c]["r"]}
              for c in count if c in old_gal and c not in redo}
    tie = collections.Counter({(a, b): w for a, b, w in ties})
    local = {}
    mine, links = by_galaxy(people, edges, home, redo)
    for c in redo:
        local[c] = one_galaxy(mine[c], links[c])
        if members:
            at0, r0 = local[c] or ({}, 0)
            local[c] = (at0, max(r0, 30 + MIN_STEP * math.sqrt(members.get(c, 0))))
    hosts = {w: hs for w, hs in (hosts or {}).items() if w in count and hs[0] in count}
    size = {c: (local[c][1] if c in redo else old_gal[c]["r"]) for c in count}
    common = common_workshops(hosts)
    many = crowded(hosts, common)
    fair = {c: fair_size(n) for c, n in (visitors or {}).items() if c in count and c not in hosts}
    for c in redo:
        if c in fair and c not in many and not any(c in hs for hs in common.values()):
            f = max(1.0, fair[c] / math.sqrt(PLAIN) / size[c])
            local[c] = ({p: (x * f, y * f) for p, (x, y) in local[c][0].items()}, local[c][1] * f)
            size[c] = local[c][1]
    # a common workshop may be larger than its people need (see ready_plans); `need` is the radius that they need
    plans = ready_plans(common, ids)
    wide = {w: g["r"] for _, shops in plans for w, g in shops.items()}
    need = {w: size[w] if w in redo else old_gal[w].get("own", old_gal[w]["r"]) for w in common}
    thin = {w: g["thin"] for _, shops in plans for w, g in shops.items() if "thin" in g}      # (long and narrow, see long_oval)
    size.update({w: max(size[w], wide[w]) for w in need if w in wide and w not in thin})
    # (one that has this form already keeps its size: the whole group may have been enlarged after the search, see even_sizes)
    size.update({w: old_gal[w]["r"] if w in old_gal and old_gal[w].get("thin") == thin[w] else wide[w] for w in thin})
    # the galaxies that are laid like petals (see together.py): conferences with common workshops, and crowded hosts.
    # "own" in galaxies.json keeps the radius of the circle in which their people were laid out
    groups = components(common)
    groups += [{h} for h in sorted(many) if not any(h in g for g in groups)]
    petal = {h for g in groups for h in g}
    near = {frozenset((a, b)) for g in groups for a in g for b in g if a != b}
    own = {h: local[h][1] if h in redo else old_gal[h].get("own", old_gal[h]["r"]) for h in sorted(petal)}
    area = {h: petal_size(own[h], [(need.get(w, size[w]), 0.3 if w in common else hosts[w][1]) for w in sorted(hosts) if h in many
                                   and h in common.get(w, [hosts[w][0]]) and getattr(hosts[w], "also", None) is None])
            for h in own}
    seats = {w for w in hosts if w in common or (hosts[w][0] in many and getattr(hosts[w], "also", None) is None)}
    room = {c: outer_radius(c, size, hosts, seats) for c in count}
    # where a workshop sticks out of its host, it keeps a new galaxy away (at its place of the last build)
    stick = {w: {"c": w, "x": old_gal[w]["x"], "y": old_gal[w]["y"], "r": old_gal[w]["r"]} for w in sorted(seats)
             if w in old_gal and (w in common or hosts[w][1] < PART)}
    ties_of = collections.defaultdict(dict)         # galaxy -> its pairs in `tie` (as a dict: they keep their order)
    for a, b in tie:
        ties_of[a][(a, b)] = ties_of[b][(a, b)] = True
    for w in hosts:                       # a hosted workshop is put in at the end, after its host
        placed.pop(w, None)
        for a, b in list(ties_of[w]):
            t = b if a == w else a
            if t != hosts[w][0]:
                k = tuple(sorted((hosts[w][0], t)))
                ties_of[k[0]][k] = ties_of[k[1]][k] = True
                tie[k] += tie[(a, b)]
    for c in placed:
        placed[c]["r"] = round(room[c], 1)
    ready = {h: g for conferences, _ in plans for h, g in conferences.items()}
    for c in sorted(redo, key=lambda c: (-room[c], c)):     # big galaxies first, small ones find room around them
        if c in hosts:
            continue
        r = room[c]
        if c in old_gal:        # an old galaxy laid out again stays where it was
            placed[c] = {"c": c, "x": old_gal[c]["x"], "y": old_gal[c]["y"], "r": round(r, 1)}
            continue
        ties = {b if a == c else a: w for (a, b), w in tie.items() if c in (a, b)}
        if not placed:
            x, y = 0.0, 0.0
        elif c in ready:        # its place is known (see ready_plans): no long search
            x, y = ready[c]["x"], ready[c]["y"]
        else:
            x, y = free_spot(r, {**placed, **stick}, ties)
        placed[c] = {"c": c, "x": round(x, 1), "y": round(y, 1), "r": round(r, 1)}
    # (the petals get their places below, see lay_petals; here they only keep others away)
    # an old galaxy laid out again may have grown into a neighbour: push only the re-laid ones away
    # (and a host galaxy, which may have got a workshop inside)
    # (only a host that is new or whose own size changed: one that did not grow stays where it is. A new
    # workshop that sticks out of it looks for a free side of the host instead, see nest_galaxies. Example: AxC,
    # half of it outside its host, on 2026-12-22; before, such a workshop pushed the whole host away)
    free = set(redo) | {h for h, _ in hosts.values()
                        if h not in old_gal or abs(size[h] - old_gal[h]["r"]) > 0.05}
    free -= petal
    pairs = host_pairs(hosts)
    push_free(placed, free, pairs, near)
    # two conferences held together touch each other, and their shared event lies where they touch
    moved2 = touch_pairs(placed, pairs, size)
    if moved2:
        push_free(placed, moved2, pairs, near)
    for c in placed:
        placed[c]["r"] = round(size[c], 1)
        if c in own:
            placed[c]["own"] = round(own[c], 1)
            placed[c].pop("shape", None)
            placed[c].pop("free", None)
    for w in hosts:
        placed[w] = {"c": w, "x": 0.0, "y": 0.0, "r": round(size[w], 1)}
        if need.get(w, size[w]) < size[w] or w in thin:
            placed[w]["own"] = round(need[w], 1)
        if w in thin:
            placed[w]["thin"] = thin[w]
    # the shape of every galaxy follows its inner part, the biggest group of co-authors; it is kept ("core" in
    # galaxies.json) until the galaxy is laid out again
    core = {c: old_gal[c]["core"] for c in count if c not in redo and len(old_gal[c].get("core", ())) == 3}
    clubs = collections.defaultdict(Union)
    for a, b in sorted(edges):
        if home[a] == home[b] and home[a] not in core:
            clubs[home[a]].join(a, b)
    lives = collections.defaultdict(list)
    for p in sorted(home):
        if home[p] not in core:
            lives[home[p]].append(p)
    for c in sorted(c for c in count if c not in core):         # (one with copies only has nobody in `lives`)
        spot = local[c][0] if c in redo else pos
        found = collections.defaultdict(list)
        for p in lives[c]:
            if p in spot:
                found[clubs[c].find(p)].append(spot[p])
        core[c] = core_shape(max(found.values(), key=lambda v: (len(v), sorted(v))) if found else [])
    # a conference that came after 2026-12-22 and has no common workshops: round, oval or with several bulges ("free")
    free_form = {c: old_gal[c]["free"] for c in count if c not in redo and "free" in old_gal[c] and c not in petal}
    for c in redo:
        if c not in hosts and c not in petal and (c not in old_gal or "free" in old_gal[c]):
            club = collections.defaultdict(list)
            for p in lives[c]:
                club[clubs[c].find(p)].append(local[c][0][p])
            free_form[c] = free_shape(max(club.values(), key=lambda v: (len(v), sorted(v))) if club else [])
    seated = lay_petals(placed, groups, area, own, core, hosts, common, many, pairs, old_gal, set(redo), room, move, settle, plans, fair)
    for c in placed:                # its people fill its middle evenly, without an empty ring (see squeeze_hosts)
        if old_gal.get(c, {}).get("even"):
            placed[c]["even"] = 1
        if old_gal.get(c, {}).get("over"):
            placed[c]["over"] = 1
    for c in placed:
        if c in petal:
            core[c], size[c] = placed[c]["core"], placed[c]["r"]
    shops = {w: {"r": placed[w]["r"], "x": seated[w][0], "y": seated[w][1]} for w in common}
    for w in thin:
        turn, narrow = lies(placed, w, common[w][0])
        shops[w].update(thin=thin[w], turn=round(turn, 1), shape=[round(float(v), 3) for v in long_oval(turn, narrow)])
    poor = {w: min(part_inside({**placed[h], "shape": list(outline(core[h]))}, shops[w]) for h in hs) for w, hs in common.items()}
    if any(p < IN_MIN for p in poor.values()):
        print("WARNING: no good places for these workshops held with several conferences:",
              ", ".join(f"{ids[w]} ({p:.2f} inside)" for w, p in poor.items() if p < IN_MIN))
    at = lambda w, h: (round(old_gal[w]["x"] + placed[h]["x"] - old_gal[h]["x"], 1),            # noqa: E731
                       round(old_gal[w]["y"] + placed[h]["y"] - old_gal[h]["y"], 1))
    was_in = lambda w: w in old_gal and hosts[w][0] in old_gal and "in" in old_gal[w] and \
        move(old_gal[w]["in"]) == hosts[w][0] and abs(old_gal[w]["r"] - size[w]) < 0.05         # noqa: E731
    # the others: a workshop keeps its place when it was in the same host with the same share, and the host did not
    # grow; a new one (`new`) looks for a side of its host where it covers no other galaxy
    new = {w for w in hosts if w not in old_gal}
    stay = {w: at(w, hosts[w][0]) for w in hosts if w not in seats and was_in(w) and getattr(hosts[w], "also", None) is None
            and abs(old_gal[hosts[w][0]]["r"] - size[hosts[w][0]]) < 0.05 and old_gal[w]["share"] == round(hosts[w][1], 3)}
    for w, (x, y) in nest_galaxies(placed, hosts, [(a, b, n) for (a, b), n in sorted(tie.items())], stay, new, seated).items():
        placed[w]["x"], placed[w]["y"] = x, y
    lies_in = {w: hosts_in(inside(w, hosts, common)) for w in sorted(hosts)}
    for c in placed:
        placed[c]["core"] = core[c]
        if c in thin:
            placed[c]["turn"], placed[c]["shape"] = shops[c]["turn"], shops[c]["shape"]
        elif c in common:       # a common workshop lies across the line where two of its conferences meet
            a, b = (placed[h] for h in common[c][:2])
            placed[c]["turn"] = round(math.degrees(math.atan2(b["y"] - a["y"], b["x"] - a["x"])) % 360, 1)
            placed[c]["shape"] = [round(float(v), 3) for v in oval([placed[c]["turn"], *core[c][1:]])]
        elif c in petal:
            placed[c]["turn"], placed[c]["shape"] = core[c][0], [round(float(v), 3) for v in outline(core[c])]
        else:
            placed[c]["shape"], placed[c]["turn"] = stretched(
                core[c], placed[c], [placed[w] for w in lies_in if c in lies_in[w]], free_form.get(c))
            if c in free_form:
                placed[c]["free"] = free_form[c]
    # a kept galaxy that moved (a host, a workshop put into its host) takes its people along
    shift = {c: (placed[c]["x"] - old_gal[c]["x"], placed[c]["y"] - old_gal[c]["y"])
             for c in placed if c in old_gal and c not in redo}
    for p in pos:
        dx, dy = shift.get(home[p], (0, 0))
        if dx or dy:
            pos[p] = [round(pos[p][0] + dx, 1), round(pos[p][1] + dy, 1)]
    for c in redo:
        for p, (x, y) in local[c][0].items():
            pos[p] = [round(placed[c]["x"] + x, 1), round(placed[c]["y"] + y, 1)]
    # newcomers of the kept galaxies: next to a co-author of their galaxy, or near its edge
    nb = collections.defaultdict(list)
    for (a, b) in sorted(edges):
        nb[a].append(b)
        nb[b].append(a)
    for p in sorted(p for p in moved if p not in pos):
        h = int(hashlib.md5(p.encode()).hexdigest()[:8], 16)
        mate = next((q for q in nb[p] if home[q] == home[p] and q in pos), None)
        ang = (h % 3600) / 3600 * 2 * math.pi
        g = placed[home[p]]
        if mate:
            x, y = pos[mate][0] + 14 * math.cos(ang), pos[mate][1] + 14 * math.sin(ang)
        else:
            far = 0.9 * g.get("own", g["r"])
            x, y = g["x"] + far * math.cos(ang), g["y"] + far * math.sin(ang)
        pos[p] = [round(x, 1), round(y, 1)]
    order = sorted(placed, key=lambda c: (-placed[c]["r"], c))
    # (always in the same order of fields, so that a build without changes gives the same files)
    fields = ("c", "x", "y", "r", "own", "n", "in", "share", "in2", "ins", "core", "room", "free", "even", "over", "thin", "turn", "shape")
    full = {c: {**placed[c], "n": count[c], **inside(c, hosts, common)} for c in order}
    galaxies = [{k: full[c][k] for k in fields if full[c].get(k) is not None} for c in order]
    return pos, galaxies


def heart(pts):
    """The middle of the densest part of the people `pts` [(x, y)] of a galaxy: starting from the middle person, again
    and again the average of everyone within a quarter of the radius (1 = the whole galaxy)."""
    x, y = (sorted(p[i] for p in pts)[len(pts) // 2] for i in (0, 1))
    for reach in (0.4, 0.3) + (0.25,) * 20:
        near = [p for p in pts if math.hypot(p[0] - x, p[1] - y) < reach]
        if near:
            x, y = sum(p[0] for p in near) / len(near), sum(p[1] for p in near) / len(near)
    return complex(x, y)


def whole(q):
    """How far from the centre (1 = the edge) a person of a conference with "even" stands when the share q of its people stands nearer:
    equally dense nearly everywhere, a little denser in the middle, thinning out at the edge, so that there is no hard line."""
    return q ** 0.56 * (0.84 + 0.16 * q ** 8)


def nearer(spot):
    """{person: the share of the people in the same direction from the centre who stand nearer to it}. By direction, not for the whole
    circle at once: the big group of co-authors is not round, and beside its short sides an empty crescent would stay (AAAI, NeurIPS).
    The circle is cut into SIDES sectors, each looks at its neighbours too; a person between the middles of two sectors gets the
    mean of both, weighted, so that nobody jumps at a border."""
    side = {p: cmath.phase(z) / 2 / math.pi % 1 * SIDES for p, z in spot.items()}
    far = [[] for _ in range(SIDES)]
    for p, z in spot.items():
        for k in (-1, 0, 1):
            far[(int(side[p]) + k) % SIDES].append(abs(z))
    for f in far:
        f.sort()
    out = {}
    for p, z in spot.items():
        i, t = divmod(side[p] - 0.5, 1)
        out[p] = sum(w * (bisect.bisect_left(f, abs(z)) + bisect.bisect_right(f, abs(z)) + 1) / 2 / (len(f) + 1)
                     for w, f in ((1 - t, far[int(i) % SIDES]), (t, far[(int(i) + 1) % SIDES])))
    return out


def evenly(g, a):
    """The direction a (in radians) in a round galaxy -> the direction in the oval of g, so that people who stood evenly in the
    circle stand evenly in the oval too: without this they would crowd at its two flat sides."""
    turn, wide = math.radians(g["core"][0]), g["core"][1]
    return turn + math.atan2(wide * math.sin(a - turn), math.cos(a - turn))


def squeeze_hosts(pos, home, galaxies):
    """The people of a galaxy were laid out in a circle; here they are brought into its outline (`shape`, an oval, see
    together.py): everyone comes nearer to the centre by as much as the edge does in that direction.
    The dense group of a conference is put in the middle of its oval (the owner's wish of 2026-12-22, about CVPR): the
    whole circle is shifted smoothly so that `heart` comes to the centre and the rim stays the rim (a Moebius map).
    A host galaxy with many workshops inside keeps its own people in the middle, inside the ring of its workshops:
    an oval of the same form, but smaller. Without this the host's people under the workshops would be pushed
    out of them by clear_workshops, and many would end up outside the galaxy, alone.
    Example: DATE: its people fill an oval 0.7 times as long and as wide as the galaxy, the workshops lie around it.
    "even" in galaxies.json: the people of this conference fill its free middle evenly, the guests among them, so that there is
    no empty ring between a dense heart and a rim (the owner's wish of 2026-12-29, about CVPR); a little denser in the middle.
    "over": its people may stand where the empty tips of its neighbours reach over it (nobody of the neighbours lives there): the wish
    of 2026-12-29 about IJCAI, whose people were pressed into a small spot between two empty ends of their own galaxy.
    Only the positions shown are changed; data/galaxies.json keeps the layout itself.
    Returns the new positions and {galaxy: the size of its free middle, compared with the whole galaxy}."""
    out, middle = dict(pos), {}
    lives = collections.defaultdict(list)
    for p in pos:
        lives[home[p]].append(p)
    ins = collections.Counter(g["in"] for g in galaxies if "in" in g and "ins" not in g and "in2" not in g)
    for g in galaxies:
        mine = lives[g["c"]]
        far = max([math.hypot(pos[p][0] - g["x"], pos[p][1] - g["y"]) for p in mine] + [g.get("own", g["r"])])
        spot = {p: complex(pos[p][0] - g["x"], pos[p][1] - g["y"]) / far for p in mine}
        if "in" not in g and mine:
            c = heart([(z.real, z.imag) for z in spot.values()])
            spot = {p: (z - c) / (1 - c.conjugate() * z) for p, z in spot.items()}
            if "even" in g:
                # the layout puts people without co-authors on the rim of the circle, away from the big group: here they stand
                # anywhere among the others, those who stood together (a small group of co-authors) still together
                for p, z in spot.items():
                    if abs(z) > RIM:
                        k = round(cmath.phase(z) / 2 / math.pi * 1500)
                        h = int(hashlib.md5(f"{g['c']}/{k}".encode()).hexdigest()[:8], 16)
                        spot[p] = z - cmath.rect(1, k * 2 * math.pi / 1500) + cmath.rect(0.98 * math.sqrt((h // 3600 % 1000) / 1000), h % 3600 * math.pi / 1800)
            if "free" in g or "even" in g:
                # spread more evenly: halfway between the distance from the centre and the distance the person would
                # have if all stood equally close together (then half of the area holds half of the people)
                order = sorted(spot, key=lambda p: (abs(spot[p]), p))
                near = nearer(spot) if "even" in g else {}
                for n, p in enumerate(order):
                    d = abs(spot[p])
                    if d > 1e-9:
                        spot[p] *= whole(near[p]) / d if "even" in g else 1 - EVEN + EVEN * math.sqrt((n + 0.5) / len(order)) / d
        k, in_ = 1.0, live_in(g)            # (where its people live: usually the same oval as g, smaller; see people_room)
        if ins[g["c"]] > CROWD and "own" in g:
            # how far in do the workshops inside come? (24 points round each of them)
            free = 1.0
            for w in galaxies:
                if g["c"] in hosts_in(w):
                    for a in (2 * math.pi * i / 24 for i in range(24)):
                        far = (edge(w, math.cos(a), math.sin(a)) if "thin" in w else w["r"]) + 40
                        dx, dy = w["x"] + far * math.cos(a) - in_["x"], w["y"] + far * math.sin(a) - in_["y"]
                        d = math.hypot(dx, dy) or 1.0
                        free = min(free, d / edge(in_, dx / d, dy / d))
            for o in [] if "over" in g else galaxies:          # nobody stands in a belt where another conference overlaps this one
                if o is not g and "own" in o and "in" not in o and math.hypot(o["x"] - g["x"], o["y"] - g["y"]) < o["r"] + g["r"]:
                    for x, y in overlap(g, o):
                        dx, dy = x - in_["x"], y - in_["y"]
                        d = math.hypot(dx, dy) or 1.0
                        free = min(free, 0.98 * d / edge(in_, dx / d, dy / d))
            middle[g["c"]] = k = free
        for p, z in spot.items():
            d = abs(z) or 1.0
            if "even" in g:
                z = d * cmath.rect(1, evenly(in_, cmath.phase(z)))
            f = k * edge(in_, z.real / d, z.imag / d)
            out[p] = [round(in_["x"] + z.real * f, 1), round(in_["y"] + z.imag * f, 1)]
    return out, middle


def pull_lonely(pos, copies, home, galaxies):
    """A circle far from everyone else of its galaxy, or outside its galaxy (no co-author there, put by the layout or as a copy
    at an empty place) is pulled towards the middle of its galaxy until it stands among the others.
    "Far" = its nearest neighbour is more than 3 times as far as usual in that galaxy (the median distance
    to the nearest neighbour) and more than 80. It walks in steps of half that usual distance and stops
    where its nearest neighbour is at most twice the usual distance, not on top of anyone and not under a
    workshop inside the galaxy. Only the positions shown are changed; data/galaxies.json keeps the layout.
    Returns the new positions; the copies are moved in place."""
    out = dict(pos)
    gal = {g["c"]: g for g in galaxies}
    inner = collections.defaultdict(list)
    for g in galaxies:
        for h in hosts_in(g):
            inner[h].append(g)
    pts = collections.defaultdict(list)          # galaxy -> [(key, x, y)]; key = person or (person, index)
    for p in sorted(pos):
        pts[home[p]].append((p, *out[p]))
    for p in sorted(copies):
        for i, cp in enumerate(copies[p]):
            pts[cp[0]].append(((p, i), cp[1], cp[2]))
    for c in sorted(pts):
        if c not in gal:
            continue
        g, S = gal[c], 60.0
        grid = collections.defaultdict(list)
        for k, x, y in pts[c]:
            grid[(int(x // S), int(y // S))].append((k, x, y))

        def nearest(x, y, me, reach):
            n = int(reach // S) + 1
            gx, gy, best = int(x // S), int(y // S), float("inf")
            for ring in range(n + 1):             # the square of cells around the circle, then the next one...
                for a in range(-ring, ring + 1):
                    for b in range(-ring, ring + 1) if abs(a) == ring else (-ring, ring):
                        for k, x1, y1 in grid.get((gx + a, gy + b), ()):
                            if k != me:
                                best = min(best, math.hypot(x1 - x, y1 - y))
                if best <= ring * S:              # everything further out is at least that far
                    break
            return best
        nn = sorted(min(nearest(x, y, k, 240), 240) for k, x, y in pts[c])
        usual = max(nn[len(nn) // 2], 10.0)
        for k, x, y in list(pts[c]):
            outside = not holds(g, x, y)                              # also a circle outside its galaxy
            if not outside and nearest(x, y, k, max(3 * usual, 80)) <= max(3 * usual, 80):
                continue
            dx, dy = g["x"] - x, g["y"] - y
            d = math.hypot(dx, dy)
            if d < 1:
                continue
            step, nx, ny = usual / 2, x, y
            # (only the workshops that the way to the middle comes near to: NeurIPS has 255 of them)
            shops = [o for w in inner[c] if abs((w["x"] - x) * dy - (w["y"] - y) * dx) / d < w["r"] + 16 for o in body(w)]
            for _ in range(int(d / step)):
                nx, ny = nx + dx / d * step, ny + dy / d * step
                if any(math.hypot(nx - a, ny - b) < q + 15 for a, b, q in shops):
                    continue
                m = nearest(nx, ny, k, 2 * usual)
                if 0.5 * usual <= m <= 2 * usual and holds(g, nx, ny):
                    break
            else:
                continue                      # nowhere better: stays
            nx, ny = round(nx, 1), round(ny, 1)
            grid[(int(x // S), int(y // S))].remove((k, x, y))
            grid[(int(nx // S), int(ny // S))].append((k, nx, ny))
            if isinstance(k, tuple):
                copies[k[0]][k[1]][1:] = [nx, ny]
            else:
                out[k] = [nx, ny]
    return out


def clear_workshops(pos, copies, home, galaxies):
    """Where a workshop galaxy lies inside its host galaxy, the host's circles must not lie under the workshop's.
    So the host's people near the workshop are moved out of it, along the line from the workshop's centre:
    everyone of the host within the distance `outer` of that centre is squeezed into the ring between `inner`
    (just outside the workshop) and `outer`, keeping his or her direction and order. People further away do
    not move. Example: RM (radius 750) inside ISMVL: a person of ISMVL 300 from the centre of RM moves to
    about 960 from it, a person at 1200 moves only a little.
    Only the positions shown are changed; data/galaxies.json keeps the layout itself.
    Returns the new positions; the copies (people of other galaxies shown in the host) are moved in place."""
    out = dict(pos)
    # with two workshops in one host, moving circles out of one may move some under the other:
    # a few rounds settle it
    nested = [g for g in galaxies if "in" in g]
    gal = {g["c"]: g for g in galaxies}
    # who has a circle in each galaxy: at home, or as a copy (every circle moves on its own)
    lives, guests = collections.defaultdict(list), collections.defaultdict(list)
    for p in pos:
        lives[home[p]].append(p)
    for cps in copies.values():
        for cp in cps:
            guests[cp[0]].append(cp)
    # the circles of a host in one table (its people, then the copies), so that those near a workshop are found at once
    at = {hc: np.array([out[p] for p in lives[hc]] + [cp[1:3] for cp in guests[hc]], dtype=float).reshape(-1, 2)
          for hc in sorted({hc for g in nested for hc in hosts_in(g)})}
    quiet = 0                               # workshops in a row that had nothing to move
    for rnd, g in [(rnd, g) for rnd in range(8) for g in nested]:
        if quiet > 2 * len(nested):         # a whole round without a move: the next ones would be the same
            break
        quiet += 1
        wx, wy = g["x"], g["y"]
        hs = dict.fromkeys(hosts_in(g))     # a workshop lying in several conferences clears all of them
        inner = g["r"] + 15
        outer = inner + max(0.6 * g["r"], 200)
        # only the workshops near this one can be in the way (CVPR has 312 of them: 12 minutes became seconds)
        others = {hc: [(a, b, q + 15) for o in nested if hc in hosts_in(o)
                       and math.hypot(o["x"] - wx, o["y"] - wy) < o["r"] + 15 + outer + 1 for a, b, q in body(o)] for hc in hs}

        def ring(ux, uy):
            """`inner` and `outer` in the direction (ux, uy): a long narrow workshop reaches further one way than the other."""
            if "thin" not in g:
                return inner, outer
            near = edge(g, ux, uy) + 15
            return near, near + max(0.6 * g["r"] * g["thin"][1], 200)

        def move(x, y, hc, rnd=rnd):
            dx, dy = x - wx, y - wy
            d = math.hypot(dx, dy)
            if d < 1e-6:
                dx, dy, d = 1.0, 0.0, 1.0
            inner, outer = ring(dx / d, dy / d)
            if d >= (outer if rnd == 0 else inner):      # later rounds: only circles still under it
                return None
            nd = inner + d * (outer - inner) / outer
            # not under another workshop of the same host, and not out of the host either:
            # turn a little (first to one side, then to the other) until the spot is free
            a0 = math.atan2(dy, dx)
            hg = gal[hc]                    # the galaxy the circle belongs to
            best, nd0 = None, nd - inner
            for k in range(72):
                a = a0 + (k + 1) // 2 * (1 if k % 2 else -1) * math.radians(5)
                if "thin" in g:                          # (a long one: its edge is at another distance there)
                    nd = nd0 + ring(math.cos(a), math.sin(a))[0]
                x1, y1 = wx + nd * math.cos(a), wy + nd * math.sin(a)
                if not holds(hg, x1 + 15 * (x1 - hg["x"]) / hg["r"], y1 + 15 * (y1 - hg["y"]) / hg["r"]):
                    continue
                if any(math.hypot(x1 - ox, y1 - oy) < o_r for ox, oy, o_r in others[hc]):
                    continue
                best = (x1, y1)
                break
            if best is None:        # no free spot around this workshop: as before, straight out
                best = (wx + dx / d * nd, wy + dy / d * nd)
            return [round(best[0], 1), round(best[1], 1)]
        for hc in hs:
            here = np.hypot(at[hc][:, 0] - wx, at[hc][:, 1] - wy) < (outer if rnd == 0 else inner) + 1
            for i in np.flatnonzero(here).tolist():
                n = i - len(lives[hc])
                p, cp = (lives[hc][i], None) if n < 0 else (None, guests[hc][n])
                m = move(*(out[p] if cp is None else cp[1:3]), hc)
                if m:
                    quiet = 0
                    at[hc][i] = m
                    if cp is None:
                        out[p] = m
                    else:
                        cp[1], cp[2] = m
    return out


def galaxy_ties(people, items, papers_of, talks_of):
    """How strongly two galaxies are tied: the number of people who took part in both conferences
    (papers, posters or talks), the same number the page shows on the bridges between galaxies.
    Galaxies that share many people are placed near each other."""
    tie = collections.Counter()
    for p in people:
        cs = sorted({items[k]["c"] for k in papers_of[p] + talks_of[p]})
        tie.update((a, b) for i, a in enumerate(cs) for b in cs[i + 1:])
    return [(a, b, w) for (a, b), w in sorted(tie.items())]

def galaxy_copies(people, items, papers_of, talks_of, home, pos, galaxies, middle=None):
    """A person who took part in several conferences is shown in EVERY galaxy where he or she has
    papers or talks: the circle in the home galaxy, and a copy in each other one. Clicking any copy
    chooses the person. Inside a galaxy the lines are the joint papers of that conference.

    A copy stands next to the co-authors of that conference who live there (at the middle of them),
    or, with none, near the edge of the galaxy. Places are worked out from the positions of the
    people, so they need no stored layout and stay the same from build to build.
    Returns {person: [[conference, x, y], ...]}."""
    gal = {g["c"]: g for g in galaxies}
    living = collections.Counter(home.values())
    guests = collections.defaultdict(list)        # a galaxy of a few guests, where at most one person lives -> the guests: they stand on a ring
    inner = collections.defaultdict(list)         # galaxy -> workshop galaxies inside it
    for g in galaxies:
        for h in hosts_in(g):
            inner[h].append(g)
    taken = collections.defaultdict(set)          # galaxy -> occupied cells of a 12 x 12 grid
    cell = lambda x, y: (int(x // 12), int(y // 12))   # noqa: E731
    for p, (x, y) in pos.items():
        taken[home[p]].add(cell(x, y))
    near = collections.defaultdict(lambda: collections.defaultdict(set))   # person -> conference -> co-workers
    for k in {k for p in people for k in papers_of[p] + talks_of[p]}:
        it = items[k]
        for a in it["uniq"]:
            near[a][it["c"]].update(b for b in it["uniq"] if b != a)
    for p in sorted(people):
        for c in set(near[p]) - {home[p]}:
            if living[c] <= 1:
                guests[c].append(p)
    guests = {c: ps for c, ps in guests.items() if len(ps) <= 12}
    out = {}
    for p in sorted(people):
        confs = sorted(set(near[p]) - {home[p]})
        for c in confs:
            g = gal.get(c)
            if not g:
                continue
            if c in guests:     # next to one another they would lie on top of each other
                a = 2 * math.pi * guests[c].index(p) / len(guests[c])
                rim = 0.62 * edge(g, math.cos(a), math.sin(a))
                out.setdefault(p, []).append([c, round(g["x"] + rim * math.cos(a), 1), round(g["y"] + rim * math.sin(a), 1)])
                continue
            h = int(hashlib.md5(f"{p}/{c}".encode()).hexdigest()[:8], 16)
            mates = [pos[q] for q in sorted(near[p][c]) if home[q] == c]
            if not mates:       # no co-author lives here: then next to the copies of co-authors already put here
                # (the first of them only: the middle of two copies far apart could be an empty place)
                mates = [xy for q in sorted(near[p][c]) for c2, *xy in out.get(q, []) if c2 == c][:1]
            ws = sorted((-len(near[p][w["c"]]), w["c"]) for w in inner.get(c, ()) if w["c"] in near[p])
            if mates:
                x0, y0 = sum(m[0] for m in mates) / len(mates), sum(m[1] for m in mates) / len(mates)
                # co-authors far apart: their middle may be an empty place, so stand next to the one nearest to it
                if max(math.hypot(m[0] - x0, m[1] - y0) for m in mates) > 120:
                    x0, y0 = min(mates, key=lambda m: (math.hypot(m[0] - x0, m[1] - y0), m[0], m[1]))[:2]
                r0 = 16
            elif ws and c in (middle or {}):
                # alone in a host full of workshops, but he or she took part in one of them: at the edge of
                # the host's own people, on the side facing that workshop (the one with most co-workers)
                w, g = gal[ws[0][1]], live_in(g)
                a = math.atan2(w["y"] - g["y"], w["x"] - g["x"]) + ((h % 1000) / 1000 - 0.5) * 0.5
                rim = 0.93 * middle[c] * edge(g, math.cos(a), math.sin(a)) * (whole((h // 1000 % 1000) / 1000) if "even" in gal[c] else 1)
                x0, y0 = g["x"] + rim * math.cos(a), g["y"] + rim * math.sin(a)
                r0 = 8
            elif ws:
                # alone here, but he or she also took part in a workshop inside this galaxy: next to that
                # workshop (the one with most co-workers), on its side facing the middle of the galaxy
                w = gal[ws[0][1]]
                dx, dy = g["x"] - w["x"], g["y"] - w["y"]
                d = math.hypot(dx, dy) or 1.0
                a = math.atan2(dy, dx) + ((h % 1000) / 1000 - 0.5) * 1.6     # spread over about 90 degrees
                far = (edge(w, math.cos(a), math.sin(a)) if "thin" in w else w["r"]) + 30
                x0, y0 = w["x"] + far * math.cos(a), w["y"] + far * math.sin(a)
                r0 = 8
            elif "thin" in g:
                # a long narrow workshop (see long_oval): few people live there, so the copies fill it evenly, not only its edge
                a, rim, turn = (h % 3600) / 3600 * 2 * math.pi, 0.9 * g["r"] * math.sqrt((h // 3600 % 1000) / 1000), math.radians(g["turn"])
                u, v = rim * math.cos(a), rim * math.sin(a) * g["thin"][1]
                x0, y0 = g["x"] + u * math.cos(turn) - v * math.sin(turn), g["y"] + u * math.sin(turn) + v * math.cos(turn)
                r0 = 8
            else:
                # near the edge of the galaxy (of its free middle, when it holds many workshops),
                # turned a little where that spot lies under a workshop inside it
                # ("even": anywhere in the middle, not only at its edge)
                part = whole((h // 3600 % 1000) / 1000) if "even" in g else 1
                a, g = (h % 3600) / 3600 * 2 * math.pi, live_in(g)
                if "even" in gal[c]:
                    a = evenly(g, a)
                for k in range(72):
                    rim = (0.93 * middle[c] if c in (middle or {}) else 0.88) * edge(g, math.cos(a), math.sin(a)) * part
                    x0, y0 = g["x"] + rim * math.cos(a), g["y"] + rim * math.sin(a)
                    if not any(math.hypot(x0 - u, y0 - v) < q + 15 for w in inner.get(c, ()) for u, v, q in body(w)):
                        break
                    a += math.radians(5)
                r0 = 8
            # walk out on a small spiral until the spot is free
            a0 = (h % 360) / 360 * 2 * math.pi
            for step in range(400):
                rr, a = r0 + 3 * step, a0 + 0.7 * step
                x, y = x0 + rr * math.cos(a), y0 + rr * math.sin(a)
                if cell(x, y) not in taken[c]:
                    break
            taken[c].add(cell(x, y))
            out.setdefault(p, []).append([c, round(x, 1), round(y, 1)])
    return out


def js(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def write_split(docs, atlas):
    """Write the universe in parts, so that a phone does not load everybody to see the map.

    docs/atlas.js            the index: conferences, meetings, galaxies, the numbers of the start card, and
                             where the parts are (no people, no papers)
    docs/parts/<id>.json.gz  one conference: its papers, the people who took part in it (each with only the
                             papers of this conference)
    docs/parts/<id>.webp     the far picture of its galaxy (dots and lines, white on transparent), shown
                             before the part is loaded
    docs/parts/names.json.gz every name (for the search box), loaded at the first search
    docs/parts/people/<n>.json.gz a people pack: PACK people near each other on the map, with all their papers and
                             everybody on them, so a person can be shown at once (pk = the pack of a person)
    Every person and paper keeps its number of the whole atlas, so the page can put any set of parts
    together and gets exactly the atlas it would get from one big file."""
    from PIL import Image, ImageDraw            # pip install pillow (only for the far pictures)
    P, PP, confs = atlas["people"], atlas["papers"], atlas["conferences"]
    talk = lambda q: q["k"] not in WORK_KINDS                                   # noqa: E731
    parts_dir = docs / "parts"
    parts_dir.mkdir(exist_ok=True)
    pack_dir = parts_dir / "people"
    pack_dir.mkdir(exist_ok=True)
    before = {f for d in (parts_dir, pack_dir) for f in d.iterdir() if f.suffix in (".js", ".gz")}
    for old in parts_dir.iterdir():
        if old.suffix == ".webp":
            old.unlink()
    cs_of = [sorted({PP[k]["c"] for k in q["p"]}) for q in P]
    deg = collections.Counter()                 # co-authors in the whole atlas
    for a, b, _w in atlas["edges"]:
        deg[a] += 1
        deg[b] += 1
    # what the page counts for a person over the whole atlas, so it is right before all parts are loaded:
    # papers, posters, talks (not chairs), works as first author, works, items, first year, co-authors
    # and, only for a person who has some: industry papers, demonstrations, journal papers (OTHER_WORK)
    totals = []
    for i, q in enumerate(P):
        ks = q["p"]
        totals.append([sum(1 for k in ks if PP[k]["k"] == "paper"), sum(1 for k in ks if PP[k]["k"] == "poster"),
                       sum(1 for k in ks if talk(PP[k]) and PP[k]["k"] != "session"),
                       sum(1 for k in ks if not talk(PP[k]) and PP[k]["a"][0] == i), sum(1 for k in ks if not talk(PP[k])),
                       len(ks), min((PP[k]["y"] for k in ks), default=0), deg[i]])
        other = [sum(1 for k in ks if PP[k]["k"] == kind) for kind in OTHER_WORK]
        if any(other):
            totals[-1] += other
    order = sorted(range(len(P)), key=lambda i: (P[i].get("h", 0), morton(P[i]["x"], P[i]["y"]), i))
    pack_of = [0] * len(P)
    for n, i in enumerate(order):
        pack_of[i] = n // PACK
    web = {(w["c"], w["n"]): w["web"] for w in atlas["workshops"]}     # the address of a meeting
    files = {}
    packing = {}                                # the packed files of this build: path -> the job that writes it
    pool = concurrent.futures.ThreadPoolExecutor(os.cpu_count())    # packing 500 pictures is the slowest step
    gal = {g["c"]: g for g in atlas.get("galaxies") or []}
    of_conf = collections.defaultdict(list)     # conference -> its papers
    for k, q in enumerate(PP):
        of_conf[q["c"]].append(k)
    for c, conf in enumerate(confs):
        ks = of_conf[c]
        part = piece(c, ks, P, PP, cs_of, totals, talk, pack_of)
        who = [i for i, _q in part["people"]]
        ed = dict(sorted(links_in(ks, PP, talk).items()))
        name = conf["id"]
        src, size = pack(parts_dir / f"{name}.json.gz", js(columns(part, web)), pool, packing)
        entry = {"js": src, "bytes": size, "people": len(who),
                 "papers": sum(1 for k in ks if PP[k]["k"] == "paper"), "works": sum(1 for k in ks if not talk(PP[k]))}
        g = gal.get(c)
        if g:
            entry["far"] = pool.submit(save_picture, parts_dir / f"{name}.webp",
                                       far_picture(g, c, P, PP, ks, ed, Image, ImageDraw))
        files[c] = entry
    for entry in files.values():
        if "far" in entry:
            entry["far"] = entry["far"].result()
    # people packs: to show one person, the page needs this person's papers and co-authors, not whole
    # conferences. A pack holds PACK people who are near each other on the map (co-authors mostly are),
    # all their papers and everybody on them.
    members = [order[n:n + PACK] for n in range(0, len(order), PACK)]
    packs = []
    for b, mem in enumerate(members):
        kset = {k for i in mem for k in P[i]["p"]}
        body = js(columns(piece("p" + str(b), sorted(kset), P, PP, cs_of, totals, talk, pack_of, slim=set(mem)), web))
        packs.append(pack(pack_dir / f"{b}.json.gz", body, pool, packing)[0])
    # every name, for the search box (and for an address that names a person): number = place in this list
    # (columns too: id null = plain_id of the name; w works, n items, pk people pack;
    # mb: groups of people who are perhaps one person, as places in this list)
    names = {"v": 2, "id": [None if q["id"] == plain_id(q["name"]) else q["id"][7:] for q in P], "name": [q["name"] for q in P],
             "al": [q["al"] or None for q in P], "w": [t[4] for t in totals], "n": [len(q["p"]) for q in P], "pk": pack_of, "mb": atlas.get("maybe", [])}
    names_src = pack(parts_dir / "names.json.gz", js(names), pool, packing)[0]
    for job in packing.values():
        job.result()
    pool.shutdown()
    for old in before - set(packing):           # parts of a conference or a pack that is no longer there
        old.unlink()
    index = {k: v for k, v in atlas.items() if k not in ("people", "papers", "edges", "maybe")}
    index.update({"people": [], "papers": [], "edges": [],
                  "split": {"np": len(P), "nk": len(PP), "years": [min(q["y"] for q in PP), max(q["y"] for q in PP)],
                            "parts": {str(c): f for c, f in files.items()},
                            "names": names_src,
                            "packs": packs,
                            "summary": start_numbers(atlas, totals, cs_of, pack_of)}})
    (docs / "atlas.js").write_text("window.ATLAS = " + js(index) + ";\n", encoding="utf-8")


def pack(path, body, pool, jobs):
    """Write a part packed with gzip (about 4 times smaller; the page unpacks it) and return its address and its
    unpacked size. A file that holds the same text already stays as it is: another version of the packing library
    may pack the same text into other bytes, and the committed files must not change without a reason."""
    data = body.encode("utf-8")

    def write():
        try:
            if gzip.decompress(path.read_bytes()) == data:
                return
        except (OSError, EOFError, zlib.error):         # not there yet, or damaged
            pass
        path.write_bytes(gzip.compress(data, 6, mtime=0))
    jobs[path] = pool.submit(write)
    where = f"parts/{path.parent.name + '/' if path.parent.name != 'parts' else ''}{path.name}"
    return f"{where}?v={hashlib.md5(data).hexdigest()[:10]}", len(data)


PACK = 600          # people per people pack (docs/parts/people/<n>.json.gz)


SLIM = ("why", "dblp", "orcid", "aff")     # not needed to draw a co-author who is not chosen


def morton(x, y):
    """A number that keeps points near each other on the map near each other in a list (Z-order curve)."""
    xi, yi, z = int(x + 2 ** 19) & 0xFFFFF, int(y + 2 ** 19) & 0xFFFFF, 0
    for b in range(20):
        z |= ((xi >> b) & 1) << (2 * b + 1) | ((yi >> b) & 1) << (2 * b)
    return z


def piece(c, ks, P, PP, cs_of, totals, talk, pack_of, slim=None):
    """A part of the universe: the papers ks, everybody on them (each with only the papers among ks, the
    numbers of the whole atlas and the number of his or her people pack), and the co-author links of
    these papers. slim: a people pack, where only its own people come with everything (sl = slim)."""
    kset = set(ks)
    who = sorted({a for k in ks for a in PP[k]["a"]} | {r[0] for k in ks for r in PP[k].get("r", [])})
    met = collections.defaultdict(set)          # person -> the conferences of his or her papers in this part
    for k in ks:
        for a in PP[k]["a"]:
            met[a].add(PP[k]["c"])

    def person(i):
        q = dict(P[i], p=[k for k in P[i]["p"] if k in kset], sv=len(cs_of[i]), t=totals[i], pk=pack_of[i])
        whole = slim is not None and i in slim
        if not whole and "cp" in q:             # the circles in galaxies of other conferences come with their parts
            q["cp"] = [x for x in q["cp"] if x[0] in met[i]]
        if len(cs_of[i]) > 1:                   # topics of all the person's papers: topic, number, topic, number...
            n = collections.Counter(PP[k]["tp"] for k in P[i]["p"] if "tp" in PP[k])
            q["tm"] = [v for x in sorted(n.items()) for v in x]
        if slim is not None and not whole:
            for f in SLIM:
                q.pop(f, None)
            q["sl"] = 1
        return q
    return {"c": c,
            "people": [[i, person(i)] for i in who],
            "papers": [[k, PP[k]] for k in ks]}


def links_in(ks, PP, talk):
    """The co-author links of these papers: {(person, person): joint works}."""
    ed = collections.Counter()
    for k in ks:
        if not talk(PP[k]):
            a = PP[k]["a"]
            ed.update((min(x, y), max(x, y)) for n, x in enumerate(a) for y in a[n + 1:] if x != y)
    return ed


def plain_id(name):
    """The id most people have: their name in small letters. The page works it out by the same rule."""
    return "person:" + re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def columns(part, web):
    """A part as it is written: not person after person, but column after column (all names, all x, all y...).
    Values of one kind next to each other pack much better: with what is left out here, a part is half as big.
    The page (columns() in docs/index.html) and read_part() put the same part together again.

    {"v": 2, "c": the conference (or "p<n>", a people pack),
     "i": numbers of the people, each as the step from the one before; "own": places of the people who come with
          everything (left out: all of them); "P": {field: column}; "D": {field: column, only for the own ones};
     "j": numbers of the papers, as steps; "K": {field: column}}
    A column is a list, or one value when all are the same; a column of nothing is left out; null = no value.
    In "a" and "r" a person is his or her place in this part, a small number. Left out, because the page can work it
    out: the papers of a person, an id made from the name (plain_id), the address of a meeting (web)."""
    ids, ks = [i for i, _ in part["people"]], [k for k, _ in part["papers"]]
    P, K = [q for _, q in part["people"]], [q for _, q in part["papers"]]
    at = {i: n for n, i in enumerate(ids)}
    on = collections.defaultdict(list)
    for k, q in part["papers"]:
        for a in dict.fromkeys(q["a"] + [r[0] for r in q.get("r", [])]):
            on[a].append(k)
    assert all(q["p"] == on[i] for i, q in part["people"]), "a person has other papers than the part"
    assert all(q["u"] == web[q["c"], q["n"]] for q in K), "a paper has another address than its meeting"

    def table(**cols):
        out = {}
        for f, v in cols.items():
            v = [None if x in ([], "") else x for x in v]
            if v and not isinstance(v[0], list) and all(x == v[0] for x in v):
                v = v[0]
            if v is not None and v != []:
                out[f] = v
        return out

    def field(rows, f):
        return [q.get(f) for q in rows]
    steps = lambda v: [b - a for a, b in zip([0] + v, v)]                       # noqa: E731
    own = [n for n, q in enumerate(P) if "sl" not in q]
    out = {"v": 2, "c": part["c"], "i": steps(ids), "j": steps(ks)}
    if len(own) < len(P):
        out["own"] = steps(own)
    out["P"] = table(**{f: field(P, f) for f in ("name", "al", "c", "g", "h", "pk", "sv", "tm")},
                     id=[None if q["id"] == plain_id(q["name"]) else q["id"][7:] for q in P],
                     x=[round(q["x"]) for q in P], y=[round(q["y"]) for q in P],
                     cp=[[round(v) for x in q.get("cp", []) for v in x] for q in P],
                     **{f"t{n}": [q["t"][n] if n < len(q["t"]) else None for q in P] for n in range(8 + len(OTHER_WORK))})
    out["D"] = table(**{f: field([P[n] for n in own], f) for f in SLIM})
    out["K"] = table(**{f: field(K, f) for f in ("t", "c", "n", "y", "k", "s", "tr", "tp")},
                     a=[[at[a] for a in q["a"]] for q in K], r=[[[at[a], role] for a, role in q.get("r", [])] for q in K])
    return out


def read_part(d, web):
    """The part that columns() wrote, put together again: ({number: person}, {number: paper}), with whole map units.
    web: {(conference, meeting): address}, from the meetings ("workshops") in docs/atlas.js. For other programs too."""
    ids, ks = list(itertools.accumulate(d["i"])), list(itertools.accumulate(d["j"]))
    own = list(itertools.accumulate(d["own"])) if "own" in d else range(len(ids))

    def rows(cols, n):
        return [{f: x for f, v in cols.items() if (x := v[j] if isinstance(v, list) else v) is not None} for j in range(n)]
    P, K = rows(d["P"], len(ids)), rows(d["K"], len(ks))
    for q in P:
        q["id"] = "person:" + q["id"] if "id" in q else plain_id(q["name"])
        q["t"] = [q.pop(f"t{n}") for n in range(8 + len(OTHER_WORK)) if f"t{n}" in q]
        q["cp"] = [q["cp"][n:n + 3] for n in range(0, len(q["cp"]), 3)] if "cp" in q else []
        q.update(al=q.get("al", []), p=[], sl=1)
    for n, more in zip(own, rows(d["D"], len(own))):
        P[n].update({"dblp": [], "aff": [], "orcid": "", **more})
        del P[n]["sl"]
    for k, q in zip(ks, K):
        q.update(u=web[q["c"], q["n"]], s=q.get("s", ""), a=q.get("a", []), t=q.get("t", ""))
        if "r" in q:
            q["r"] = [[ids[a], role] for a, role in q["r"]]
        for n in q["a"]:
            P[n]["p"].append(k)
        q["a"] = [ids[a] for a in q["a"]]
    return dict(zip(ids, P)), dict(zip(ks, K))


def far_picture(g, c, P, PP, ks, ed, Image, ImageDraw):
    """The far picture of one galaxy, like the page draws it: faint lines of joint papers, dots of people."""
    R = g["r"] * 1.05
    S = int(round(max(256, min(1024, R / 3))))
    k = S / (2 * R)
    X, Y = (lambda v: (v - g["x"] + R) * k), (lambda v: (v - g["y"] + R) * k)    # noqa: E731
    where = {}                                    # person -> his or her circle in this galaxy
    for i in {a for kk in ks for a in PP[kk]["a"]}:
        q = P[i]
        if q.get("h") == c:
            where[i] = (q["x"], q["y"])
        else:
            for cc, x, y in q.get("cp", []):
                if cc == c:
                    where[i] = (x, y)
    im = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(im)
    for (a, b), w in sorted(ed.items()):
        if a in where and b in where:
            d.line([X(where[a][0]), Y(where[a][1]), X(where[b][0]), Y(where[b][1])], fill=56)
    dot = max(1.0, 9 * k)
    for i in sorted(where, reverse=True):         # the most active last, so they lie on top
        n = len(P[i]["p"])
        r = dot * (1.8 if n > 20 else 1.3 if n > 5 else 1)
        x, y = X(where[i][0]), Y(where[i][1])
        d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    return Image.merge("LA", (Image.new("L", (S, S), 255), im))


def save_picture(path, im):
    im.save(path, "WEBP", quality=60, method=6)
    body = path.read_bytes()
    return {"src": f"parts/{path.name}?v={hashlib.md5(body).hexdigest()[:10]}", "bytes": len(body)}


def start_numbers(atlas, totals, cs_of, pack_of):
    """The numbers of the start card for the first view (every conference, all years, every kind), so the
    page can show them before it has loaded any part. The same counting as overview() in the page."""
    P, PP, W = atlas["people"], atlas["papers"], atlas["workshops"]
    work = [q for q in PP if q["k"] in WORK_KINDS]
    co = collections.defaultdict(set)
    for q in work:
        for a in q["a"]:
            co[a].update(b for b in q["a"] if b != a)
    links = {(a, b) for a in co for b in co[a] if a < b}
    uf = Union()
    for a in co:
        for b in co[a]:
            uf.join(a, b)
    authors = [i for i in range(len(P)) if totals[i][4]]
    groups = collections.Counter(uf.find(i) for i in authors)
    top = lambda v: [[i, v(i)] for i in sorted((i for i in range(len(P)) if v(i) > 0),          # noqa: E731
                                                key=lambda i: (-v(i), P[i]["name"].lower()))[:12]]
    return {"authors": len(authors), "papers": sum(1 for q in PP if q["k"] == "paper"),
            "posters": sum(1 for q in PP if q["k"] == "poster"),
            **{k: sum(1 for q in PP if q["k"] == k) for k in OTHER_WORK},
            "talks": sum(1 for q in PP if q["k"] not in WORK_KINDS and q["k"] != "session"),
            "panels": sum(1 for q in PP if q["k"] == "panel"),
            "sessions": sum(1 for q in PP if q["k"] == "session"),
            "links": len(links), "groups": len(groups), "largest": max(groups.values(), default=0),
            "people": len(P), "several": sum(1 for x in cs_of if len(x) > 1),
            "top_papers": [[i, n, P[i]["name"], pack_of[i]] for i, n in top(lambda i: totals[i][0])],
            "top_coauthors": [[i, n, P[i]["name"], pack_of[i]] for i, n in top(lambda i: len(co.get(i, ())))]}


ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA, SOURCES = ROOT / "data", ROOT / "sources"


def load_places():
    """The places of the galaxies (data/galaxies.json) and of the people in them (data/places/<conference>.json, one file
    for the people at home in one conference: a file for everybody would soon be larger than the 100 MB GitHub allows)."""
    file = DATA / "galaxies.json"
    if not file.exists():
        return {}
    saved = json.loads(file.read_text(encoding="utf-8"))
    if "pos" not in saved:                      # (until the end of December 2026 everything was in galaxies.json)
        saved.update(home={}, pos={})
        for c, name in enumerate(saved["confs"]):
            path = DATA / "places" / f"{name}.json"
            for p, xy in json.loads(path.read_text(encoding="utf-8")).items() if path.exists() else ():
                saved["home"][p], saved["pos"][p] = c, xy
        saved.update(home=dict(sorted(saved["home"].items())), pos=dict(sorted(saved["pos"].items())))
    return saved


def save_places(ids, home, pos, galaxies):
    write_json(DATA / "galaxies.json", {"confs": ids, "galaxies": galaxies})
    folder = DATA / "places"
    folder.mkdir(exist_ok=True)
    of = collections.defaultdict(list)
    for p in sorted(pos):
        of[ids[home[p]]].append(f"{js(p)}:{js(pos[p])}")
    for name, lines in of.items():              # one person a line: a small change stays small in the history
        (folder / f"{name}.json").write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")
    for old in folder.glob("*.json"):
        if old.stem not in of:
            old.unlink()


def load_sources():
    cfg = load_yaml(DATA / "sources.yaml", {})
    ids = [s["id"] for s in cfg.get("conferences") or []]
    twice = sorted({i for i in ids if ids.count(i) > 1})
    if twice:
        raise SystemExit("data/sources.yaml has these ids twice: " + ", ".join(twice))
    confs = []
    for s in cfg.get("conferences") or []:
        path = SOURCES / f"{s['id']}.json"
        if not path.exists():
            raise SystemExit(f"sources/{s['id']}.json is missing: run python3 tools/fetch_sources.py")
        ex = json.loads(path.read_text(encoding="utf-8"))
        if ex.get("format") != "conference-atlas-exchange" or ex.get("version") != 1:
            raise SystemExit(f"sources/{s['id']}.json is not a conference-atlas-exchange file, version 1")
        if ex["conference"]["id"] != s["id"]:
            raise SystemExit(f"sources/{s['id']}.json is the atlas of '{ex['conference']['id']}'")
        confs.append(ex)
    give_papers_back(confs)
    return cfg, confs


def give_papers_back(confs):
    """Take single papers away from the wrong person (data/other-person.json).

    Example: dblp has one page "J. Kim" for Jung Hyoun Kim, Jongsik Kim and others. The atlas of the conference gives all
    their papers to one person, who is then "also written as Jongsik Kim". Here every one of them becomes a person of
    his or her own, without the dblp page. An entry is left out when the conference atlas is corrected."""
    file = DATA / "other-person.json"
    gone = 0
    by = {ex["conference"]["id"]: ex for ex in confs}
    for d in json.loads(file.read_text(encoding="utf-8"))["papers"] if file.exists() else ():
        ex = by.get(d["conference"])
        hits = [x for it in ex["items"] if it["id"] == d["paper"] for x in it["people"]
                if x["id"] == d["person"] and x["as_printed"] == d["name"]] if ex else []
        if not hits:
            gone += 1
            continue
        old = next(p for p in ex["people"] if p["id"] == d["person"])
        new = name_key(d["name"])
        same = next((p for p in ex["people"] if p["id"] == new), None)
        if same is not None and (same["dblp"] or same is old):
            new += "-other"
            same = next((p for p in ex["people"] if p["id"] == new), None)
        if same is None:
            ex["people"].append({"id": new, "name": d["name"], "aliases": [], "dblp": [], "orcid": "", "affiliations": [],
                                 "confidence": "medium", "why": "not the person of the dblp page"})
        for x in hits:
            x["id"] = new
        left = {x["as_printed"] for it in ex["items"] for x in it["people"] if x["id"] == old["id"]}
        old["aliases"] = [a for a in old["aliases"] if a != d["name"]]
        if not left:
            ex["people"].remove(old)
        elif old["name"] == d["name"]:
            old["name"] = max(sorted(left), key=len)
            old["aliases"] = [a for a in old["aliases"] if a != old["name"]]
    if gone:
        print(f"data/other-person.json: {gone} papers are not there any more, left out")


MANY_AUTHORS = 60       # a paper of more authors says little about who knows whom


def join_people(confs, decisions, apart=()):
    """Return {node: root}; a node is (conference index, person id)."""
    nodes = [(c, p["id"]) for c, ex in enumerate(confs) for p in ex["people"]]
    info = {(c, p["id"]): p for c, ex in enumerate(confs) for p in ex["people"]}
    cid = {c: ex["conference"]["id"] for c, ex in enumerate(confs)}
    by_ref = {f"{cid[c]}/{pid}": (c, pid) for c, pid in nodes}
    uf = Union()
    members = {n: {n} for n in nodes}          # root -> nodes of the component
    for n in nodes:
        uf.find(n)

    blocked = set()
    for d in decisions.get("different") or []:
        refs = [by_ref.get(r) for r in d["ids"]]
        if None in refs:
            raise SystemExit("data/people.yaml names unknown ids: " + ", ".join(r for r in d["ids"] if r not in by_ref))
        for a in refs:
            for b in refs:
                if a != b:
                    blocked.add((a, b))
    # the first of each list is not the person the others are ("J. Lee" in one conference, "Jeongho Lee" in others)
    for d in apart:
        first, *rest = [by_ref.get(x) for x in d["ids"]]
        blocked |= {q for b in rest if first and b for q in ((first, b), (b, first))}

    def dblp_ids(ms):
        return {d for n in ms for d in info[n]["dblp"]}

    def can_join(a, b, checked=False):
        ra, rb = uf.find(a), uf.find(b)
        if ra == rb:
            return False
        ma, mb = members[ra], members[rb]
        # one conference never has the same person twice: that would undo its own decision
        if {c for c, _ in ma} & {c for c, _ in mb}:
            return False
        # two different dblp people are two people, even with the same name (unless checked by hand)
        da, db = dblp_ids(ma), dblp_ids(mb)
        if not checked and da and db and not (da & db):
            return False
        return not any((x, y) in blocked for x in ma for y in mb)

    how = {}
    # The same name is not yet the same person. Example: David Andrews (FPGAs, Arkansas) and David Andrews (water
    # pollution). A name that several people of dblp have (data/common-names.txt.gz) needs a shared co-author too.
    # The file has whole names ("david-andrews"), first names with surnames ("mark-hill" is common: Mark D. and Mark J.)
    # and first letters with surnames ("~j-kim" is common, "~k-keutzer" is not)
    file = DATA / "common-names.txt.gz"
    common = set(gzip.decompress(file.read_bytes()).decode().split("\n")) if file.exists() else set()
    keys = {n: name_key(info[n]["name"])[5:] for n in nodes}
    wrote_with = {n: set() for n in nodes}     # root -> the names of the co-authors
    for c, ex in enumerate(confs):
        for it in ex["items"]:
            if 1 < len(it["people"]) <= MANY_AUTHORS:
                ks = {keys[(c, x["id"])] for x in it["people"]}
                for x in it["people"]:
                    wrote_with[(c, x["id"])] |= ks - {keys[(c, x["id"])]}

    def shared(ra, rb):
        """How many co-authors two people have in common; 0 when they say little: a single one with a common name, or
        one or two of a long list (two busy people called Yue Zhang may well have both written with somebody)."""
        both = wrote_with[ra] & wrote_with[rb]
        few = min(len(wrote_with[ra]), len(wrote_with[rb]))
        return len(both) if (len(both) > 1 or both - common) and (len(both) > 2 or 4 * len(both) >= few) else 0

    def says_little(*ns):
        """Is this name too common to join people by the name alone? For two people of the same name: is the name
        common; for one of two spellings ("K. Keutzer", "Kurt Keutzer"): does the spelling fit several people?"""
        given, sur = name_parts(info[ns[0]]["name"])
        if not given:
            return True
        if len(given[0]) < 2:
            return f"~{given[0]}-{sur.replace(' ', '-')}" in common
        return any(keys[n] in common for n in ns) if len(ns) > 1 else f"{given[0]}-{sur.replace(' ', '-')}" in common

    def spellings(r):
        return {tuple(name_parts(x)[0]) for n in members[r] for x in [info[n]["name"]] + info[n]["aliases"]}

    def contradict(ra, rb):
        """'Matthew J. Hoffman' and 'Matthew W. Hoffman' are two people, whoever 'Matthew Hoffman' is."""
        a, b = ([{w[0] for w in g} for g in spellings(r) if len(g) > 1] for r in (ra, rb))
        return any(x - y and y - x for x in a for y in b) and not any(x == y for x in a for y in b)

    def first_names(r):
        """The first names written in full in all spellings of the person r: {("alan",), ("alan", "j")}."""
        full = {tuple(name_parts(x)[0]) for n in members[r] for x in [info[n]["name"]] + info[n]["aliases"]}
        return {g for g in full if g and len(g[0]) > 1}

    def join(a, b, why):
        if not can_join(a, b, checked=why == "checked"):
            return False
        ra, rb = uf.find(a), uf.find(b)
        if why in ("same name", "initials", "middle name"):
            # a short spelling must not bring two people together. Example: "A. Mishchenko" (IWSBP) is Alan Mishchenko;
            # Artem Mishchenko, who spoke at a workshop of NeurIPS, fits "A. Mishchenko" too, but is not Alan
            # (Iris Bahar and R. Iris Bahar have a full first name in common: one person)
            fa, fb = first_names(ra), first_names(rb)
            if fa and fb and not any(given_compatible(x, y) or {w for w in x if len(w) > 1} & set(y) for x in fa for y in fb):
                return False
            if contradict(ra, rb):
                return False
            if (says_little(a, b) if why == "same name" else says_little(a) or says_little(b)) and not shared(ra, rb):
                return False
        uf.join(ra, rb)
        r = uf.find(ra)
        members[r] = members.pop(ra, set()) | members.pop(rb, set()) | members.get(r, set())
        wrote_with[r] = wrote_with[ra] | wrote_with[rb]
        how[r] = how.get(ra) or how.get(rb) or set()
        how[r] = set(how[r]) | {why}
        return True

    for d in decisions.get("same") or []:
        refs = [by_ref.get(r) for r in d["ids"]]
        if None in refs:
            raise SystemExit("data/people.yaml names unknown ids: " + ", ".join(r for r in d["ids"] if r not in by_ref))
        for b in refs[1:]:
            join(refs[0], b, "checked")
    # 2. ORCID and dblp
    for field in ("orcid", "dblp"):
        seen = {}
        for n in nodes:
            vals = info[n][field] if isinstance(info[n][field], list) else [info[n][field]]
            for v in vals:
                if v:
                    if v in seen:
                        join(seen[v], n, field)
                    else:
                        seen[v] = n
    # 3. the same folded spelling
    by_key = collections.defaultdict(list)
    for n in nodes:
        for name in [info[n]["name"]] + info[n]["aliases"]:
            by_key[name_key(name)].append(n)
    for _, ns in sorted(by_key.items()):
        # first those with the most co-authors in common; a joined person has more co-authors, so look again
        again = len(ns) > 1
        while again:
            rs = sorted({uf.find(n) for n in ns})
            pairs = sorted((-shared(a, b), a, b) for i, a in enumerate(rs) for b in rs[i + 1:] if can_join(a, b))
            again = any([join(a, b, "same name") for _, a, b in pairs])
    # 4. short and long spellings, only when there is exactly one way
    by_sur = collections.defaultdict(list)
    for n in nodes:
        given, sur = name_parts(info[n]["name"])
        by_sur[sur].append((n, given))
    pair = {n: bool(PAIR.search(info[n]["name"])) for n in nodes}      # "H-Y Wang" (see pair_ok)
    for sur, lst in by_sur.items():
        # two given names can only fit when they start with the same letter (or one is missing), so a person is
        # compared with the people of that letter, not with all thousands called Wang; the order stays that of lst.
        # Two people called "Wei" fit the same others, so that is worked out once for every given name
        at = {n: uf.find(n) for n, _ in lst}
        given = dict(lst)
        same = {x: [(m, g2) for m, g2 in lst if not g2 or g2[0][:1] == x] for x in {g[0][:1] for _, g in lst if g}}
        fits = {}

        def cand(n):
            """The people of other conferences who may be n, one after another."""
            g = given[n]
            if tuple(g) not in fits:
                ok = {}
                for _, g2 in same[g[0][:1]] if g else lst:
                    if tuple(g2) not in ok:
                        ok[tuple(g2)] = given_compatible(g, g2)
                fits[tuple(g)] = [(m, g2) for m, g2 in (same[g[0][:1]] if g else lst) if ok[tuple(g2)]]     # noqa: B023
            for m, g2 in fits[tuple(g)]:                                                                    # noqa: B023
                if m[0] != n[0] and at[m] != at[n] and not (pair[n] and len(g2) < 2) and not (pair[m] and len(g) < 2):      # noqa: B023
                    yield m, g2

        def one_person(n):
            """Are all who may be n one person by now? (Most often the second one is another: then no need to go on.)"""
            root = None
            for m, _ in cand(n):
                r = uf.find(m)
                if root is not None and r != root:
                    return False
                root = r
            return root is not None
        for n, g in lst:
            if not one_person(n):
                # several people fit: only one of them may have written with the same people, two of them or more
                near = {uf.find(m): (m, g2) for m, g2 in cand(n) if uf.find(m) != uf.find(n) and shared(uf.find(n), uf.find(m)) > 1}
                if len(near) == 1:
                    m, g2 = next(iter(near.values()))
                    join(n, m, "initials" if has_initial(g) or has_initial(g2) else "middle name")
                continue
            m, g2 = next(cand(n))
            mine = {tuple(x[1]) for x in cand(n)}
            if one_person(m) and all(given_compatible(x, y) for x in mine for y in mine):
                join(n, m, "initials" if has_initial(g) or has_initial(g2) else "middle name")
    return nodes, info, {n: uf.find(n) for n in nodes}, how


def join_found(confs, info, root, how, found):
    """Join the people that the search for duplicates found to be one person (data/same-people.json).

    This comes after join_people and joins whole people, so it cannot break a group that is already there. Unlike
    there, two people of ONE conference may be one person: "Tsutomu Sasao" stood twice in one atlas, once with his dblp
    number and once with the name only. Returns the new {node: root} and {new root: the old roots, the busiest first}.
    A person who is not there any more (a conference atlas was corrected) is left out."""
    by_ref = {f"{confs[c]['conference']['id']}/{pid}": (c, pid) for c, pid in info}
    works = collections.Counter(root[(c, x["id"])] for c, ex in enumerate(confs) for it in ex["items"] for x in it["people"])
    uf, gone = Union(), 0
    for d in found:
        rs = [root[by_ref[r]] for r in d["ids"] if r in by_ref]
        gone += len(d["ids"]) - len(rs)
        for r in rs[1:]:
            uf.join(rs[0], r)
    if gone:
        print(f"data/same-people.json: {gone} people are not in the sources any more, left out")
    olds = collections.defaultdict(list)
    for r in sorted(set(root.values())):
        olds[uf.find(r)].append(r)
    for r, rs in olds.items():
        if len(rs) > 1:
            how[r] = set().union(*(how.get(x) or set() for x in rs)) | {"shared co-authors, topic or ORCID"}
            rs.sort(key=lambda x: (-works[x], x))
    return {n: uf.find(r) for n, r in root.items()}, olds


def maybe_same(pairs, by_ref):
    """Groups of people who are perhaps one person (data/same-people.json, "maybe"): [[place in the list, ...], ...].

    They stay separate circles; only the search box shows them together. by_ref: "<conference id>/<person id>" ->
    place in the list of people."""
    uf = Union()
    for d in pairs:
        rs = sorted({by_ref[r] for r in d["ids"] if r in by_ref})
        for r in rs[1:]:
            uf.join(rs[0], r)
    groups = collections.defaultdict(list)
    for d in pairs:
        for i in {by_ref[r] for r in d["ids"] if r in by_ref}:
            groups[uf.find(i)].append(i)
    return sorted(g for g in (sorted(set(x)) for x in groups.values()) if len(g) > 1)


def main():
    recompute = "--layout" in sys.argv
    cfg, confs = load_sources()
    decisions = load_yaml(DATA / "people.yaml", {})
    same_file = DATA / "same-people.json"
    checked = json.loads(same_file.read_text(encoding="utf-8")) if same_file.exists() else {}
    nodes, info, root, how = join_people(confs, decisions, checked.get("apart", []))
    before = root
    root, olds = join_found(confs, info, root, how, checked.get("joined", []))

    conferences = [{"id": ex["conference"]["id"], "short": ex["conference"]["short"], "name": ex["conference"]["name"],
                    "site": ex["conference"]["site"], "repo": ex["conference"]["repo"],
                    "edition_word": ex["conference"].get("edition_word") or "meeting"} for ex in confs]
    # one combined person per root
    groups = collections.defaultdict(list)
    for n in nodes:
        groups[before[n]].append(n)
    pid_of = {r: "person:" + name_key(info[max(ns, key=lambda n: len(fold(info[n]["name"])))]["name"])[5:]
              for r, ns in groups.items()}
    # two different roots may get the same id ("person:y-li"): number them
    count = collections.Counter(pid_of.values())
    seen = collections.Counter()
    for r in sorted(groups, key=lambda r: sorted(groups[r])):
        p = pid_of[r]
        if count[p] > 1:
            seen[p] += 1
            pid_of[r] = f"{p}-{seen[p]}"
    # the ids are given before the found duplicates are joined, so that nobody else gets another number (and another
    # place on the map); the joined person keeps the id of the busiest of them
    pid_of = {r: pid_of[rs[0]] for r, rs in olds.items()}
    groups = collections.defaultdict(list)
    for n in nodes:
        groups[root[n]].append(n)
    person_of = {n: pid_of[root[n]] for n in nodes}

    order_conf = {r: sorted({c for c, _ in ns}) for r, ns in groups.items()}
    # how often each spelling of a person's name is printed, over all conferences
    printed = collections.defaultdict(collections.Counter)
    for c, ex in enumerate(confs):
        for it in ex["items"]:
            for x in it["people"]:
                printed[root[(c, x["id"])]][x.get("as_printed") or info[(c, x["id"])]["name"]] += 1
    own_printed = collections.defaultdict(set)     # (conference, person id) -> spellings printed in that conference
    for c, ex in enumerate(confs):
        for it in ex["items"]:
            for x in it["people"]:
                own_printed[(c, x["id"])].add(x["as_printed"])
    people = {}
    for r, ns in groups.items():
        names = collections.Counter()
        for n in ns:
            names[info[n]["name"]] += 3
            for a in info[n]["aliases"]:
                names[a] += 1
        # The name: the spelling printed most often, among those with a written-out first name
        # ("Alexandre Petrenko" 30 times before "Alex Petrenko" 4 times; "Lech Jozwiak" before "L. Jóźwiak").
        # A name that a conference atlas chose by hand (it is not one of its printed spellings) comes first.
        own = {n: own_printed[n] for n in ns}
        chosen = [n for n in ns if own[n] and info[n]["name"] not in own[n]]
        cnt = printed[r]
        if chosen:
            name = info[max(chosen, key=lambda n: (len(own[n]), info[n]["name"]))]["name"]
        else:
            cand = set(cnt) | {info[n]["name"] for n in ns}
            name = min(cand, key=lambda s: (short_given(s), -cnt[s], -len(fold(s)), s))
        confs_c = [info[n]["confidence"] for n in ns]
        worst = max(confs_c, key=CONFIDENCE.index)
        why = sorted(how.get(r, set()))
        if len(ns) > 1:
            j = "joined across conferences: " + ", ".join(why) if why else "joined across conferences"
            if "initials" in why and worst == "high":
                worst = "medium"
        else:
            j = info[ns[0]]["why"]
        people[pid_of[r]] = {
            "name": name, "aliases": sorted(set(names) - {name}, key=lambda s: (-names[s], s)),
            "dblp": sorted({d for n in ns for d in info[n]["dblp"]}),
            "orcid": next((info[n]["orcid"] for n in ns if info[n]["orcid"]), ""),
            "aff": sorted({a for n in ns for a in info[n]["affiliations"]}),
            "c": worst, "why": j, "confs": [conferences[c]["short"] for c in order_conf[r]],
            "nodes": [f"{confs[c]['conference']['id']}/{pid}" for c, pid in sorted(ns)],
        }

    workshops, items = [], []
    for c, ex in enumerate(confs):
        web = {e["n"]: e["web"] for e in ex["editions"]}
        for e in ex["editions"]:
            workshops.append({"c": c, "n": e["n"], "year": e["year"], "place": e["place"], "dates": e["dates"],
                              "web": e["web"], "has": e["programme"],
                              "papers": sum(1 for it in ex["items"] if it["edition"] == e["n"] and it["kind"] == "paper"),
                              "posters": sum(1 for it in ex["items"] if it["edition"] == e["n"] and it["kind"] == "poster"),
                              **{k: m for k in OTHER_WORK if (m := sum(1 for it in ex["items"] if it["edition"] == e["n"] and it["kind"] == k))},
                              # (the list of organizers is kept as a talk, but it is not one)
                              "talks": sum(1 for it in ex["items"] if it["edition"] == e["n"] and it["kind"] in TALK_KINDS
                                           and it["title"] != "Organizing committee")})
        for it in ex["items"]:
            items.append({**it, "c": c, "u": web.get(it["edition"], ""),
                          "pp": [dict(a, pid=person_of[(c, a["id"])]) for a in it["people"]]})
    # the topic of every paper and poster (by the words of its title), and the share of each topic in a conference
    topics = load_topics()
    for it in items:
        if it["kind"] in WORK_KINDS and topics:
            it["tp"] = topic_of(it["title"], topics)
    found = collections.defaultdict(collections.Counter)
    for it in items:
        if it.get("tp", -1) >= 0:
            found[it["c"]][it["tp"]] += 1
    for c, conf in enumerate(conferences):
        n = found[c]
        conf["tp"] = [[k, v] for k, v in sorted(n.items(), key=lambda x: (-x[1], x[0]))]
    for c, held in held_within(confs, [c["id"] for c in conferences]).items():
        conferences[c]["held"] = held          # the events it was held within, for the list "Events"
    workshops.sort(key=lambda w: (w["year"], w["c"]))
    items.sort(key=lambda it: (it["year"], it["c"], it["id"]))

    papers_of, talks_of = collections.defaultdict(list), collections.defaultdict(list)
    edges, talk_edges = collections.Counter(), collections.Counter()
    for k, it in enumerate(items):
        uniq = list(dict.fromkeys(a["pid"] for a in it["pp"]))
        it["uniq"] = uniq
        talk = it["kind"] not in WORK_KINDS
        for a in uniq:
            (talks_of if talk else papers_of)[a].append(k)
        pairs = [tuple(sorted((a, b))) for i, a in enumerate(uniq) for b in uniq[i + 1:]]
        if not talk:
            edges.update(pairs)
        elif it["kind"] not in ("panel",) + ROLE_KINDS:
            talk_edges.update(pairs)

    uf = Union()
    for p in people:
        if papers_of[p]:
            uf.find(p)
    for a, b in edges:
        uf.join(a, b)
    comp = collections.Counter(uf.find(p) for p in people if papers_of[p])
    rank = {r: i for i, (r, _) in enumerate(sorted(comp.items(), key=lambda x: (-x[1], x[0])))}
    group_of = {p: rank[uf.find(p)] if papers_of[p] else -1 for p in people}

    old = json.loads((DATA / "layout.json").read_text(encoding="utf-8")) if (DATA / "layout.json").exists() else {}
    # a new conference brings many people without a place: then place everyone again,
    # otherwise the newcomers would only be put on the outer ring
    # (the "galaxies" layout has its own rule below: it keeps data/galaxies.json while homes stay the same)
    if cfg.get("layout") != "galaxies" and sum(1 for p in people if p not in old) > 0.1 * len(people):
        recompute = True
    galaxies = links = None
    if cfg.get("layout") == "galaxies":
        # each person's home: the conference with most of his or her papers (talks count when no paper)
        home = {}
        for p in people:
            per = collections.Counter(items[k]["c"] for k in (papers_of[p] or talks_of[p]))
            home[p] = min(per, key=lambda c: (-per[c], conferences[c]["short"])) if per else 0
        # the galaxies are kept in data/galaxies.json and laid out again only when people or homes change
        # (or with --layout), so a build without new data gives the same page
        saved = load_places()
        ids = [c["id"] for c in conferences]
        ties = galaxy_ties(people, items, papers_of, talks_of)
        hosts = galaxy_hosts(confs, ids)       # workshops held inside a conference
        # conference -> all people of it and of the workshops held with it, everyone once
        inner = collections.defaultdict(set)
        for w, hs in hosts.items():
            for h in {hs[0], *getattr(hs, "others", {}), *([hs.also] if getattr(hs, "also", None) is not None else [])}:
                inner[w].add(h)
        seen = collections.defaultdict(set)
        for p in people:
            for c in {items[k]["c"] for k in papers_of[p] + talks_of[p]}:
                for h in {c} | inner.get(c, set()):
                    seen[h].add(p)
        visitors = {c: len(v) for c, v in seen.items() if c not in hosts}
        if recompute or not saved:
            # --layout (or the very first build): the whole universe is laid out again
            pos, galaxies, _ = galaxy_layout(people, edges + talk_edges, home, len(conferences), ties, hosts)
            saved = {"confs": ids, "home": home, "pos": pos, "galaxies": galaxies}
        if "--sizes" in sys.argv:
            saved = even_sizes(saved, visitors)
        # new people or a new conference: only what changed is laid out, the rest keeps its place
        members = collections.Counter(c for p in people for c in {items[k]["c"] for k in papers_of[p] + talks_of[p]})
        pos, galaxies = update_galaxies(people, edges + talk_edges, home, ids, saved, ties, hosts, members,
                                        settle=recompute or "--settle" in sys.argv, visitors=visitors)
        links = [[a, b, w] for a, b, w in ties]
        save_places(ids, home, pos, galaxies)
        pos, middle = squeeze_hosts(pos, home, galaxies)     # a host full of workshops: its people in the middle
        for g in galaxies:                      # for the page (not kept in data/): where the people of such a host begin
            if g["c"] in middle:
                l = live_in(g)
                g["up"] = round(l["y"] - middle[g["c"]] * edge(l, 0, -1))
                if "even" in g:                 # (one long oval of people: its topmost point, where its name stands)
                    top = min(((l["y"] + middle[g["c"]] * edge(l, math.cos(a), math.sin(a)) * math.sin(a), a)
                               for a in (k * math.pi / 180 for k in range(180, 361))))
                    g["up"], g["upx"] = round(top[0]), round(l["x"] + middle[g["c"]] * edge(l, math.cos(top[1]), math.sin(top[1])) * math.cos(top[1]))
                    # (the upper edge of these people from left to right: where that topmost point is taken by a neighbour's
                    # name, the name stands further along the edge. Example: EMNLP beside ACL from far away.)
                    g["ups"] = [[round(l["x"] + d * math.cos(a)), round(l["y"] + d * math.sin(a))] for k in range(180, 361, 10)
                                for a in [k * math.pi / 180] for d in [middle[g["c"]] * edge(l, math.cos(a), math.sin(a))]]
        copies = galaxy_copies(people, items, papers_of, talks_of, home, pos, galaxies, middle)
        pos = clear_workshops(pos, copies, home, galaxies)   # host circles out from under a workshop inside
        pos = pull_lonely(pos, copies, home, galaxies)       # a circle far from everyone: in among the others
    else:
        pos = layout(people, edges + talk_edges, old, recompute)
        write_json(DATA / "layout.json", dict(sorted(pos.items())))
        copies = {}

    order = sorted(people, key=lambda p: (-len(papers_of[p]), -len(talks_of[p]), people[p]["name"]))
    idx = {p: i for i, p in enumerate(order)}
    meta = {k: cfg[k] for k in ("id", "short", "name", "edition_word", "repo", "site", "intro", "gaps", "talks_note")}
    meta.update({k: cfg[k] for k in ("support", "support_note") if cfg.get(k)})   # the "Support" button
    meta.update({k: cfg[k] for k in ("contact_code",) if cfg.get(k)})   # e-mail for suggestions and corrections
    atlas = {
        "meta": meta, "conferences": conferences, "workshops": workshops,
        **({"topics": [{"id": t["id"], "name": t["name"]} for t in topics]} if topics else {}),
        "papers": [{"c": it["c"], "n": it["edition"], "y": it["year"], "t": it["title"], "u": it["u"], "k": it["kind"],
                    "s": it["session"], **({"tr": it["track"]} if it.get("track") else {}), "a": [idx[p] for p in it["uniq"]], **({"tp": it["tp"]} if it.get("tp", -1) >= 0 else {}),
                    **({"r": [[idx[a["pid"]], a["role"]] for a in it["pp"] if a.get("role") and a["role"] != "chair"]}
                       if any(a.get("role") and a["role"] != "chair" for a in it["pp"]) else {})} for it in items],
        "people": [{"id": p, "name": people[p]["name"], "al": people[p]["aliases"], "dblp": people[p]["dblp"],
                    "orcid": people[p]["orcid"], "aff": people[p]["aff"], "c": people[p]["c"], "why": people[p]["why"],
                    "g": group_of[p], "x": pos[p][0], "y": pos[p][1], **({"h": home[p]} if galaxies else {}),
                    **({"cp": copies[p]} if copies.get(p) else {}),
                    "p": sorted(papers_of[p] + talks_of[p])} for p in order],
        "edges": [[idx[a], idx[b], w] for (a, b), w in sorted(edges.items())],
        "maybe": maybe_same(checked.get("maybe", []), {f"{confs[c]['conference']['id']}/{x}": idx[q] for (c, x), q in person_of.items() if q in idx}),
        "groups": [n for _, n in sorted(comp.items(), key=lambda x: (-x[1], x[0]))],
        **({"galaxies": [{k: v for k, v in g.items() if k not in ("core", "room", "free", "even", "over", "thin", "turn")} for g in galaxies], "galaxy_links": links} if galaxies else {}),
    }
    shorts = [c["conference"]["short"] for c in confs]
    names = " and ".join([", ".join(shorts[:-1]), shorts[-1]]) if len(shorts) > 1 else "".join(shorts)
    stamp_page(ROOT, cfg["name"], f"Who wrote with whom at {names}: one map of authors across scientific conferences.", joint=True)
    if galaxies:
        write_split(ROOT / "docs", atlas)       # a small index + one file per conference, loaded when needed
    else:
        (ROOT / "docs" / "atlas.js").write_text("window.ATLAS = " + js(atlas) + ";\n", encoding="utf-8")

    with open(DATA / "people.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["person_id", "name", "conferences", "papers", "talks_and_sessions", "first_year", "last_year",
                    "other_spellings", "confidence", "why", "ids_in_conference_atlases"])
        for p in order:
            ks = papers_of[p] + talks_of[p]
            w.writerow([p, people[p]["name"], " ".join(people[p]["confs"]), len(papers_of[p]), len(talks_of[p]),
                        min(items[k]["year"] for k in ks), max(items[k]["year"] for k in ks),
                        "; ".join(people[p]["aliases"]), people[p]["c"], people[p]["why"], " ".join(people[p]["nodes"])])

    multi = [p for p in order if len(people[p]["confs"]) > 1]
    lines = ["# People in more than one conference", "",
             "Built by `tools/build_combined.py`. Do not edit by hand: write decisions in",
             "`data/people.yaml` (`same` or `different`) and run the build again.", "",
             f"{len(multi)} people took part in more than one of: " + ", ".join(c["short"] for c in conferences) + ".", "",
             "| Person | Conferences | Papers | How they were joined |", "|---|---|---|---|"]
    for p in multi:
        per = collections.Counter(conferences[items[k]["c"]]["short"] for k in papers_of[p] + talks_of[p])
        lines.append(f"| {people[p]['name']} | " + ", ".join(f"{c} {per[c]}" for c in people[p]["confs"]) +
                     f" | {len(papers_of[p])} | {people[p]['why']} |")
    (DATA / "across.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    stats = {
        "conferences": [c["short"] for c in conferences],
        "editions_with_programme": sum(1 for w in workshops if w["has"]),
        "papers": sum(1 for it in items if it["kind"] == "paper"),
        "posters": sum(1 for it in items if it["kind"] == "poster"),
        **{k: sum(1 for it in items if it["kind"] == k) for k in OTHER_WORK},
        "talks": sum(1 for it in items if it["kind"] in TALK_KINDS),
        "people": len(people),
        "people_in_several_conferences": len(multi),
        "coauthor_links": len(edges),
        "groups": len(comp),
        "largest_group": max(comp.values()) if comp else 0,
    }
    write_json(DATA / "stats.json", stats)
    tables = ROOT / "docs" / "tables"           # the two big tables are read on the site, not in the repository
    tables.mkdir(exist_ok=True)
    for name in ("people.csv", "across.md"):
        (tables / f"{name}.gz").write_bytes(gzip.compress((DATA / name).read_bytes(), 6, mtime=0))
    print(f"{len(conferences)} conferences, {stats['papers']} papers, {len(people)} people, "
          f"{len(multi)} in several conferences, {len(edges)} links, largest group {stats['largest_group']} -> docs/atlas.js")


if __name__ == "__main__":
    main()
