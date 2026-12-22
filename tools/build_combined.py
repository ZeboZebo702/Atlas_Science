"""Build the combined atlas of all conferences.

Input:  data/sources.yaml       which conference atlases to read
        sources/<id>.json       their exchange files (tools/fetch_sources.py copies them)
        data/people.yaml        our own decisions about people of DIFFERENT conferences
        data/layout.json        positions of the circles (kept between builds)
        data/galaxies.json      the same for the "galaxies" layout (layout: galaxies in sources.yaml)
Output: docs/atlas.js           data for the viewer (the same page as in every conference atlas)
        data/people.csv         one line per person: conferences, papers, other spellings
        data/across.md          people who took part in more than one conference
        data/stats.json         totals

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
      python3 tools/build_combined.py --layout   (new positions for everyone, the whole universe; needs networkx)
"""
import collections
import csv
import hashlib
import json
import math
import pathlib
import re
import sys

from atlas_lib import CONFIDENCE, ROLE_KINDS, TALK_KINDS, WORK_KINDS, fold, load_yaml, name_key, name_parts, write_json
from build_atlas import OTHER_WORK, Union, given_compatible, has_initial, layout, pair_ok, short_given, stamp_page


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
    for (a, b), w in sorted(((k, w) for k, w in edges.items() if home.get(k[0]) in mine and home[k[0]] == home.get(k[1]))):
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


def inside(c, hosts):
    """The note a hosted workshop galaxy carries in atlas.js: in = host galaxy, share = how much is inside."""
    if c not in hosts:
        return {}
    also = getattr(hosts[c], "also", None)
    return {"in": hosts[c][0], "share": round(hosts[c][1], 3), **({"in2": also} if also is not None else {})}


FRAME = 1.6        # the map is seen in a wide screen: width : height = 16 : 10 (see free_spot)
SPREAD = 3.0       # how much a new galaxy avoids making that frame bigger, against being near its friends
GAP = 140          # empty space between two galaxies (besides their glow, 1.15 x radius)
MIN_STEP = 16      # a galaxy laid out now has a radius of at least 30 + MIN_STEP x root of all its people
REDO_SHARE = 0.2   # a kept galaxy is laid out again when more than this share of its people are new in it
CROWD = 3          # a host with more workshops than this inside it packs them (see crowded, pack_workshops)
CORE = 0.45        # ... keeping the middle of its own layout (this share of its own radius) free for its own people
# Room kept free in a crowded host for workshops that will come later, held there only some years (so
# they will lie partly inside it). Each is an empty circle at the host's edge, about as big as the part
# of the workshop that will lie inside: the host grows once now, and does not move again when they come.
# Example: WORKS was held with HPDC only in 2006-07 (about 1 edition in 10), so it gets a small circle.
# Rough sizes (2026-12-20): people of all dblp editions, share = editions held with the host.
# When its workshop comes, the circle stays (the other workshops keep their places) and the workshop
# takes its direction, lying inside the host by its share of the editions (see reserved, nest_galaxies).
# A workshop held with a crowded host at least this share of its years is packed inside it like one held
# with it always (SNTA: 6 of 7 times with HPDC); below it, it sticks out of the edge (see reserved).
PART = 0.75
# A workshop that will be packed inside (held there at least PART of its years) can have a kept circle too:
# when it comes, it takes the circle itself (see nest_galaxies), so the host does not grow again.
# SC (2026-12-21): radius about 55 x the square root of the people (all editions; times the share of the
# editions held with SC for those that will stick out): DRBSD, IPDRM, SuperCompCloud, WOLFHPC and
# SuperCheck were held with SC most years (packed), the others about half of the years or less.
# ICAC (2026-12-21): SISSY, SOCO and SelfMan are packed; the others stick out. The part of a big galaxy that
# lies just inside the edge is wide and flat, so MUCS (832, held there once in 8 times) needs a circle of 500 to
# leave room for it. The sizes were tried out: with these every workshop lies inside by its own share, and ICAC
# grows least. VTDC lies in HPDC, but its edition of 2009 was held with ICAC: its room is kept here too.
# ICS (2026-12-22): FTAC is packed; WOCC, Arch4Health, QCCC and MCCSys were held there once in 3 or more times and
# stick out. ROSS (2011-14), WOLFHPC (2011) and HMEM (2020, 2022) lie in SC, but met with ICS too: their room is
# kept here. ICS is big enough for all of them: it did not have to grow.
# SASO (2026-12-22): PerAda, FoCAS, SCW and DSS were held there half of their years or more, DDDAS and DSPL once in
# 5 and 6 times; all stick out. The sizes were tried out like those of ICAC.
RESERVE = {"hpdc": {"vtdc": 630, "ftxs": 580, "ross": 440, "works": 280},
           "sc": {"drbsd": 1030, "supercompcloud": 780, "wolfhpc": 720, "ipdrm": 630, "interactivehpc": 390,
                  "riscvhpc": 370, "supercheck": 350, "whpc": 300, "hmem": 250, "opensuco": 250, "vhpc": 150},
           "icac": {"ecas": 500, "mucs": 500, "feedback": 450, "amgcc": 430, "vtdc": 360, "dss": 290, "soar": 190},
           "ics": {"ross": 330, "wocc": 300, "arch4health": 260, "qccc": 260, "mccsys": 250, "wolfhpc": 200, "hmem": 130},
           "saso": {"perada": 500, "scw": 490, "focas": 490, "dddas": 470, "dspl": 320, "dss": 240}}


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
    with most often (on a tie: the one it was held with last) and sticks out towards the others
    (`others`, see nest_galaxies). Example: WORKS met with HPDC in 2006-07 and with SC from 2008 on:
    it lies in SC (17 of 19 times) and sticks out towards HPDC."""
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


def nest_offset(rh, rw, share):
    """Distance from the centre of a host galaxy (radius rh) to the centre of a workshop galaxy
    (radius rw) that lies inside it by `share` of its width: share 1 = fully inside, 0 = touching."""
    return max(0.0, rh + rw - 2 * share * rw) if rw <= rh else rh * (1 - share)


def nest_galaxies(placed, hosts, ties, ids=None, stay=None, new=(), kept_at=None):
    """Put every hosted workshop galaxy into (or partly into) its host galaxy. The workshop sticks out
    towards the other galaxies it shares most people with (or straight up, with none). Two workshops
    inside one host are spread evenly around it (two of them on opposite sides): the one least inside
    takes its place first (where it sticks out matters most), the others follow at equal angles, each
    turning a little (5 degrees at a time, both ways) if it would still touch another.
    `placed`: galaxy -> {"x", "y", "r"} (hosts placed already). `stay`: workshop -> (x, y), the places of the
    last build of the workshops that stick out of a crowded host without a kept circle: they stay there, and a
    workshop that comes later turns round them (example: ROSS and FTXS in SC, when DRBSD and VHPC came).
    `kept_at`: a dictionary to fill with the places of the kept circles (see RESERVE): (host, workshop id) -> (x, y);
    the branches of the workshops are put there, see place_branches.
    Returns {workshop: (x, y)}."""
    out = {}
    stay = stay or {}
    tie = collections.Counter({(a, b): w for a, b, w in ties})
    two = lambda v: getattr(hosts[v], "also", None) is not None      # noqa: E731
    # a crowded host (more than CROWD workshops inside it): pack them, see pack_workshops
    many = crowded(hosts)
    for h in sorted(many):
        if h not in placed:
            continue
        late = reserved(h, hosts, ids)
        # a workshop packed inside that has a kept circle takes that circle (see RESERVE)
        circle = {w for w in hosts if hosts[w][0] == h and not two(w) and w in placed and w not in late
                  and ids is not None and ids[w] in RESERVE.get(ids[h], {})}
        ws = sorted((w for w in hosts if hosts[w][0] == h and not two(w) and w in placed and w not in late
                     and w not in circle), key=lambda w: (-placed[w]["r"], w))
        # the circles kept for workshops held there only some years go first, at the edge (see RESERVE)
        keep = {"reserve:" + k: {"r": r} for k, r in sorted(reserve(h, ids, all_=True).items(), key=lambda x: (-x[1], x[0]))}
        core = CORE * placed[h].get("own", placed[h]["r"])
        spots = pack_workshops(placed[h], list(keep) + ws, {**placed, **keep}, -math.pi / 2, core)
        if spots is None:            # (the host was not grown for them: put them in anyway, overlapping)
            spots = pack_workshops(placed[h], ws, placed, -math.pi / 2, -10 ** 9) or {}
        out.update({w: xy for w, xy in spots.items() if w not in keep})
        if kept_at is not None:
            kept_at.update({(h, k[8:]): xy for k, xy in spots.items() if k in keep})
        # a workshop bigger than its kept circle (example: HMEM, 324 in a circle of 250) that would cover a
        # neighbour moves a little: turning (half a degree at a time, both ways) and then inwards (25 at a time)
        g = placed[h]
        busy = [(spots[v][0], spots[v][1], placed[v]["r"]) for v in ws if v in spots]
        for w in sorted(circle, key=lambda w: (-placed[w]["r"], w)):
            if "reserve:" + ids[w] not in spots:
                continue
            cx, cy = spots["reserve:" + ids[w]]
            rw = placed[w]["r"]
            near = busy + [(spots[k][0], spots[k][1], keep[k]["r"]) for k in keep
                           if k != "reserve:" + ids[w] and k in spots and k[8:] not in {ids[v] for v in circle}]
            a0, d0 = math.atan2(cy - g["y"], cx - g["x"]), math.hypot(cx - g["x"], cy - g["y"])
            xy = None
            for j in range(0, int(d0 // 25) + 1):
                for k in range(121):
                    a = a0 + math.radians(0.5 * ((k + 1) // 2) * (1 if k % 2 else -1))
                    x, y = g["x"] + (d0 - 25 * j) * math.cos(a), g["y"] + (d0 - 25 * j) * math.sin(a)
                    if math.hypot(x - g["x"], y - g["y"]) + rw <= g["r"] and \
                            all(math.hypot(x - ox, y - oy) >= rw + orr + 20 for ox, oy, orr in near):
                        xy = (round(x, 1), round(y, 1))
                        break
                if xy:
                    break
            out[w] = xy or (cx, cy)
            spots["reserve:" + ids[w]] = out[w]
            busy.append((out[w][0], out[w][1], rw))
        # a workshop held there only some years takes the direction of its kept circle and lies inside
        # the host by its share of the editions, sticking out of the edge (like RM out of ISMVL)
        # (turning a little, 1 degree at a time both ways, where it would touch another workshop: those with a
        # kept circle first, the most inside first; and when no turn helps, a little further out)
        g = placed[h]
        kept = lambda w: ids is not None and "reserve:" + ids[w] in spots      # noqa: E731
        # (those packed in a kept circle are there too: see `circle` above)
        taken = [(spots[v][0], spots[v][1], placed[v]["r"]) for v in ws if v in spots]
        taken += [(spots["reserve:" + ids[v]][0], spots["reserve:" + ids[v]][1], placed[v]["r"])
                  for v in sorted(circle) if kept(v)]
        # a workshop with a kept circle here that now lies in another host (held there more often, see
        # galaxy_hosts) still has its part of this host: it is worked out as before but left empty, so the
        # workshops of this host keep their places (example: WORKS, now in SC, keeps its room in HPDC)
        gone = {w for w in hosts if h in getattr(hosts[w], "others", {}) and w in placed and kept(w)}
        part = lambda w: hosts[w][1] if w in late else hosts[w].others[h]      # noqa: E731
        # those that stuck out here in the last build without a kept circle go first and stay where they were
        # (turning a little only where they would cover another workshop)
        fixed = {w for w in late if w in stay and not kept(w)}
        for w in sorted(late | gone, key=lambda w: (w not in fixed, not kept(w), -part(w), w)):
            sx, sy = spots.get("reserve:" + ids[w], (g["x"], g["y"] - 1)) if kept(w) else (g["x"], g["y"] - 1)
            # without a kept circle, a workshop also held with other conferences of the map faces the one it
            # was held with most often of them (example: ROSS, in SC, towards HPDC)
            far = [o for o, _ in sorted(getattr(hosts[w], "others", {}).items(), key=lambda x: (-x[1], x[0]))
                   if o in placed and o not in hosts and o != h]
            facing = w in late and not kept(w) and bool(far)
            if facing:
                sx, sy = placed[far[0]]["x"], placed[far[0]]["y"]
            if w in fixed:
                sx, sy = stay[w]
            a0, rw = math.atan2(sy - g["y"], sx - g["x"]), placed[w]["r"]
            # without a kept circle or another host to face: anywhere round the host, from the top
            turns = 121 if kept(w) or facing or w in fixed else 361
            d = math.hypot(sx - g["x"], sy - g["y"]) if w in fixed else nest_offset(g["r"], rw, part(w))
            xy = None
            # (and when no turn up to 60 degrees helps, a little further out, 50 at a time)
            for out_by in range(0, int(2 * rw) + 50, 50):
                for k in range(turns):
                    a = a0 + math.radians(((k + 1) // 2) * (1 if k % 2 else -1))
                    x, y = g["x"] + (d + out_by) * math.cos(a), g["y"] + (d + out_by) * math.sin(a)
                    if all(math.hypot(x - ox, y - oy) >= rw + orr + 40 for ox, oy, orr in taken):
                        xy = (x, y)
                        break
                if xy:
                    break
            x, y = xy or (g["x"] + d * math.cos(a0), g["y"] + d * math.sin(a0))
            taken.append((x, y, rw))
            if w in late:
                out[w] = (round(x, 1), round(y, 1))
    # does the workshop w at (x, y) stay clear of the other galaxies and of the workshops sticking out of them?
    clear = lambda w, x, y: all(                                       # noqa: E731
        math.hypot(x - ox, y - oy) >= apart(placed[w], placed[o])
        for o in placed if o != hosts[w][0] and o != w and (o not in hosts or (o in out and hosts[o][0] != hosts[w][0]))
        for ox, oy in [out.get(o) or (placed[o]["x"], placed[o]["y"])])
    # events of two conferences first: their side (towards the second host) is fixed
    for w, (h, share) in sorted(hosts.items(), key=lambda x: (not two(x[0]), x[1][1], -placed.get(x[0], {"r": 0})["r"], x[0])):
        if h not in placed or w not in placed or (h in many and not two(w)):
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
        if stay and w in stay:            # an old workshop keeps its place (see update_galaxies)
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
        # held with other conferences of the map in other years: it sticks out towards the one it was
        # held with most often of them (example: WORKS, in SC, towards HPDC)
        far = [o for o, _ in sorted(getattr(hosts[w], "others", {}).items(), key=lambda x: (-x[1], x[0]))
               if o in placed and o not in hosts]
        if far:
            a0 = math.atan2(placed[far[0]]["y"] - g["y"], placed[far[0]]["x"] - g["x"])
        elif sibs:   # spread the workshops of one host evenly around it: two of them on opposite sides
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


def crowded(hosts):
    """Hosts with more than CROWD workshops inside them (events of two conferences not counted).
    Example: HPDC, with some 30 workshops always held together with it."""
    n = collections.Counter(h for w, (h, _) in hosts.items() if getattr(hosts[w], "also", None) is None)
    return {h for h, k in n.items() if k > CROWD}


def reserve(h, ids, all_=False):
    """The circles kept in host galaxy h for workshops held there only some years (see RESERVE):
    name -> radius. `ids`: the conference ids, in galaxy order. The circles stay in the packing also when
    their workshop has come (all_=True): so the other workshops keep their places, and the workshop that
    came takes the direction of its circle (see nest_galaxies)."""
    if not ids or not 0 <= h < len(ids):
        return {}
    return {k: r for k, r in RESERVE.get(ids[h], {}).items() if all_ or k not in ids}


def reserved(h, hosts, ids):
    """The workshops of a crowded host galaxy h that lie only partly inside it: held with it only some years
    (share below PART). They are not packed with the others: each sticks out of the edge, in the direction of
    the circle kept for it (see RESERVE), or, without one, where there is room (see nest_galaxies)."""
    return {w for w, (hh, s) in hosts.items() if hh == h and s < PART and getattr(hosts[w], "also", None) is None}


def grown_radius(own_r, ws_r, keep=()):
    """The radius of a crowded host galaxy grown so that all its workshops (radii `ws_r`, at full size) fit
    inside it, around the middle of its own layout (radius own_r * CORE), which stays free for its own people.
    It starts from the radius at which the workshops would cover 60% of the ring and grows by 3% until
    pack_workshops finds a place for every one. `keep`: radii of empty circles kept for later workshops
    (see RESERVE), packed first, at the edge. Example: HPDC (own radius 3246) with 30 workshops grows to
    about 3800."""
    big = sorted(keep, reverse=True) + sorted(ws_r, reverse=True)
    total = sum(r * r for r in big)
    R = max(own_r, math.sqrt(total / 0.6 + (CORE * own_r) ** 2))
    while True:
        g = {"x": 0.0, "y": 0.0, "r": R}
        pl = {k: {"r": r} for k, r in enumerate(big)}
        if pack_workshops(g, list(pl), pl, -math.pi / 2, CORE * own_r) is not None:
            return round(R, 1)
        R *= 1.03


def pack_workshops(g, ws, placed, a0, core=0.0):
    """Places for the many workshops of one crowded host galaxy g ({"x", "y", "r"}): the biggest first,
    each as close to the host's edge as it can be (the host's own big group stays in the middle), on
    rings going inwards, starting at the angle a0 and going round in small steps, never on another one.
    `ws`: the workshops, biggest first; none of them comes nearer to the centre than `core` (with its
    edge). Returns {workshop: (x, y)}, or None when they do not all fit."""
    out, done = {}, []
    for w in ws:
        r = placed[w]["r"]
        best = None
        d = g["r"] - r - 30
        while best is None and d - r >= core:
            steps = max(12, int(2 * math.pi * max(d, 1) / 40))
            for k in range(steps):
                a = a0 + 2 * math.pi * k / steps
                x, y = g["x"] + d * math.cos(a), g["y"] + d * math.sin(a)
                if all(math.hypot(x - ox, y - oy) >= r + orr + 40 for ox, oy, orr in done):
                    best = (x, y)
                    break
            d -= max(40, r / 2)
        if best is None:
            return None
        x, y = best
        done.append((x, y, r))
        out[w] = (round(x, 1), round(y, 1))
    return out


def outer_radius(c, r, hosts, late=()):
    """The radius a galaxy needs, around its own centre, to hold the workshops held inside it.
    An event of two conferences is left out: it sticks out into the gap towards its second host.
    So is a workshop held only some years with a crowded host (`late`, see reserved): the host does not
    grow or move for it (it was grown once for the circles kept, see RESERVE); the part sticking out is
    kept free of new galaxies in another way (see update_galaxies)."""
    return max([r[c]] + [nest_offset(r[c], r[w], s) + r[w] for w, (h, s) in hosts.items()
                         if h == c and w in r and w not in late and getattr(hosts[w], "also", None) is None])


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
    We try points on rings around every galaxy (72 directions, rings 0.5 r apart)."""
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
            d = apart(g, me) + ring * 0.5 * r
            for k in range(72):
                a = 2 * math.pi * k / 72
                x, y = g["x"] + d * math.cos(a), g["y"] + d * math.sin(a)
                if any(math.hypot(x - h["x"], y - h["y"]) < apart(h, me) for h in placed.values()):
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


def push_free(placed, free, pairs=None):
    """Push galaxies apart until no two of them (with their glow) overlap; only the galaxies in `free`
    move. Two conferences held together (`pairs`, see host_pairs) only need not to overlap."""
    pairs = pairs or {}
    for step in range(5000):
        moved_g = False
        for a in sorted(placed):
            for b in sorted(placed):
                if a >= b or (a not in free and b not in free):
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


def update_galaxies(people, edges, home, ids, saved, ties, hosts=None, members=None, kept_at=None):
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
    Returns the positions and the galaxies."""
    old_ids = saved.get("confs") or ids     # files from before 2026-12-07 have no list: the order was the same as now
    index = {cid: i for i, cid in enumerate(ids)}
    move = lambda c: index.get(old_ids[c]) if 0 <= c < len(old_ids) else None   # noqa: E731
    old_home = {p: move(c) for p, c in saved["home"].items()}
    old_gal = {move(g["c"]): g for g in saved["galaxies"] if move(g["c"]) is not None}
    count = collections.Counter(home.values())
    moved = [p for p in people if old_home.get(p) != home[p] or p not in saved["pos"]]
    moved_in = collections.Counter(home[p] for p in moved)
    redo = sorted(c for c in count if c not in old_gal or moved_in[c] > REDO_SHARE * count[c])
    pos = {p: saved["pos"][p] for p in people if p not in moved and home[p] not in redo}
    placed = {c: {"c": c, "x": old_gal[c]["x"], "y": old_gal[c]["y"], "r": old_gal[c]["r"]}
              for c in count if c in old_gal and c not in redo}
    tie = collections.Counter({(a, b): w for a, b, w in ties})
    local = {}
    mine, links = by_galaxy(people, edges, home, redo)
    for c in redo:
        local[c] = one_galaxy(mine[c], links[c])
        if local[c] and members:
            local[c] = (local[c][0], max(local[c][1], 30 + MIN_STEP * math.sqrt(members.get(c, 0))))
    hosts = {w: hs for w, hs in (hosts or {}).items() if w in count and hs[0] in count}
    size = {c: (local[c][1] if c in redo else old_gal[c]["r"]) for c in count}
    # a crowded host grows so that its workshops fit inside it at full size (see grown_radius); "own" in
    # galaxies.json keeps the radius of its own layout, so the next build grows it in the same way
    own = {}
    for h in sorted(crowded(hosts)):
        own[h] = local[h][1] if h in redo else old_gal[h].get("own", old_gal[h]["r"])
        late = reserved(h, hosts, ids)
        size[h] = grown_radius(own[h], [size[w] for w in hosts
                                        if hosts[w][0] == h and getattr(hosts[w], "also", None) is None
                                        and w not in late and ids[w] not in RESERVE.get(ids[h], {})],
                               list(reserve(h, ids, all_=True).values()))
    late = {w for h in crowded(hosts) for w in reserved(h, hosts, ids)}
    room = {c: outer_radius(c, size, hosts, late) for c in count}
    # where they stick out of their host, they keep a new galaxy away (at their place of the last build)
    stick = {w: {"c": w, "x": old_gal[w]["x"], "y": old_gal[w]["y"], "r": old_gal[w]["r"]} for w in late if w in old_gal}
    # so do the branches of the last build (see place_branches)
    stick.update({f"branch{k}": {"x": b["x"], "y": b["y"], "r": b["r"]} for k, b in enumerate(saved.get("branches") or [])})
    for w in hosts:                       # a hosted workshop is put in at the end, after its host
        placed.pop(w, None)
        for t, n in [(b if a == w else a, n) for (a, b), n in list(tie.items()) if w in (a, b)]:
            if t != hosts[w][0]:
                tie[tuple(sorted((hosts[w][0], t)))] += n
    for c in placed:
        placed[c]["r"] = round(room[c], 1)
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
        else:
            x, y = free_spot(r, {**placed, **stick}, ties)
        placed[c] = {"c": c, "x": round(x, 1), "y": round(y, 1), "r": round(r, 1)}
    # an old galaxy laid out again may have grown into a neighbour: push only the re-laid ones away
    # (and a host galaxy, which may have got a workshop inside)
    # (only a host that is new or whose own size changed: one that did not grow stays where it is. A new
    # workshop that sticks out of it looks for a free side of the host instead, see nest_galaxies. Example: AxC,
    # half of it outside its host, on 2026-12-22; before, such a workshop pushed the whole host away)
    free = set(redo) | {h for h, _ in hosts.values()
                        if h not in old_gal or abs(size[h] - old_gal[h]["r"]) > 0.05}
    pairs = host_pairs(hosts)
    push_free(placed, free, pairs)
    # two conferences held together touch each other, and their shared event lies where they touch
    moved2 = touch_pairs(placed, pairs, size)
    if moved2:
        push_free(placed, moved2, pairs)
    for c in placed:
        placed[c]["r"] = round(size[c], 1)
        if c in own:
            placed[c]["own"] = round(own[c], 1)
    for w in hosts:
        placed[w] = {"c": w, "x": 0.0, "y": 0.0, "r": round(size[w], 1)}
    # a workshop sticking out of a crowded host keeps its place of the last build (moved with its host),
    # when it was in the same host and has the same size (see nest_galaxies)
    # a workshop of another host keeps its place too, when also its share is the same; a new one (`new`) looks for
    # a side of its host where it covers no other galaxy
    stay = {}
    new = {w for w in hosts if w not in old_gal}
    many = crowded(hosts)
    for w in hosts:
        if hosts[w][0] in many and w not in late:
            continue                      # packed inside its host (see pack_workshops)
        o, h = old_gal.get(w), hosts[w][0]
        if o and h in old_gal and "in" in o and move(o["in"]) == h and abs(o["r"] - size[w]) < 0.05 \
                and (w in late or (abs(old_gal[h]["r"] - size[h]) < 0.05 and o["share"] == round(hosts[w][1], 3)
                                   and getattr(hosts[w], "also", None) is None)):
            stay[w] = (round(o["x"] + placed[h]["x"] - old_gal[h]["x"], 1), round(o["y"] + placed[h]["y"] - old_gal[h]["y"], 1))
    for w, (x, y) in nest_galaxies(placed, hosts, [(a, b, n) for (a, b), n in sorted(tie.items())], ids, stay, new,
                                   kept_at).items():
        placed[w]["x"], placed[w]["y"] = x, y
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
            x, y = g["x"] + 0.9 * g["r"] * math.cos(ang), g["y"] + 0.9 * g["r"] * math.sin(ang)
        pos[p] = [round(x, 1), round(y, 1)]
    order = sorted(placed, key=lambda c: (-placed[c]["r"], c))
    galaxies = [dict(placed[c], n=count[c], **inside(c, hosts), **({"own": round(own[c], 1)} if c in own else {}))
                for c in order]
    return pos, galaxies


BRANCH_IN = 2 / 3   # how much of its width a branch of a workshop lies inside its conference (see place_branches)
BRANCH_MIN = 130    # a branch is at least this big (radius), so that its few people can be seen


def workshop_branches(confs, ids, hosts):
    """The branches of the workshops that were held with SEVERAL conferences of the map in different years.

    In simple words: such a workshop lies in the conference it was held with most often (its whole galaxy, with
    all years, see galaxy_hosts). But a circle can lie in two conferences only where these nearly touch, and most
    do not. So in every other conference it was held with, the workshop gets a branch: a small circle at the edge of that
    conference, with only the people of the meetings held there. Example: ROSS met with ICS in 2011-14, with HPDC
    in 2015-19 and with SC from 2020 on. Its galaxy lies in SC; its branch in ICS has the people of 2011-14, its
    branch in HPDC those of 2015-19.
    Returns {(workshop, conference): the numbers of the meetings held there}."""
    index = {cid: i for i, cid in enumerate(ids)}
    out = {}
    for w, hs in sorted(hosts.items()):
        for h in sorted(getattr(hs, "others", {})):
            out[(w, h)] = [e["n"] for e in confs[w]["editions"] if e.get("programme")
                           and index.get((str(e.get("host") or "").split() or [""])[0]) == h]
    return out


def place_branches(branches, items, people, galaxies, ids, saved, kept_at):
    """Lay out the branches (see workshop_branches) and put each at the edge of its conference.

    A branch is as dense as the galaxy of its workshop: with a quarter of its people it has half its radius. It
    lies BRANCH_IN of its width inside the conference and sticks out a little, like a workshop held there some years. Where a
    circle was kept for the workshop (`kept_at`, see RESERVE) it goes there; otherwise it faces the galaxy of its
    workshop. It covers no workshop, no other branch, no other galaxy and not the name of the conference: for that it turns (1 degree at a time, both
    ways), then goes further in or out, and at last gets smaller. No conference and no workshop moves for a branch.
    `saved`: the branches of the last build: with the same people a branch keeps its layout, and its place while it is free.
    Returns [{"c": workshop id, "in": conference id, "x", "y", "r", "n", "pos": {person: [x, y] from its centre}}, ...]."""
    gal = {g["c"]: g for g in galaxies}
    old = {(b["c"], b["in"]): b for b in saved.get("branches") or []}
    old_ids = saved.get("confs") or ids
    old_gal = {old_ids[g["c"]]: g for g in saved.get("galaxies") or [] if g["c"] < len(old_ids)}
    whole = {w: len({p for it in items if it["c"] == w for p in it["uniq"]}) for w in {w for w, _ in branches}}
    out = []
    # the ones with a kept circle first, then the biggest first
    todo = []
    for (w, h), eds in branches.items():
        if w not in gal or h not in gal:
            continue
        mine = [it for it in items if it["c"] == w and it["edition"] in set(eds)]
        who = sorted({p for it in mine for p in it["uniq"]})
        if not who:
            continue
        r = round(max(BRANCH_MIN, gal[w]["r"] * math.sqrt(len(who) / whole[w])), 1)
        o = old.get((ids[w], ids[h]))
        if o and sorted(o["pos"]) == who:
            local = {p: tuple(xy) for p, xy in o["pos"].items()}
        else:
            o, e = None, collections.Counter()
            for it in mine:
                if it["kind"] not in ("panel",) + ROLE_KINDS:
                    e.update(tuple(sorted((a, b))) for i, a in enumerate(it["uniq"]) for b in it["uniq"][i + 1:])
            local, _ = one_galaxy({p: people[p] for p in who}, collections.Counter({k: n for k, n in sorted(e.items())}))
        todo.append(((h, ids[w]) not in kept_at, -r, ids[w], ids[h], w, h, r, local, o))
    for _, _, _, _, w, h, r, local, o in sorted(todo, key=lambda x: x[:4]):
        g = gal[h]
        busy = [(v["x"], v["y"], v["r"], 40 if "in" in v else GAP) for v in galaxies if v is not g]
        busy += [(b["x"], b["y"], b["r"], 40) for b in out]
        busy.append((g["x"], g["y"] - 0.92 * g["r"], 0.15 * g["r"], 0))      # the name of the conference stands there
        free = lambda x, y, rr: all(math.hypot(x - ox, y - oy) >= rr + orr + gap for ox, oy, orr, gap in busy)   # noqa: E731,B023
        xy = None
        if o and ids[h] in old_gal and abs(old_gal[ids[h]]["r"] - g["r"]) < 0.05:
            x, y = o["x"] + g["x"] - old_gal[ids[h]]["x"], o["y"] + g["y"] - old_gal[ids[h]]["y"]
            if free(x, y, o["r"]):
                xy, r = (x, y), o["r"]
        tx, ty = kept_at.get((h, ids[w])) or (gal[w]["x"], gal[w]["y"])
        a0 = math.atan2(ty - g["y"], tx - g["x"])
        while xy is None:
            for part in (BRANCH_IN, 0.8, 0.5, 1.0, 0.35):
                d = nest_offset(g["r"], r, part)
                for k in range(361):
                    a = a0 + math.radians((k + 1) // 2 * (1 if k % 2 else -1))
                    x, y = g["x"] + d * math.cos(a), g["y"] + d * math.sin(a)
                    if free(x, y, r):
                        xy = (x, y)
                        break
                if xy:
                    break
            else:
                r = round(0.9 * r, 1)
        far = max(math.hypot(x, y) for x, y in local.values()) or 1.0
        f = (r - 30) / far                # the layout is made as big as the branch
        pos = {p: [round(x * f, 1), round(y * f, 1)] for p, (x, y) in sorted(local.items())}
        if o and r == o["r"]:
            pos = o["pos"]
        out.append({"c": ids[w], "in": ids[h], "x": round(xy[0], 1), "y": round(xy[1], 1), "r": r, "n": len(local), "pos": pos})
    return sorted(out, key=lambda b: (b["c"], b["in"]))


def squeeze_hosts(pos, home, galaxies):
    """A host galaxy grown to hold many workshops (it has "own" in galaxies.json) keeps its own people
    in the middle, inside the ring of its workshops: its own layout is shrunk towards its centre so that
    it fits into the free middle. Without this the host's people under the workshops would be pushed
    out of them by clear_workshops, and many would end up outside the galaxy, alone.
    Example: HPDC (own layout 3216 wide, workshops start 1993 from the centre): every HPDC circle comes
    0.6 times as far from the centre, a person at 3000 moves to about 1800.
    Only the positions shown are changed; data/galaxies.json keeps the layout itself.
    Returns the new positions and {galaxy: radius of its free middle} for the squeezed galaxies."""
    out, middle = dict(pos), {}
    for g in galaxies:
        ws = [w for w in galaxies if w.get("in") == g["c"] and "in2" not in w]
        if "own" not in g or not ws:
            continue
        free = min(math.hypot(w["x"] - g["x"], w["y"] - g["y"]) - w["r"] for w in ws) - 40
        mine = [p for p in pos if home[p] == g["c"]]
        far = max((math.hypot(pos[p][0] - g["x"], pos[p][1] - g["y"]) for p in mine), default=0)
        if free <= 0 or far <= 0:
            continue
        middle[g["c"]] = free
        f = min(1.0, free / far)
        for p in mine:
            x, y = pos[p]
            out[p] = [round(g["x"] + (x - g["x"]) * f, 1), round(g["y"] + (y - g["y"]) * f, 1)]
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
        for k in ("in", "in2"):
            if k in g:
                inner[g[k]].append(g)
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
            outside = math.hypot(x - g["x"], y - g["y"]) > g["r"]     # also a circle outside its galaxy
            if not outside and nearest(x, y, k, max(3 * usual, 80)) <= max(3 * usual, 80):
                continue
            dx, dy = g["x"] - x, g["y"] - y
            d = math.hypot(dx, dy)
            if d < 1:
                continue
            step, nx, ny = usual / 2, x, y
            for _ in range(int(d / step)):
                nx, ny = nx + dx / d * step, ny + dy / d * step
                if any(math.hypot(nx - w["x"], ny - w["y"]) < w["r"] + 15 for w in inner[c]):
                    continue
                m = nearest(nx, ny, k, 2 * usual)
                if 0.5 * usual <= m <= 2 * usual and math.hypot(nx - g["x"], ny - g["y"]) <= g["r"]:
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
    for rnd, g in [(rnd, g) for rnd in range(8) for g in galaxies]:
        if "in" not in g:
            continue
        h, wx, wy = g["in"], g["x"], g["y"]
        hs = {h, g.get("in2", h)}           # an event of two conferences held together clears both hosts
        inner = g["r"] + 15
        outer = inner + max(0.6 * g["r"], 200)

        def move(x, y, hc, rnd=rnd):
            dx, dy = x - wx, y - wy
            d = math.hypot(dx, dy)
            if d >= (outer if rnd == 0 else inner):      # later rounds: only circles still under it
                return None
            if d < 1e-6:
                dx, dy, d = 1.0, 0.0, 1.0
            nd = inner + d * (outer - inner) / outer
            # not under another workshop of the same host, and not out of the host either:
            # turn a little (first to one side, then to the other) until the spot is free
            a0 = math.atan2(dy, dx)
            hg = gal[hc]                    # the galaxy the circle belongs to
            best = None
            for k in range(72):
                a = a0 + (k + 1) // 2 * (1 if k % 2 else -1) * math.radians(5)
                x1, y1 = wx + nd * math.cos(a), wy + nd * math.sin(a)
                if math.hypot(x1 - hg["x"], y1 - hg["y"]) > hg["r"] - 15:
                    continue
                if any(math.hypot(x1 - o["x"], y1 - o["y"]) < o["r"] + 15 for o in nested if hc in (o["in"], o.get("in2"))):
                    continue
                best = (x1, y1)
                break
            if best is None:        # no free spot around this workshop: as before, straight out
                best = (wx + dx / d * nd, wy + dy / d * nd)
            return [round(best[0], 1), round(best[1], 1)]
        for hc in hs:
            for p in lives[hc]:
                m = move(*out[p], hc)
                if m:
                    out[p] = m
            for cp in guests[hc]:
                m = move(cp[1], cp[2], hc)
                if m:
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
    inner = collections.defaultdict(list)         # galaxy -> workshop galaxies inside it
    for g in galaxies:
        for k in ("in", "in2"):
            if k in g:
                inner[g[k]].append(g)
    taken = collections.defaultdict(set)          # galaxy -> occupied cells of a 12 x 12 grid
    cell = lambda x, y: (int(x // 12), int(y // 12))   # noqa: E731
    for p, (x, y) in pos.items():
        taken[home[p]].add(cell(x, y))
    near = collections.defaultdict(lambda: collections.defaultdict(set))   # person -> conference -> co-workers
    for k in {k for p in people for k in papers_of[p] + talks_of[p]}:
        it = items[k]
        for a in it["uniq"]:
            near[a][it["c"]].update(b for b in it["uniq"] if b != a)
    out = {}
    for p in sorted(people):
        confs = sorted(set(near[p]) - {home[p]})
        for c in confs:
            g = gal.get(c)
            if not g:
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
                w = gal[ws[0][1]]
                a = math.atan2(w["y"] - g["y"], w["x"] - g["x"]) + ((h % 1000) / 1000 - 0.5) * 0.5
                x0, y0 = g["x"] + 0.9 * middle[c] * math.cos(a), g["y"] + 0.9 * middle[c] * math.sin(a)
                r0 = 8
            elif ws:
                # alone here, but he or she also took part in a workshop inside this galaxy: next to that
                # workshop (the one with most co-workers), on its side facing the middle of the galaxy
                w = gal[ws[0][1]]
                dx, dy = g["x"] - w["x"], g["y"] - w["y"]
                d = math.hypot(dx, dy) or 1.0
                a = math.atan2(dy, dx) + ((h % 1000) / 1000 - 0.5) * 1.6     # spread over about 90 degrees
                x0, y0 = w["x"] + (w["r"] + 30) * math.cos(a), w["y"] + (w["r"] + 30) * math.sin(a)
                r0 = 8
            else:
                # near the edge of the galaxy (of its free middle, when it holds many workshops),
                # turned a little where that spot lies under a workshop inside it
                rim = 0.88 * (middle or {}).get(c, g["r"])
                a = (h % 3600) / 3600 * 2 * math.pi
                for k in range(72):
                    x0, y0 = g["x"] + rim * math.cos(a), g["y"] + rim * math.sin(a)
                    if not any(math.hypot(x0 - w["x"], y0 - w["y"]) < w["r"] + 15 for w in inner.get(c, ())):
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
    docs/parts/<id>.js       one conference: its papers, the people who took part in it (each with only the
                             papers of this conference) and the co-author links of its papers
    docs/parts/<id>.webp     the far picture of its galaxy (dots and lines, white on transparent), shown
                             before the part is loaded; <id>@<conference>.webp: the same for a branch of a workshop
    docs/parts/names.js      every name (for the search box), loaded at the first search
    docs/parts/people/<n>.js a people pack: PACK people near each other on the map, with all their papers and
                             everybody on them, so a person can be shown at once (pk = the pack of a person)
    Every person and paper keeps its number of the whole atlas, so the page can put any set of parts
    together and gets exactly the atlas it would get from one big file."""
    from PIL import Image, ImageDraw            # pip install pillow (only for the far pictures)
    P, PP, confs = atlas["people"], atlas["papers"], atlas["conferences"]
    talk = lambda q: q["k"] not in WORK_KINDS                                   # noqa: E731
    parts_dir = docs / "parts"
    parts_dir.mkdir(exist_ok=True)
    for old in parts_dir.iterdir():
        if old.suffix in (".js", ".webp"):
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
    files, info = {}, []
    gal = {g["c"]: g for g in atlas.get("galaxies") or []}
    for c, conf in enumerate(confs):
        ks = [k for k, q in enumerate(PP) if q["c"] == c]
        part = piece(c, ks, P, PP, cs_of, totals, talk, pack_of)
        who = [i for i, _q in part["people"]]
        ed = {(a, b): w for a, b, w in part["edges"]}
        body = "window.ATLAS_PART(" + js(part) + ");\n"
        name = conf["id"]
        (parts_dir / f"{name}.js").write_text(body, encoding="utf-8")
        h = hashlib.md5(body.encode("utf-8")).hexdigest()[:10]
        entry = {"js": f"parts/{name}.js?v={h}", "bytes": len(body.encode("utf-8")), "people": len(who),
                 "papers": sum(1 for k in ks if PP[k]["k"] == "paper"), "works": sum(1 for k in ks if not talk(PP[k]))}
        g = gal.get(c)
        if g:
            entry["far"] = far_picture(parts_dir / f"{name}.webp", g, c, P, PP, ks, ed, Image, ImageDraw)
        for k, b in enumerate(atlas.get("branches") or []):       # the far pictures of its branches
            if b["c"] == c:
                there = [kk for kk in ks if PP[kk]["n"] in b["e"]]
                links = collections.Counter(pr for kk in there if not talk(PP[kk]) for a in [PP[kk]["a"]]
                                            for pr in ((min(x, y), max(x, y)) for n, x in enumerate(a) for y in a[n + 1:]))
                b["far"] = far_picture(parts_dir / f"{name}@{confs[b['in']]['id']}.webp", b, c, P, PP, there, links, Image, ImageDraw, k)
        files[c] = entry
    # people packs: to show one person, the page needs this person's papers and co-authors, not whole
    # conferences. A pack holds PACK people who are near each other on the map (co-authors mostly are),
    # all their papers and everybody on them.
    pack_dir = parts_dir / "people"
    pack_dir.mkdir(exist_ok=True)
    for old in pack_dir.iterdir():
        if old.suffix == ".js":
            old.unlink()
    members = [order[n:n + PACK] for n in range(0, len(order), PACK)]
    packs = []
    for b, mem in enumerate(members):
        kset = {k for i in mem for k in P[i]["p"]}
        body = "window.ATLAS_PART(" + js(piece("p" + str(b), sorted(kset), P, PP, cs_of, totals, talk, pack_of, slim=set(mem))) + ");\n"
        (pack_dir / f"{b}.js").write_text(body, encoding="utf-8")
        packs.append(f"parts/people/{b}.js?v={hashlib.md5(body.encode('utf-8')).hexdigest()[:10]}")
    # every name, for the search box (and for an address that names a person): number = place in this list
    names = [[q["id"], q["name"], q["al"], totals[i][4], len(q["p"]), cs_of[i], pack_of[i]] for i, q in enumerate(P)]
    body = "window.ATLAS_NAMES(" + js(names) + ");\n"
    (parts_dir / "names.js").write_text(body, encoding="utf-8")
    index = {k: v for k, v in atlas.items() if k not in ("people", "papers", "edges")}
    index.update({"people": [], "papers": [], "edges": [],
                  "split": {"np": len(P), "nk": len(PP), "years": [min(q["y"] for q in PP), max(q["y"] for q in PP)],
                            "parts": {str(c): f for c, f in files.items()},
                            "names": f"parts/names.js?v={hashlib.md5(body.encode('utf-8')).hexdigest()[:10]}",
                            "packs": packs,
                            "summary": start_numbers(atlas, totals, cs_of, pack_of)}})
    (docs / "atlas.js").write_text("window.ATLAS = " + js(index) + ";\n", encoding="utf-8")


PACK = 300          # people per people pack (docs/parts/people/<n>.js)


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
    ed = collections.Counter()
    for k in ks if slim is None else ():
        if not talk(PP[k]):
            a = PP[k]["a"]
            ed.update((min(x, y), max(x, y)) for n, x in enumerate(a) for y in a[n + 1:] if x != y)

    def person(i):
        q = dict(P[i], p=[k for k in P[i]["p"] if k in kset], cs=cs_of[i], t=totals[i], pk=pack_of[i])
        if len(cs_of[i]) > 1:                   # topics of all the person's papers: [conference, topic, number]
            n = collections.Counter((PP[k]["c"], PP[k]["tp"]) for k in P[i]["p"] if "tp" in PP[k])
            q["tq"] = [[c, tp, m] for (c, tp), m in sorted(n.items())]
        if slim is not None and i not in slim:
            for f in SLIM:
                q.pop(f, None)
            q["sl"] = 1
        return q
    return {"c": c,
            "people": [[i, person(i)] for i in who],
            "papers": [[k, PP[k]] for k in ks],
            "edges": [[a, b, w] for (a, b), w in sorted(ed.items())]}


def far_picture(path, g, c, P, PP, ks, ed, Image, ImageDraw, branch=None):
    """The far picture of one galaxy, like the page draws it: faint lines of joint papers, dots of people.
    `branch`: the number of a branch (then g is this branch, see place_branches)."""
    R = g["r"] * 1.05
    S = int(round(max(256, min(1024, R / 3))))
    k = S / (2 * R)
    X, Y = (lambda v: (v - g["x"] + R) * k), (lambda v: (v - g["y"] + R) * k)    # noqa: E731
    where = {}                                    # person -> his or her circle in this galaxy
    for i in {a for kk in ks for a in PP[kk]["a"]}:
        q = P[i]
        if branch is not None:
            where.update({i: (x, y) for b, x, y in q.get("bp", []) if b == branch})
        elif q.get("h") == c:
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
    Image.merge("LA", (Image.new("L", (S, S), 255), im)).save(path, "WEBP", quality=60, method=6)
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


def load_sources():
    cfg = load_yaml(DATA / "sources.yaml", {})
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
    return cfg, confs


def join_people(confs, decisions):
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

    def join(a, b, why):
        if not can_join(a, b, checked=why == "checked"):
            return False
        ra, rb = uf.find(a), uf.find(b)
        uf.join(ra, rb)
        r = uf.find(ra)
        members[r] = members.pop(ra, set()) | members.pop(rb, set()) | members.get(r, set())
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
    for key, ns in sorted(by_key.items()):
        for b in ns[1:]:
            join(ns[0], b, "same name")
    # 4. short and long spellings, only when there is exactly one way
    by_sur = collections.defaultdict(list)
    for n in nodes:
        given, sur = name_parts(info[n]["name"])
        by_sur[sur].append((n, given))
    for sur, lst in by_sur.items():
        cand = {}
        # two given names can only fit when they start with the same letter (or one is missing), so a person is
        # compared with the people of that letter, not with all thousands called Wang; the order stays that of lst
        at = {n: uf.find(n) for n, _ in lst}
        same = {x: [(m, g2) for m, g2 in lst if not g2 or g2[0][:1] == x] for x in {g[0][:1] for _, g in lst if g}}
        for n, g in lst:
            cand[n] = [(m, g2) for m, g2 in (same[g[0][:1]] if g else lst) if m[0] != n[0] and at[m] != at[n]
                       and given_compatible(g, g2) and pair_ok(info[n]["name"], g, info[m]["name"], g2)]
        for n, g in lst:
            roots = {uf.find(m) for m, _ in cand[n]}
            if len(roots) != 1:
                continue
            m, g2 = cand[n][0]
            back = {uf.find(x) for x, _ in cand[m]}
            if len(back) == 1 and all(given_compatible(x[1], y[1]) for x in cand[n] for y in cand[n]):
                join(n, m, "initials" if has_initial(g) or has_initial(g2) else "middle name")
    return nodes, info, {n: uf.find(n) for n in nodes}, how


def main():
    recompute = "--layout" in sys.argv
    cfg, confs = load_sources()
    decisions = load_yaml(DATA / "people.yaml", {})
    nodes, info, root, how = join_people(confs, decisions)

    conferences = [{"id": ex["conference"]["id"], "short": ex["conference"]["short"], "name": ex["conference"]["name"],
                    "site": ex["conference"]["site"], "repo": ex["conference"]["repo"],
                    "edition_word": ex["conference"].get("edition_word") or "meeting"} for ex in confs]
    # one combined person per root
    groups = collections.defaultdict(list)
    for n in nodes:
        groups[root[n]].append(n)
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
                              "talks": sum(1 for it in ex["items"] if it["edition"] == e["n"] and it["kind"] in TALK_KINDS)})
        for it in ex["items"]:
            items.append({**it, "c": c, "u": web.get(it["edition"], ""),
                          "pp": [dict(a, pid=person_of[(c, a["id"])]) for a in it["people"]]})
    # the topic of every paper and poster (by the words of its title), and the share of each topic in a conference
    topics = load_topics()
    for it in items:
        if it["kind"] in WORK_KINDS and topics:
            it["tp"] = topic_of(it["title"], topics)
    for c, conf in enumerate(conferences):
        n = collections.Counter(it["tp"] for it in items if it["c"] == c and it.get("tp", -1) >= 0)
        conf["tp"] = [[k, v] for k, v in sorted(n.items(), key=lambda x: (-x[1], x[0]))]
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
    branches, in_branch = [], collections.defaultdict(list)
    if cfg.get("layout") == "galaxies":
        # each person's home: the conference with most of his or her papers (talks count when no paper)
        home = {}
        for p in people:
            per = collections.Counter(items[k]["c"] for k in (papers_of[p] or talks_of[p]))
            home[p] = min(per, key=lambda c: (-per[c], conferences[c]["short"])) if per else 0
        # the galaxies are kept in data/galaxies.json and laid out again only when people or homes change
        # (or with --layout), so a build without new data gives the same page
        gfile = DATA / "galaxies.json"
        saved = json.loads(gfile.read_text(encoding="utf-8")) if gfile.exists() else {}
        ids = [c["id"] for c in conferences]
        ties = galaxy_ties(people, items, papers_of, talks_of)
        hosts = galaxy_hosts(confs, ids)       # workshops held inside a conference
        kept_at = {}
        if recompute or not saved:
            # --layout (or the very first build): the whole universe is laid out again
            pos, galaxies, links = galaxy_layout(people, edges + talk_edges, home, len(conferences), ties, hosts)
        else:
            # new people or a new conference: only what changed is laid out, the rest keeps its place
            members = collections.Counter(c for p in people for c in {items[k]["c"] for k in papers_of[p] + talks_of[p]})
            pos, galaxies = update_galaxies(people, edges + talk_edges, home, ids, saved, ties, hosts, members, kept_at)
            links = [[a, b, w] for a, b, w in ties]
        # a workshop held with several conferences in different years: a branch in each of the others
        spec = workshop_branches(confs, ids, hosts)
        branches = place_branches(spec, items, people, galaxies, ids, saved, kept_at)
        write_json(gfile, {"confs": ids, "home": dict(sorted(home.items())), "pos": dict(sorted(pos.items())),
                           "galaxies": galaxies, "branches": branches})
        pos, middle = squeeze_hosts(pos, home, galaxies)     # a host full of workshops: its people in the middle
        # for the circles of a conference a branch is one more workshop inside it: they make room for it
        shown = galaxies + [{"c": f"branch{k}", "in": ids.index(b["in"]), "x": b["x"], "y": b["y"], "r": b["r"]}
                            for k, b in enumerate(branches)]
        copies = galaxy_copies(people, items, papers_of, talks_of, home, pos, shown, middle)
        pos = clear_workshops(pos, copies, home, shown)      # host circles out from under a workshop inside
        pos = pull_lonely(pos, copies, home, shown)          # a circle far from everyone: in among the others
        for k, b in enumerate(branches):                     # everyone's circles in the branches (person.bp)
            for p, (x, y) in b["pos"].items():
                in_branch[p].append([k, round(b["x"] + x, 1), round(b["y"] + y, 1)])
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
                    **({"bp": in_branch[p]} if p in in_branch else {}),
                    "p": sorted(papers_of[p] + talks_of[p])} for p in order],
        "edges": [[idx[a], idx[b], w] for (a, b), w in sorted(edges.items())],
        "groups": [n for _, n in sorted(comp.items(), key=lambda x: (-x[1], x[0]))],
        **({"galaxies": galaxies, "galaxy_links": links} if galaxies else {}),
        # branches: c = workshop, in = conference, e = the meetings held there (see workshop_branches)
        **({"branches": [{"c": ids.index(b["c"]), "in": ids.index(b["in"]), **{k: b[k] for k in ("x", "y", "r", "n")},
                          "e": spec[(ids.index(b["c"]), ids.index(b["in"]))]} for b in branches]} if branches else {}),
    }
    shorts = [c["conference"]["short"] for c in confs]
    names = " and ".join([", ".join(shorts[:-1]), shorts[-1]]) if len(shorts) > 1 else "".join(shorts)
    stamp_page(ROOT, cfg["name"], f"Who wrote with whom at {names}: one map of authors across scientific conferences.")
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
    print(f"{len(conferences)} conferences, {stats['papers']} papers, {len(people)} people, "
          f"{len(multi)} in several conferences, {len(edges)} links, largest group {stats['largest_group']} -> docs/atlas.js")


if __name__ == "__main__":
    main()
