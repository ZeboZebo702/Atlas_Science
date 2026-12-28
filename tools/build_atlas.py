"""Build the authors atlas of one conference from its programme files.

Input:  data/atlas.yaml, data/workshops.yaml, data/programs/*.txt, data/people.yaml, data/layout.json
Output: docs/atlas.js        data for the viewer (window.ATLAS = {...})
        docs/exchange.json   the same data in the shared format of all conference atlases
                             (CONFERENCE-ATLAS.md); a combined atlas reads it
        data/authors.csv     one line per person: name, papers, co-authors...
        data/papers.csv      one line per paper or talk: workshop, year, title, people
        data/stats.json      totals (authors, papers, groups...)
        data/name-review.md  names that a human should check (a working list: kept out of git)

Papers and talks: most items are papers of the workshop. The programmes also
have keynotes, invited talks, other talks (contest results, benchmark news)
and panels. They are kept, marked with their kind, but all numbers about
papers, co-author links and groups use the papers only. A panel never makes
co-authors: sitting on one stage is not writing together. The programmes also
name the chair of most sessions (kind "session"): kept as a role, no link.

Run:  python3 tools/build_atlas.py            (keeps old positions)
      python3 tools/build_atlas.py --layout   (new positions for everyone; needs networkx)

How a person is found (in simple words):
1. Workshop papers are often not in dblp, so we start from the name as printed.
   Two items with the same name (ignoring accents, dots and case) are one person.
2. Short and long spellings of one name are joined: "R. Brayton",
   "Robert Brayton" and "Robert K. Brayton" become one person, but only when
   there is exactly one way to do it. "Y. Li" stays alone when the atlas has
   both a "Yinghua Li" and a "Yingjie Li".
3. Our file data/people.yaml can join two names ("same") or keep them apart
   ("different"), with the evidence.
4. What is still unclear goes to data/name-review.md.
"""
import collections
import re
import csv
import json
import math
import random
import sys

from atlas_lib import (CONFIDENCE, DATA, DOCS, PROGRAMS, ROLE_KINDS, ROOT, TALK_KINDS, WORK_KINDS, config, fold, load_yaml, name_key,
                       name_parts, parse_program, title_key, workshops, write_json)


OTHER_WORK = tuple(k for k in WORK_KINDS if k not in ("paper", "poster"))      # industry, demo, journal


class Union:
    def __init__(self):
        self.up = {}

    def find(self, x):
        self.up.setdefault(x, x)
        while self.up[x] != x:
            self.up[x] = self.up[self.up[x]]
            x = self.up[x]
        return x

    def join(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.up[rb] = ra


def load_items(ws, prefix):
    """Read every programme file named in workshops.yaml."""
    items, seen, nth = [], {}, collections.Counter()
    for w in ws:
        if not w.get("program"):
            continue
        path = PROGRAMS / w["program"]
        nth[w["year"]] += 1          # two editions in one year: ids 2019:000... and 2019b:000...
        sfx = "" if nth[w["year"]] == 1 else "abcdefgh"[nth[w["year"]] - 1]
        for k, it in enumerate(parse_program(path)):
            it.update({"n": w["n"], "year": w["year"], "url": w.get("web", ""),
                       "id": f"{prefix}{w['year']}{sfx}:{k:03d}", "file": w["program"]})
            if it["kind"] in WORK_KINDS:
                key = (w["n"], title_key(it["title"]))
                if key in seen:
                    raise SystemExit(f"{path.name}:{it['line']}: the same paper twice: {it['title']}")
                seen[key] = it
            items.append(it)
    return items


def given_compatible(g1, g2):
    """'jie hong' vs 'j h' or 'jie hong roland' -> True; 'paul' vs 'reto' -> False."""
    if not g1 or not g2:
        return True
    a, b = (g1, g2) if len(g1) <= len(g2) else (g2, g1)
    for x, y in zip(a, b):
        if x == y:
            continue
        if len(x) == 1 and y.startswith(x) or len(y) == 1 and x.startswith(y):
            continue
        return False
    return True


# "H-Y Wang", "T.-S. Kim": two initials joined by a hyphen stand for a given name of two
# parts (Huey-Yih, Tae-Sung). Such a spelling is never joined to a one-word given name
# ("Hanyu Wang", "Taemin Kim"), which would be another person.
PAIR = re.compile(r"(^|\s)[A-Za-z]\.?\s?-\s?[A-Za-z]\b")


def pair_ok(name1, g1, name2, g2):
    for name, other in ((name1, g2), (name2, g1)):
        if PAIR.search(name) and len(other) < 2:
            return False
    return True


def has_initial(given):
    return any(len(w) == 1 for w in given)


def short_given(name):
    """True when the first name is only an initial (or missing): 'R. Brayton', 'Brayton'."""
    given, _ = name_parts(name)
    return not given or len(given[0]) == 1


def assign_people(items, decisions):
    """Give every person of every item a person id. Returns (names, how) per person id."""
    spell = collections.defaultdict(collections.Counter)   # key -> spellings
    full_name = {}                                         # key -> the name the key is made from
    for it in items:
        for a in it["authors"]:
            # "C. Liu {C. L. Liu}": printed as "C. Liu", but this person is "C. L. Liu"
            a["key"] = name_key(a.get("as") or a["name"])
            spell[a["key"]][a["name"]] += 1
            full_name.setdefault(a["key"], a.get("as") or a["name"])
    blocked = set()
    for d in decisions.get("different") or []:
        for x in d["ids"]:
            for y in d["ids"]:
                if x != y:
                    blocked.add((x, y))
    decided = {k for kind in ("same", "different") for d in decisions.get(kind) or [] for k in d["ids"]}
    unknown = sorted(decided - set(spell))
    if unknown:
        raise SystemExit("data/people.yaml names ids that are in no programme: " + ", ".join(unknown))
    uf = Union()
    for k in spell:
        uf.find(k)
    how = {}                                   # key -> why it was joined
    for d in decisions.get("same") or []:
        for other in d["ids"][1:]:
            uf.join(d["ids"][0], other)
    # join short and long spellings of one name when there is exactly one way
    by_sur = collections.defaultdict(list)
    raw_of = {}
    for k in spell:
        given, sur = name_parts(full_name[k])
        by_sur[sur].append((k, given))
        raw_of[k] = full_name[k]
    # A pair of spellings is joined only when, seen from EACH side, all the
    # matching spellings agree with each other ("C. Wang" fits "Chun-Yao Wang"
    # and "Cheng Wang", so it is joined to neither).
    ambiguous = []
    for sur, keys in by_sur.items():
        cand, ok = {}, {}
        for k, g in keys:
            cand[k] = [(k2, g2) for k2, g2 in keys if k2 != k and given_compatible(g, g2)
                       and pair_ok(raw_of[k], g, raw_of[k2], g2) and (k, k2) not in blocked]
            ok[k] = all(given_compatible(x[1], y[1]) for x in cand[k] for y in cand[k])
        for k, g in keys:
            if not cand[k]:
                continue
            if not ok[k]:
                if has_initial(g) and k not in decided:
                    ambiguous.append((k, [x[0] for x in cand[k]]))
                continue
            for k2, g2 in cand[k]:
                if ok[k2] and uf.find(k) != uf.find(k2):
                    uf.join(k, k2)
                    kind = "initials" if has_initial(g) or has_initial(g2) else "middle"
                    how[k] = how.get(k) or kind
                    how[k2] = how.get(k2) or kind
    for it in items:
        for a in it["authors"]:
            a["pid"] = uf.find(a["key"])
    names = collections.defaultdict(collections.Counter)
    keys_of = collections.defaultdict(set)
    for k, c in spell.items():
        names[uf.find(k)].update(c)
        keys_of[uf.find(k)].add(k)
    return names, keys_of, how, ambiguous


BIG = 10000   # a group bigger than this is laid out by igraph (networkx: 12 minutes for 10,000 circles, hours for 40,000)


def big_layout(sub):
    """Positions for a very big group: the Fruchterman-Reingold method of igraph with a grid
    (it compares a circle only with its neighbours on the grid, so it takes seconds, not hours)."""
    try:
        import igraph as ig
    except ImportError:
        raise SystemExit(f"--layout of a group bigger than {BIG} needs igraph: pip install igraph")
    nodes = sorted(sub)
    ix = {n: i for i, n in enumerate(nodes)}
    g = ig.Graph(n=len(nodes), edges=sorted((min(ix[a], ix[b]), max(ix[a], ix[b])) for a, b in sub.edges()))
    rnd, side = random.Random(7), math.sqrt(len(nodes))
    start = [[rnd.uniform(-side, side), rnd.uniform(-side, side)] for _ in nodes]
    ig.set_random_number_generator(random.Random(7))      # the same positions at every run
    xy = g.layout_fruchterman_reingold(niter=500, grid="grid", seed=start)
    return {n: (xy[i][0], xy[i][1]) for i, n in enumerate(nodes)}


def layout(people, edges, old, recompute):
    """Positions of the circles. Big groups in the middle, small ones around."""
    pos = {} if recompute else {k: v for k, v in old.items() if k in people}
    missing = [p for p in people if p not in pos]
    if (recompute or not pos) and missing:
        try:
            import networkx as nx
        except ImportError:
            raise SystemExit("--layout needs networkx: pip install networkx")
        g = nx.Graph()
        g.add_nodes_from(people)
        for (a, b), w in edges.items():
            g.add_edge(a, b, weight=w)
        comps = sorted(nx.connected_components(g), key=lambda c: (-len(c), min(c)))
        placed, ring, angle = [], 0.0, 0.0
        order = {p: i for i, p in enumerate(people)}
        for comp in comps:
            # a new graph with the circles in the order of `people`: a subgraph view would keep the order
            # of the set, which changes from run to run, and so would the positions
            sub = nx.Graph()
            sub.add_nodes_from(sorted(comp, key=order.get))
            sub.add_edges_from(sorted(g.subgraph(comp).edges(data=True), key=lambda e: (order[e[0]], order[e[1]])))
            k = len(comp)
            if k == 1:
                local = {next(iter(comp)): (0.0, 0.0)}
            elif k > BIG:
                local = big_layout(sub)
            else:
                local = nx.spring_layout(sub, seed=7, k=1.0 / math.sqrt(k), iterations=200 if k < 400 else 120)
            r = 40 * math.sqrt(k)
            xs = [p[0] for p in local.values()]
            ys = [p[1] for p in local.values()]
            cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
            span = max(max(xs) - min(xs), max(ys) - min(ys), 1e-9)
            if not placed:
                center = (0.0, 0.0)
                ring = r + 40
            else:
                # walk around a spiral until the group does not touch earlier ones
                while True:
                    center = (ring * math.cos(angle), ring * math.sin(angle))
                    if all(math.hypot(center[0] - x, center[1] - y) > r + rr + 6 for x, y, rr in placed):
                        break
                    angle += max(0.05, (r + 6) / max(ring, 1))
                    if angle > 2 * math.pi:
                        angle -= 2 * math.pi
                        ring += 2 * r + 6
            placed.append((center[0], center[1], r))
            scale = 2 * r / span if k > 1 else 0
            for node, (x, y) in local.items():
                pos[node] = [round(center[0] + (x - cx) * scale, 1), round(center[1] + (y - cy) * scale, 1)]
    rnd = random.Random(1)
    for _ in range(3):                       # new people next to new people: a few rounds
        for p in people:
            if p in pos:
                continue                     # new person, no stored place: put near a co-author
            near = [pos[b if a == p else a] for (a, b) in edges if p in (a, b) and (b if a == p else a) in pos]
            if near:
                base = near[0]
                pos[p] = [round(base[0] + rnd.uniform(-30, 30), 1), round(base[1] + rnd.uniform(-30, 30), 1)]
    alone = sorted(p for p in people if p not in pos)
    if alone:                                # nobody to stand next to: a ring around everything
        r = 60 + max((math.hypot(x, y) for x, y in pos.values()), default=0)
        for k, p in enumerate(alone):
            a = 2 * math.pi * k / len(alone)
            pos[p] = [round(r * math.cos(a), 1), round(r * math.sin(a), 1)]
    return pos


def stamp_page(root, title, desc, joint=False):
    """The page docs/index.html is the same in every atlas; only its title and description differ.
    The logo for links to the page belongs to the joint atlas alone, a conference atlas leaves it out."""
    page = (root if root == DOCS or root.name == "docs" else root / "docs") / "index.html"   # a repository or its page folder
    html = page.read_text(encoding="utf-8")
    t = title.replace("&", "&amp;")
    if not joint:
        html = re.sub(r"<!-- joint atlas only.*?<!-- /joint atlas only -->\n", "", html, flags=re.S)
    html = re.sub(r"<title>.*?</title>", f"<title>{t}</title>", html, count=1)
    html = re.sub(r'<meta property="og:title" content="[^"]*">',
                  '<meta property="og:title" content="' + t.replace('"', "&quot;") + '">', html, count=1)
    html = re.sub(r'<meta name="description" content="[^"]*">',
                  '<meta name="description" content="' + desc.replace("&", "&amp;") + '">', html, count=1)
    html = re.sub(r'<h1 id="h1">.*?</h1>', f'<h1 id="h1">{t}</h1>', html, count=1)
    page.write_text(html, encoding="utf-8")


def main():
    recompute = "--layout" in sys.argv
    cfg = config()
    ws = workshops()
    decisions = load_yaml(DATA / "people.yaml", {})
    items = load_items(ws, cfg["id"])
    names, keys_of, how, ambiguous = assign_people(items, decisions)

    papers_of = collections.defaultdict(list)    # papers, posters, demonstrations... of a person (joint work)
    talks_of = collections.defaultdict(list)     # talks, panels and chaired sessions of a person
    coauthors = collections.defaultdict(set)
    edges = collections.Counter()                # co-authors of papers
    talk_edges = collections.Counter()           # co-speakers of a talk (not a panel)
    for it in items:
        uniq = list(dict.fromkeys(a["pid"] for a in it["authors"]))
        it["people"] = uniq
        talk = it["kind"] not in WORK_KINDS
        for a in uniq:
            (talks_of if talk else papers_of)[a].append(it)
        pairs = [(a, b) for i, a in enumerate(uniq) for b in uniq[i + 1:]]
        if talk:
            if it["kind"] not in ("panel",) + ROLE_KINDS:
                for a, b in pairs:
                    talk_edges[tuple(sorted((a, b)))] += 1
            continue
        for a, b in pairs:
            coauthors[a].add(b)
            coauthors[b].add(a)
            edges[tuple(sorted((a, b)))] += 1

    people = {}
    for pid, counter in names.items():
        # the name: the spelling used most often, among those with a written-out first name
        # ("Robert Brayton" 10 times beats "Robert K. Brayton" 3 times and "R. Brayton" 20 times);
        # then the longer one. The others are "also written as".
        spell = sorted(counter.items(), key=lambda x: (short_given(x[0]), -x[1], -len(fold(x[0])), x[0]))
        people[pid] = {"id": pid, "name": spell[0][0], "aliases": [s for s, _ in spell[1:]],
                       "dblp": [], "orcid": "", "affiliations": [], "notes": []}
    person_of_key = {}                       # key -> first person that has it (one look-up, not a search per line)
    for p in people:
        for k in keys_of[p]:
            person_of_key.setdefault(k, p)
    for inf in decisions.get("info") or []:
        pid = person_of_key.get(inf["id"])
        if pid:
            p = people[pid]
            p["dblp"] = [inf["dblp"]] if inf.get("dblp") else p["dblp"]
            p["orcid"] = inf.get("orcid", "") or p["orcid"]
            p["affiliations"] = inf.get("affiliations") or p["affiliations"]
            if inf.get("name"):
                # the chosen display name; every other spelling stays in "also written as"
                spellings = [p["name"]] + p["aliases"]
                p["name"] = inf["name"]
                p["aliases"] = [x for x in spellings if x != inf["name"]]

    # confidence: how sure we are that this circle is exactly one real person
    conf, why = {}, {}
    for pid in people:
        ks = keys_of[pid]
        kinds = {how.get(k) for k in ks} - {None}
        if not papers_of[pid]:
            conf[pid], why[pid] = "medium", "speaker or session chair only, known by name"
        elif "initials" in kinds:
            # was a short spelling joined to a long one? Shared co-authors make it sure.
            full = {k for k in ks if not any(len(w) == 1 for w in k[5:].split("-")[:-1])}
            short = ks - full
            co_s = {b for it in papers_of[pid] for a in it["authors"] if a["key"] in short for b in it["people"]}
            co_f = {b for it in papers_of[pid] for a in it["authors"] if a["key"] in full for b in it["people"]}
            if (co_s & co_f) - {pid}:
                conf[pid], why[pid] = "high", "short and full spellings of one name, with shared co-authors"
            else:
                conf[pid], why[pid] = "medium", "short spelling (initials) joined to the only matching full name; no shared co-author"
        elif "middle" in kinds:
            conf[pid], why[pid] = "high", "one name, written with and without a middle name"
        else:
            conf[pid], why[pid] = "high", "one spelling of the name"
    for k, cand in ambiguous:
        pid = next(p for p in people if k in keys_of[p])
        conf[pid], why[pid] = "low", "initials that fit several people; not joined"
    for kind in ("same", "different"):
        for d in decisions.get(kind) or []:
            for k in d["ids"]:
                pid = next((p for p in people if k in keys_of[p]), None)
                if pid:
                    conf[pid], why[pid] = d["confidence"], f"checked ({kind}): {d['evidence']}"
    for pid, p in people.items():
        p["confidence"], p["why"] = conf[pid], why[pid]

    # groups of authors linked by co-authorship chains (papers only;
    # a speaker or chair without a paper is in no group: group -1)
    uf = Union()
    for pid in people:
        if papers_of[pid]:
            uf.find(pid)
    for a, b in edges:
        uf.join(a, b)
    comp = collections.Counter(uf.find(p) for p in people if papers_of[p])
    comp_rank = {root: i for i, (root, _) in enumerate(sorted(comp.items(), key=lambda x: (-x[1], x[0])))}
    group_of = {pid: comp_rank[uf.find(pid)] if papers_of[pid] else -1 for pid in people}

    old = json.loads((DATA / "layout.json").read_text(encoding="utf-8")) if (DATA / "layout.json").exists() else {}
    pos = layout(people, edges + talk_edges, old, recompute)
    write_json(DATA / "layout.json", dict(sorted(pos.items())))

    order = sorted(people, key=lambda i: (-len(papers_of[i]), -len(talks_of[i]), people[i]["name"]))
    idx = {pid: i for i, pid in enumerate(order)}
    item_list = sorted(items, key=lambda it: (it["year"], it["id"]))
    pidx = {it["id"]: i for i, it in enumerate(item_list)}
    is_talk = lambda it: it["kind"] in TALK_KINDS            # noqa: E731

    meta = {k: cfg[k] for k in ("id", "short", "name", "edition_word", "repo", "site", "intro", "gaps", "talks_note")}
    meta.update({k: cfg[k] for k in ("contact_code",) if cfg.get(k)})   # e-mail for suggestions and corrections
    atlas = {
        "meta": meta,
        "workshops": [{"n": w["n"], "year": w["year"], "place": w["place"], "dates": w["dates"],
                       "web": w.get("web", ""), "has": bool(w.get("program")),
                       "papers": sum(1 for it in items if it["n"] == w["n"] and it["kind"] == "paper"),
                       "posters": sum(1 for it in items if it["n"] == w["n"] and it["kind"] == "poster"),
                       **{k: m for k in OTHER_WORK if (m := sum(1 for it in items if it["n"] == w["n"] and it["kind"] == k))},
                       "talks": sum(1 for it in items if it["n"] == w["n"] and is_talk(it))} for w in ws],
        "papers": [{"n": it["n"], "y": it["year"], "t": it["title"], "u": it["url"], "k": it["kind"],
                    "s": it["session"], **({"tr": it["track"]} if it.get("track") else {}),
                    "a": [idx[a] for a in it["people"]],
                    **({"r": [[idx[a["pid"]], a["role"]] for a in it["authors"] if a.get("role") and a["role"] != "chair"]}
                       if any(a.get("role") and a["role"] != "chair" for a in it["authors"]) else {})}
                   for it in item_list],
        "people": [{"id": pid, "name": people[pid]["name"], "al": people[pid]["aliases"],
                    "dblp": people[pid]["dblp"], "orcid": people[pid]["orcid"],
                    "aff": people[pid]["affiliations"], "c": people[pid]["confidence"],
                    "why": people[pid]["why"], "g": group_of[pid],
                    "x": pos[pid][0], "y": pos[pid][1],
                    "p": sorted(pidx[it["id"]] for it in papers_of[pid] + talks_of[pid])} for pid in order],
        "edges": [[idx[a], idx[b], w] for (a, b), w in sorted(edges.items())],
        "groups": [n for _, n in sorted(comp.items(), key=lambda x: (-x[1], x[0]))],
    }
    stamp_page(DOCS, f"{cfg['short']} Authors Atlas", f"Who wrote with whom at the {cfg['name']} ({cfg['short']}).")
    out = DOCS / "atlas.js"
    out.write_text("window.ATLAS = " + json.dumps(atlas, ensure_ascii=False, separators=(",", ":")) + ";\n",
                   encoding="utf-8")

    with open(DATA / "authors.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["person_id", "name", "other_spellings", "papers", "industry_papers", "demonstrations", "posters",
                    "journal_papers", "talks", "sessions_chaired",
                    "first_year", "last_year", "workshops", "coauthors", "group_rank", "confidence", "why"])
        for pid in order:
            pl = papers_of[pid] + talks_of[pid]
            w.writerow([pid, people[pid]["name"], "; ".join(people[pid]["aliases"]),
                        *(sum(1 for q in papers_of[pid] if q["kind"] == k) for k in WORK_KINDS),
                        sum(1 for q in talks_of[pid] if q["kind"] in TALK_KINDS),
                        sum(1 for q in talks_of[pid] if q["kind"] in ROLE_KINDS),
                        min(p["year"] for p in pl), max(p["year"] for p in pl),
                        " ".join(str(y) for y in sorted({p["year"] for p in pl})), len(coauthors[pid]),
                        group_of[pid], people[pid]["confidence"], people[pid]["why"]])
    with open(DATA / "papers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["edition", "year", "kind", "title", "people", "session", "track", "programme"])
        for it in item_list:
            w.writerow([it["n"], it["year"], it["kind"], it["title"],
                        "; ".join(people[a["pid"]]["name"] + (f" ({a['role']})" if a.get("role") and a["role"] != "chair" else "")
                                  for a in it["authors"]),
                        it["session"], it.get("track", ""), it["file"]])

    # The shared format (CONFERENCE-ATLAS.md): what a combined atlas of many conferences reads.
    exchange = {
        "format": "conference-atlas-exchange", "version": 1,
        "conference": {k: cfg[k] for k in ("id", "short", "name", "edition_word", "repo", "site")},
        "editions": [{"n": w["n"], "year": w["year"], "dates": w["dates"], "place": w["place"],
                      "web": w.get("web", ""), "programme": bool(w.get("program")),
                      # held inside (together with) another conference that year: its atlas id
                      **({"host": w["host"]} if w.get("host") else {})} for w in ws],
        "people": [{"id": pid, "name": people[pid]["name"], "aliases": people[pid]["aliases"],
                    "dblp": people[pid]["dblp"], "orcid": people[pid]["orcid"],
                    "affiliations": people[pid]["affiliations"], "confidence": people[pid]["confidence"],
                    "why": people[pid]["why"]} for pid in order],
        "items": [{"id": it["id"], "edition": it["n"], "year": it["year"], "kind": it["kind"], "title": it["title"],
                   "session": it["session"], **({"track": it["track"]} if it.get("track") else {}),
                   "people": [{"id": a["pid"], "as_printed": a["name"],
                               **({"role": a["role"]} if a.get("role") else {})} for a in it["authors"]]}
                  for it in item_list],
    }
    write_json(DOCS / "exchange.json", exchange)

    sizes = atlas["groups"]
    stats = {
        "workshops_total": len(ws),
        "workshops_with_programme": sum(1 for w in ws if w.get("program")),
        "papers": sum(1 for it in items if it["kind"] == "paper"),
        "posters": sum(1 for it in items if it["kind"] == "poster"),
        **{k: m for k in OTHER_WORK if (m := sum(1 for it in items if it["kind"] == k))},
        "talks": sum(1 for it in items if is_talk(it)),
        "talks_by_kind": {k: sum(1 for it in items if it["kind"] == k) for k in TALK_KINDS},
        "sessions": sum(1 for it in items if it["kind"] in ROLE_KINDS),
        "sessions_with_chairs": sum(1 for it in items if it["kind"] in ROLE_KINDS and it["authors"]),
        "authors": sum(1 for pid in people if papers_of[pid]),
        "people_without_paper": sum(1 for pid in people if not papers_of[pid]),
        "coauthor_links": len(edges),
        "groups": len(sizes),
        "largest_group": sizes[0] if sizes else 0,
        "single_people": sum(1 for s in sizes if s == 1),
        "confidence": {c: sum(1 for p in people.values() if p["confidence"] == c) for c in CONFIDENCE},
        "ambiguous_initials": len(ambiguous),
    }
    write_json(DATA / "stats.json", stats)

    def label(pid):
        yrs = sorted({q["year"] for q in papers_of[pid] + talks_of[pid]})
        return f"{people[pid]['name']} ({', '.join(str(y) for y in yrs)})"

    lines = ["# Names to check", "",
             "Built by `tools/build_atlas.py`. Do not edit by hand: write decisions in",
             "`data/people.yaml` (`same` or `different`) and run the build again.", "",
             "## 1. Initials that fit several people", "",
             "A short spelling like \"Y. Li\" that could be more than one person in the atlas.",
             "It stays a separate circle until somebody checks the paper.", ""]
    if not ambiguous:
        lines.append("None open.")
    for k, cand in sorted(ambiguous):
        pid = next(p for p in people if k in keys_of[p])
        opts = sorted({next(p for p in people if c in keys_of[p]) for c in cand})
        lines.append(f"- {label(pid)} could be: " + "; ".join(label(o) for o in opts))
    lines += ["", "## 2. Short spellings joined without a shared co-author", "",
              "Joined because there was only one matching full name, but the papers have",
              "no co-author in common. Most are right; a few may be two people.", ""]
    weak = [pid for pid in order if conf[pid] == "medium" and papers_of[pid]]
    if not weak:
        lines.append("None open.")
    for pid in weak:
        lines.append(f"- {label(pid)}: written as " + "; ".join([people[pid]["name"]] + people[pid]["aliases"]))
    lines += ["", "## 3. Same surname, similar first names (for information)", "",
              "Different people most likely, listed so that a slip of spelling is easy to spot.", ""]
    by_sur = collections.defaultdict(list)
    for pid in order:
        by_sur[name_parts(people[pid]["name"])[1]].append(pid)
    for sur, ids in sorted(by_sur.items()):
        firsts = [name_parts(people[i]["name"])[0][:1] for i in ids]
        f3 = [f[0][:3] if f else None for f in firsts]       # (one look-up per person: big atlases have
        close = [(a, ids[y]) for x, a in enumerate(ids)       # a thousand people with one surname)
                 for y in range(x + 1, len(ids)) if f3[x] is not None and f3[x] == f3[y]]
        for a, b in close:
            lines.append(f"- {label(a)} / {label(b)}")
    (DATA / "name-review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"{stats['papers']} papers + {stats['posters']} posters + " +
          "".join(f"{stats[k]} {k} + " for k in OTHER_WORK if k in stats) + f"{stats['talks']} talks + {stats['sessions']} sessions, "
          f"{stats['authors']} authors + {stats['people_without_paper']} people without a paper, "
          f"{stats['coauthor_links']} co-author links, {stats['groups']} groups (largest {stats['largest_group']}), "
          f"{stats['ambiguous_initials']} ambiguous initials -> docs/atlas.js")


if __name__ == "__main__":
    main()
