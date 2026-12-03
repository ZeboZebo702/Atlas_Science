"""Build the combined atlas of all conferences.

Input:  data/sources.yaml       which conference atlases to read
        sources/<id>.json       their exchange files (tools/fetch_sources.py copies them)
        data/people.yaml        our own decisions about people of DIFFERENT conferences
        data/layout.json        positions of the circles (kept between builds)
Output: docs/atlas.js           data for the viewer (the same page as in every conference atlas)
        data/people.csv         one line per person: conferences, papers, other spellings
        data/across.md          people who took part in more than one conference
        data/stats.json         totals

How people of two conferences become one person (in simple words):
1. Inside one conference the conference atlas has already decided who is who.
   We never join two people that one conference keeps apart.
2. Same ORCID or same dblp id: one person.
3. The same name (ignoring accents, dots and case), as a name or as one of the other
   spellings: one person.
4. A short spelling ("R. Drechsler") is joined to a full one ("Rolf Drechsler") of another
   conference only when there is exactly one way to do it, the same rule as inside an atlas.
5. data/people.yaml can join ("same") or keep apart ("different") people of two conferences;
   ids there are "<conference id>/<person id>", for example "iwls/name:rolf-drechsler".

Run:  python3 tools/build_combined.py            (keeps old positions)
      python3 tools/build_combined.py --layout   (new positions for everyone; needs networkx)
"""
import collections
import csv
import json
import pathlib
import sys

from atlas_lib import CONFIDENCE, ROLE_KINDS, TALK_KINDS, fold, load_yaml, name_key, name_parts, write_json
from build_atlas import Union, given_compatible, has_initial, layout, pair_ok, stamp_page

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

    def can_join(a, b):
        ra, rb = uf.find(a), uf.find(b)
        if ra == rb:
            return False
        ma, mb = members[ra], members[rb]
        # one conference never has the same person twice: that would undo its own decision
        if {c for c, _ in ma} & {c for c, _ in mb}:
            return False
        return not any((x, y) in blocked for x in ma for y in mb)

    how = {}

    def join(a, b, why):
        if not can_join(a, b):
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
        for n, g in lst:
            cand[n] = [(m, g2) for m, g2 in lst if m[0] != n[0] and uf.find(m) != uf.find(n)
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
    people = {}
    for r, ns in groups.items():
        names = collections.Counter()
        for n in ns:
            names[info[n]["name"]] += 3
            for a in info[n]["aliases"]:
                names[a] += 1
        # the name used by the conference where the person has most items (its atlas chose it);
        size = {n: sum(1 for it in confs[n[0]]["items"] for x in it["people"] if x["id"] == n[1]) for n in ns}
        # a written-out first name beats initials ("Lech Jozwiak" before "L. Jóźwiak")
        full = {n: not has_initial(name_parts(info[n]["name"])[0]) for n in ns}
        best = max(ns, key=lambda n: (full[n], size[n], len(fold(info[n]["name"])), info[n]["name"]))
        name = info[best]["name"]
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
                              "talks": sum(1 for it in ex["items"] if it["edition"] == e["n"] and it["kind"] in TALK_KINDS)})
        for it in ex["items"]:
            items.append({**it, "c": c, "u": web.get(it["edition"], ""),
                          "pp": [dict(a, pid=person_of[(c, a["id"])]) for a in it["people"]]})
    workshops.sort(key=lambda w: (w["year"], w["c"]))
    items.sort(key=lambda it: (it["year"], it["c"], it["id"]))

    papers_of, talks_of = collections.defaultdict(list), collections.defaultdict(list)
    edges, talk_edges = collections.Counter(), collections.Counter()
    for k, it in enumerate(items):
        uniq = list(dict.fromkeys(a["pid"] for a in it["pp"]))
        it["uniq"] = uniq
        talk = it["kind"] != "paper"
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
    if sum(1 for p in people if p not in old) > 0.1 * len(people):
        recompute = True
    pos = layout(people, edges + talk_edges, old, recompute)
    write_json(DATA / "layout.json", dict(sorted(pos.items())))

    order = sorted(people, key=lambda p: (-len(papers_of[p]), -len(talks_of[p]), people[p]["name"]))
    idx = {p: i for i, p in enumerate(order)}
    meta = {k: cfg[k] for k in ("id", "short", "name", "edition_word", "repo", "site", "intro", "gaps", "talks_note")}
    meta.update({k: cfg[k] for k in ("support", "support_note") if cfg.get(k)})   # the "Support" button
    atlas = {
        "meta": meta, "conferences": conferences, "workshops": workshops,
        "papers": [{"c": it["c"], "n": it["edition"], "y": it["year"], "t": it["title"], "u": it["u"], "k": it["kind"],
                    "s": it["session"], "a": [idx[p] for p in it["uniq"]],
                    **({"r": [[idx[a["pid"]], a["role"]] for a in it["pp"] if a.get("role") and a["role"] != "chair"]}
                       if any(a.get("role") and a["role"] != "chair" for a in it["pp"]) else {})} for it in items],
        "people": [{"id": p, "name": people[p]["name"], "al": people[p]["aliases"], "dblp": people[p]["dblp"],
                    "orcid": people[p]["orcid"], "aff": people[p]["aff"], "c": people[p]["c"], "why": people[p]["why"],
                    "g": group_of[p], "x": pos[p][0], "y": pos[p][1],
                    "p": sorted(papers_of[p] + talks_of[p])} for p in order],
        "edges": [[idx[a], idx[b], w] for (a, b), w in sorted(edges.items())],
        "groups": [n for _, n in sorted(comp.items(), key=lambda x: (-x[1], x[0]))],
    }
    shorts = [c["conference"]["short"] for c in confs]
    names = " and ".join([", ".join(shorts[:-1]), shorts[-1]]) if len(shorts) > 1 else "".join(shorts)
    stamp_page(ROOT, cfg["name"], f"Who wrote with whom at {names}: one map of authors across scientific conferences.")
    (ROOT / "docs" / "atlas.js").write_text("window.ATLAS = " + json.dumps(atlas, ensure_ascii=False, separators=(",", ":")) + ";\n",
                                            encoding="utf-8")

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
