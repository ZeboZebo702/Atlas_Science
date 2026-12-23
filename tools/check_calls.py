#!/usr/bin/env python3
"""Check docs/calls.json: the coming meetings and their paper deadlines ("Upcoming" and "Last call" on the page).

    python3 tools/check_calls.py

Stops with an error on a wrong date or a missing field. Prints what to look at again: deadlines not read
on the site for more than a week, and meetings that are over (their line can go once the atlas has them).
"""
import datetime as dt
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIELDS = {"id", "year", "place", "dates", "web", "checked", "abstract", "paper", "zone", "note"}


def main():
    meetings = json.loads((ROOT / "docs" / "calls.json").read_text(encoding="utf-8"))["meetings"]
    index = (ROOT / "docs" / "atlas.js").read_text(encoding="utf-8").removeprefix("window.ATLAS = ").rstrip(";\n")
    known = {c["id"] for c in json.loads(index)["conferences"]}
    today, bad, seen = dt.date.today(), [], set()
    for m in meetings:
        name = f"{m.get('id')} {m.get('year')}"
        if (m.get("id"), m.get("year")) in seen:
            bad.append(f"{name}: twice")
        seen.add((m.get("id"), m.get("year")))
        if set(m) - FIELDS:
            bad.append(f"{name}: unknown fields {sorted(set(m) - FIELDS)}")
        if not all(m.get(f) for f in ("id", "year", "dates", "web", "checked")):
            bad.append(f"{name}: needs id, year, dates, web and checked")
            continue
        if not m["web"].startswith("https://"):
            bad.append(f"{name}: web must begin with https://")
        if str(m["year"]) not in m["dates"]:
            bad.append(f"{name}: the year is not in dates")
        if not re.fullmatch(r"AoE|UTC[+-]\d{1,2}|", m.get("zone", "")):
            bad.append(f"{name}: zone is AoE or like UTC+8")
        try:
            day = {f: dt.date.fromisoformat(m[f]) for f in ("checked", "abstract", "paper") if f in m}
        except ValueError as e:
            bad.append(f"{name}: {e}")
            continue
        if "abstract" in day and day["abstract"] > day.get("paper", dt.date.min):
            bad.append(f"{name}: abstract after paper, or no paper deadline")
        if m["id"] not in known:
            print(f"{name}: not in the joint atlas yet, the page leaves it out")
        first = day.get("abstract", day.get("paper"))
        if first and first >= today and (today - day["checked"]).days > 7:
            print(f"{name}: due {first}, read on the site on {day['checked']}: look again")
        if m["year"] < today.year:
            print(f"{name}: is over")
    if bad:
        sys.exit("\n".join(bad))
    print(f"{len(meetings)} meetings, {sum('paper' in m for m in meetings)} with a paper deadline")


if __name__ == "__main__":
    main()
