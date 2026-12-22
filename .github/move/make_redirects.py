"""Pages for the repository zebozebo702.github.io: old atlas addresses -> ATLAS-science.
usage: python3 make_redirects.py OUT NAME:sub1,sub2 [NAME ...]     (sub = folder under docs/ with its own page)
Never makes a page for Atlas_Science: its own site answers there."""
import pathlib, sys
NEW = "https://atlas-science.github.io/"
out = pathlib.Path(sys.argv[1])
def page(path):
    u = NEW + path
    return f"""<!DOCTYPE html>
<html lang="en"><meta charset="utf-8"><title>This atlas has moved</title>
<link rel="canonical" href="{u}">
<script>location.replace("{u}" + location.search + location.hash)</script>
<noscript><meta http-equiv="refresh" content="0; url={u}"></noscript>
<p>This atlas has moved to <a href="{u}">{u}</a>.</p></html>
"""
for arg in sys.argv[2:]:
    name, _, subs = arg.partition(":")
    if name.lower() == "atlas_science":
        sys.exit("Atlas_Science stays where it is")
    for p in [name + "/"] + [f"{name}/{s}/" for s in subs.split(",") if s]:
        (out / p).mkdir(parents=True, exist_ok=True)
        (out / p / "index.html").write_text(page(p), encoding="utf-8")
(out / ".nojekyll").touch()
