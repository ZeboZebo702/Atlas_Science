"""Copy the exchange file of every conference atlas (data/sources.yaml) to sources/<id>.json.

Run:  python3 tools/fetch_sources.py
A file that cannot be read is kept as it was, and the run says so.
"""
import json
import pathlib
import sys
import urllib.request

from atlas_lib import load_yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
cfg = load_yaml(ROOT / "data" / "sources.yaml", {})
failed = 0
for s in cfg.get("conferences") or []:
    out = ROOT / "sources" / f"{s['id']}.json"
    try:
        with urllib.request.urlopen(s["exchange"], timeout=60) as r:
            data = json.loads(r.read().decode("utf-8"))
        if data.get("format") != "conference-atlas-exchange":
            raise ValueError("not an exchange file")
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"{s['id']}: {len(data['items'])} items, {len(data['people'])} people")
    except Exception as e:   # keep the old copy
        failed += 1
        print(f"{s['id']}: NOT updated ({e})", file=sys.stderr)
sys.exit(1 if failed and "--strict" in sys.argv else 0)
