"""Read-only check for a new MiniBench round: which project the "minibench"
slug points to, and any MiniBench project with an id above it. No LLM calls,
nothing posted. Writes probe.json."""
import json
import os
import time

import requests

H = {"Authorization": f"Token {os.environ['METACULUS_TOKEN']}"}
API = "https://www.metaculus.com/api"
KEEP = ("id", "name", "slug", "type", "start_date", "close_date", "forecasting_end_date",
        "questions_count", "forecasters_count", "is_ongoing")
out = {"errors": [], "current": None, "newer": []}


def get(path):
    for i in range(4):
        try:
            r = requests.get(API + path, headers=H, timeout=60)
        except Exception as e:
            out["errors"].append(f"{path}: {e!r}")
            time.sleep(5)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(8 * (i + 1))
            continue
        time.sleep(0.8)
        return r
    return None


r = get("/projects/tournaments/minibench/")
cur = r.json() if r is not None and r.status_code == 200 else {}
out["current"] = {k: cur.get(k) for k in KEEP}
print("slug 'minibench' ->", out["current"])
start = int(cur.get("id") or 33169)
misses = 0
for pid in range(start + 1, start + 120):
    r = get(f"/projects/tournaments/{pid}/")
    if r is None or r.status_code != 200:
        misses += 1
        continue
    t = r.json()
    row = {k: t.get(k) for k in KEEP}
    if "minibench" in ((t.get("name") or "") + " " + (t.get("slug") or "")).lower():
        out["newer"].append(row)
        print("MiniBench project:", row)
print("newer MiniBench projects:", len(out["newer"]), "ids not readable:", misses)
json.dump(out, open("probe.json", "w"), indent=1)
