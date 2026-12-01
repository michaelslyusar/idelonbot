"""
Download Idleon Insight's bonus list and save it grouped by category (the "Source" column).

    python download_insight.py      -> insight/insight_bonuses.json

Data comes from the public file the idleoninsight.com site itself loads.
"""
import json
import urllib.request
from datetime import datetime
from pathlib import Path

URL = "https://raw.githubusercontent.com/Corbeno/Idleon-Insight/main/output/output.json"
OUT = Path(__file__).resolve().parent / "insight" / "insight_bonuses.json"


def main():
    req = urllib.request.Request(URL, headers={"User-Agent": "insight-download-script"})
    with urllib.request.urlopen(req, timeout=60) as r:
        rows = json.loads(r.read().decode("utf-8"))

    categories = {}
    for row in rows:
        categories.setdefault(row["source"], []).append({"name": row["name"], "bonuses": row["bonuses"]})

    out = {
        "source": URL,
        "downloaded": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "total": len(rows),
        "category_counts": {k: len(v) for k, v in sorted(categories.items())},
        "categories": dict(sorted(categories.items())),
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} bonuses in {len(categories)} categories -> {OUT}")


if __name__ == "__main__":
    main()
