"""
Download Idleon Toolbox's item, card and alchemy tables.

    python download_toolbox.py      -> toolbox/items.json, cards.json, cauldrons.json, bubble_cost.json

Source: https://github.com/Morta1/IdleonToolbox (GPL-3.0). Item icons are fetched separately,
only as needed, by build_progress_page.py into web/icons/.
"""
import json
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/Morta1/IdleonToolbox/main"
OUT_DIR = Path(__file__).resolve().parent / "toolbox"
FILES = ["items.json", "cards.json", "cauldrons.json"]


def fetch(name):
    req = urllib.request.Request(f"{BASE}/data/website-data/{name}", headers={"User-Agent": "idleon-progress-script"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    OUT_DIR.mkdir(exist_ok=True)
    for name in FILES:
        data = fetch(name)
        (OUT_DIR / name).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        print(f"{len(data)} entries -> {OUT_DIR / name}")
    # only the bubble cost curve is needed from the (large) shared data file
    table = fetch("shared-data.json")["gameTables"]["bubbleCost"]
    (OUT_DIR / "bubble_cost.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    print(f"bubble cost table -> {OUT_DIR / 'bubble_cost.json'}")


if __name__ == "__main__":
    main()
