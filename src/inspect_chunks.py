import json
import sys
from pathlib import Path

# Usage: python src\inspect_chunks.py <law stem> <article number> [<article number> ...]
stem = sys.argv[1]
wanted = {int(n) for n in sys.argv[2:]}

# The parser wrote its output here (ignored by Git).
path = Path("data/processed") / f"articles_{stem}.json"
articles = json.loads(path.read_text(encoding="utf-8"))

for a in articles:
    if a["number"] in wanted:
        print("=" * 70)
        print(f"{a['law']} | position {a['position']} | {a['label']} {a['suffix']}")
        print("context:", a["context"][:120])
        print("chars:", len(a["text"]))
        print(a["text"][:1500])   # first 1500 characters are enough to judge the split