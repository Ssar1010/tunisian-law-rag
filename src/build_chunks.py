import json
import re
from collections import Counter
from pathlib import Path

# Reuse the list of laws and the path to the raw files from the parser.
# This is safe: parse_laws.py only runs its main() when launched directly.
from parse_laws import LAWS, ROOT

IN_DIR = Path("data/processed")        # the parser wrote articles_*.json here
OUT = IN_DIR / "chunks.jsonl"          # one JSON object per line (ignored by Git)


def read_front_matter(path):
    """Read 'key: value' lines between the first two '---' of a raw law file."""
    block = path.read_text(encoding="utf-8").split("---", 2)[1]
    meta = {}
    for line in block.splitlines():
        m = re.match(r'^(\w+):\s*"?(.*?)"?\s*$', line)
        if m:
            meta[m.group(1)] = m.group(2)
    return meta


def main():
    chunks = []
    for rel in LAWS:
        raw_path = ROOT / rel
        meta = read_front_matter(raw_path)
        articles = json.loads(
            (IN_DIR / f"articles_{raw_path.stem}.json").read_text(encoding="utf-8"))
        for a in articles:
            chunks.append({
                "chunk_id": f"{a['law']}#{a['position']:03d}",   # unique and stable
                "law_id": a["law"],
                "law_name": meta.get("identifier", ""),          # used in citations
                "law_title": meta.get("title", ""),
                "date": meta.get("date", ""),
                "official_journal": meta.get("official_journal", ""),
                "article": a["label"],
                "number": a["number"],
                "suffix": a["suffix"],
                "context": a["context"],                         # chapter headings
                "text": a["text"].strip(),                       # original article text
            })

    # One JSON object per line: easy to stream, append and inspect.
    with OUT.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # Checks before anyone builds on this file.
    ids = [c["chunk_id"] for c in chunks]
    print("chunks:", len(chunks))
    print("duplicate ids:", len(ids) - len(set(ids)))
    print("empty text:", sum(1 for c in chunks if not c["text"]))
    print("missing law_name:", sum(1 for c in chunks if not c["law_name"]))
    for law, n in Counter(c["law_id"] for c in chunks).items():
        print(f"  {law}: {n}")

    # One example, so we see what a chunk really looks like.
    ex = chunks[2]
    print("\nEXAMPLE")
    for k, v in ex.items():
        print(f"  {k}: {str(v)[:90]!r}")


if __name__ == "__main__":
    main()