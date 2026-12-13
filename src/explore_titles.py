from pathlib import Path

# Folder with the Arabic laws (the clone sits next to our project).
ROOT = Path("..") / "tn-source" / "ar"
OUT = Path("data/processed/keyword_matches.txt")  # ignored by Git

# Keywords to test: companies, enterprises, tax, labor, customs, banks, trade.
KEYWORDS = ["مؤسسات", "شركات", "جباية", "جبائي", "الشغل", "ديوانة", "بنوك", "تجارة", "ضريبة"]
# Titles starting loan/treaty approvals are mostly noise for our assistant.
SKIP = ["الموافقة على", "المصادقة على"]

def read_title(path):
    """Return the value of the 'title:' line in the front matter."""
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if line.startswith("title:"):
                return line[len("title:"):].strip().strip('"')
            if i > 12:  # front matter is short, stop searching
                break
    return ""

# Collect (relative path, title) for every law, except approval laws.
laws = []
for p in sorted(ROOT.rglob("*.md")):
    title = read_title(p)
    if not any(s in title for s in SKIP):
        laws.append((str(p.relative_to(ROOT)), title))

print("laws kept after removing approvals:", len(laws))

# For each keyword, count matches and save them to a file.
with OUT.open("w", encoding="utf-8") as out:
    for i, kw in enumerate(KEYWORDS, start=1):
        hits = [(p, t) for p, t in laws if kw in t]
        print(f"keyword {i}: {len(hits)} matches")
        out.write(f"\n=== keyword {i}: {kw} ({len(hits)}) ===\n")
        for p, t in hits:
            out.write(f"{p}\t{t[:150]}\n")