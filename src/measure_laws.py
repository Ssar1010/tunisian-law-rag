import re
from pathlib import Path

# Folder with the Arabic laws (the clone sits next to our project).
ROOT = Path("..") / "tn-source" / "ar"

# Candidate laws for the domain "creating and financing a business".
CANDIDATES = [
    r"laws\2018\law-2018-20.md", r"laws\2016\law-2016-71.md",
    r"laws\2016\law-2016-48.md", r"laws\2018\law-2018-52.md",
    r"decree-laws\2011\decree-law-2011-99.md", r"decree-laws\2011\decree-law-2011-100.md",
    r"laws\2005\law-2005-104.md", r"decree-laws\2011\decree-law-2011-117.md",
    r"decree-laws\2011\decree-law-2011-118.md", r"laws\2010\law-2010-29.md",
    r"laws\2003\law-2003-79.md", r"laws\2003\law-2003-42.md",
    r"laws\2000\law-2000-83.md", r"laws\2009\law-2009-69.md",
    r"laws\2000\law-2000-82.md", r"laws\2001\law-2001-65.md",
]

# A line that starts with "الفصل" (Article), with optional "#" marks before it.
ARTICLE = re.compile(r"^(#+\s*)?الفصل")

total_chars = total_articles = 0
for rel in CANDIDATES:
    path = ROOT / rel
    if not path.exists():
        print(rel, "-> FILE NOT FOUND")
        continue
    text = path.read_text(encoding="utf-8")
    articles = sum(1 for line in text.splitlines() if ARTICLE.match(line))
    total_chars += len(text)
    total_articles += articles
    print(f"{rel}  chars={len(text)}  article_lines={articles}")

print("TOTAL chars:", total_chars, " article_lines:", total_articles)