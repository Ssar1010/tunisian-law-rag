import re
from pathlib import Path

# The clone sits next to our project.
ROOT = Path("..") / "tn-source" / "ar"

# Our 7 corpus laws.
CORPUS = [
    r"laws\2018\law-2018-20.md", r"laws\2016\law-2016-71.md",
    r"laws\2016\law-2016-48.md", r"laws\2018\law-2018-52.md",
    r"decree-laws\2011\decree-law-2011-117.md", r"laws\2000\law-2000-83.md",
    r"laws\2009\law-2009-69.md",
]

# A digit followed by "?" is the suspicious pattern ("35?" instead of "35%").
DIGIT_QMARK = re.compile(r"\d\s?\?")

def scan(text):
    """Return (ASCII '?' count, digit+'?' count, replacement-character count)."""
    return text.count("?"), len(DIGIT_QMARK.findall(text)), text.count("\ufffd")

# Part 1: the corpus, with a few examples per law.
print("=== CORPUS (7 laws) ===")
for rel in CORPUS:
    text = (ROOT / rel).read_text(encoding="utf-8")
    q, dq, bad = scan(text)
    print(f"{Path(rel).stem}: '?'={q} digit+'?'={dq} replacement_chars={bad}")
    shown = 0
    for m in DIGIT_QMARK.finditer(text):
        if shown < 3:   # show up to 3 examples with some context around them
            ctx = text[max(0, m.start() - 25): m.end() + 25].replace("\n", " ")
            print("   example:", ctx)
            shown += 1

# Part 2: all Arabic files, to see how widespread the problem is (counts only).
total_files = files_dq = files_bad = 0
for p in ROOT.rglob("*.md"):
    text = p.read_text(encoding="utf-8")
    _, dq, bad = scan(text)
    total_files += 1
    files_dq += dq > 0
    files_bad += bad > 0
print("\n=== ALL ARABIC FILES ===")
print(f"files={total_files} with digit+'?'={files_dq} with replacement_chars={files_bad}")