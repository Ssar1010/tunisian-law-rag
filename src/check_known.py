import json
import re
from pathlib import Path

RAW = Path("..") / "tn-source" / "ar" / "decree-laws" / "2011" / "decree-law-2011-117.md"
CLEAN = Path("data/processed/articles_decree-law-2011-117.json")

# Glued strings seen on screen. The spaced form is the same text written correctly.
CASES = [
    ("المتعلقبالقروض", "المتعلق بالقروض"),
    ("هذاالمرسوم", "هذا المرسوم"),
]

raw = RAW.read_text(encoding="utf-8")
clean = " ".join(a["text"] for a in json.loads(CLEAN.read_text(encoding="utf-8")))

print("--- known cases, searched in the RAW file and the CLEANED json ---")
for glued, spaced in CASES:
    print(f"{glued}: raw={raw.count(glued)} clean={clean.count(glued)} | "
          f"spaced form: raw={raw.count(spaced)} clean={clean.count(spaced)}")

# Lower threshold: list the longest tokens (letters only, vowel marks removed).
MARKS = re.compile(r"[\u064B-\u0652]")
WORD = re.compile(r"[\u0621-\u064A]+")
tokens = WORD.findall(MARKS.sub("", clean))
print("\n--- longest tokens in the cleaned decree-law ---")
for w in sorted(set(tokens), key=len, reverse=True)[:10]:
    print(len(w), w)