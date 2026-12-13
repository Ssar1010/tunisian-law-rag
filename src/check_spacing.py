import json
import re
from collections import Counter
from pathlib import Path

# The parser wrote one JSON file per law here (ignored by Git).
FILES = sorted(Path("data/processed").glob("articles_*.json"))

MARKS = re.compile(r"[\u064B-\u0652]")      # vowel marks and shadda: removed before measuring
WORD = re.compile(r"[\u0621-\u064A]+")      # a run of Arabic letters = one token
LIMIT = 15                                   # letters; a long but legitimate word is usually shorter

total_tokens = total_long = 0
for f in FILES:
    arts = json.loads(f.read_text(encoding="utf-8"))
    counter, n_tokens = Counter(), 0
    for a in arts:
        for w in WORD.findall(MARKS.sub("", a["text"])):
            n_tokens += 1
            if len(w) >= LIMIT:
                counter[w] += 1
    n_long = sum(counter.values())
    total_tokens += n_tokens
    total_long += n_long
    print(f"\n{f.stem.replace('articles_', '')}: tokens={n_tokens} long_tokens(>={LIMIT})={n_long} distinct={len(counter)}")
    for w, c in counter.most_common(6):          # the 6 most frequent long tokens
        print(f"   {c}x ({len(w)} letters) {w}")

print(f"\nTOTAL: tokens={total_tokens} long_tokens={total_long} "
      f"({100 * total_long / max(total_tokens, 1):.2f}%)")