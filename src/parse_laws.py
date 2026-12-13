import json
import re
from collections import Counter
from pathlib import Path

# The clone sits next to our project; output goes to an ignored folder.
ROOT = Path("..") / "tn-source" / "ar"
OUT_DIR = Path("data/processed")

LAWS = [
    r"laws\2018\law-2018-20.md", r"laws\2016\law-2016-71.md",
    r"laws\2016\law-2016-48.md", r"laws\2018\law-2018-52.md",
    r"decree-laws\2011\decree-law-2011-117.md", r"laws\2000\law-2000-83.md",
    r"laws\2009\law-2009-69.md",
]

# Arabic vowel marks and shadda: "الأول" is sometimes written "الأوّل".
MARKS = r"[\u064B-\u0652]"
FIRST = "الأ" + MARKS + "*و" + MARKS + "*ل"
DIACRITICS = re.compile(MARKS)

# Three ways an article heading appears in this dataset:
HASH_HEAD = re.compile(r"^#{6}\s*(الفصل.*)$")                        # ###### الفصل 12
PLAIN_HEAD = re.compile(r"^(الفصل\s+(?:\d+|" + FIRST + r"))\s*$")    # الفصل 2 (alone on its line)
FIRST_INLINE = re.compile(r"^(الفصل\s+" + FIRST + r")\s+(.+)$")      # الفصل الأوّل + text on the same line
OTHER_HEAD = re.compile(r"^#{2,5}\s*(.+)$")                          # chapter / section headings


def clean_label(raw):
    """Remove vowel marks and trailing dashes: 'الفصل 19 -' -> 'الفصل 19'."""
    label = DIACRITICS.sub("", raw).strip()
    return re.sub(r"[\s\-–—:]+$", "", label)


def article_number(label):
    """Return (number, suffix). 'الفصل الأول' -> (1, ''); 'الفصل 12 مكرر' -> (12, 'مكرر')."""
    if re.match(r"^الفصل\s+الأول", label):
        return 1, ""
    m = re.match(r"^الفصل\s+(\d+)(.*)$", label)
    if m:
        return int(m.group(1)), m.group(2).strip()
    return None, label


def is_real(n, suffix, last_n):
    """A heading is a real article if it follows the previous real number."""
    if n is None or last_n is None:     # first article, or a heading we cannot read
        return True
    if last_n < n <= last_n + 2:        # normal (+1), or one article missing from the source (+2)
        return True
    if n == last_n and suffix:          # variants like 'الفصل 12 مكرر' after 'الفصل 12'
        return True
    return False                        # anything else is treated as quoted text


def parse_law(path):
    """Split one law file into articles. Returns (articles, folded)."""
    text = path.read_text(encoding="utf-8")
    parts = text.split("---", 2)          # parts[2] = text after the front matter
    body = parts[2] if len(parts) == 3 else text
    articles, folded = [], []
    current, last_n = None, None
    context, in_heading = [], False
    for raw in body.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = HASH_HEAD.match(line) or PLAIN_HEAD.match(line) or FIRST_INLINE.match(line)
        if m:
            label = clean_label(m.group(1))
            n, suffix = article_number(label)
            if current is not None and not is_real(n, suffix, last_n):
                # Quoted heading of ANOTHER law: keep it as text of the real article.
                folded.append((current["label"], label))
                # Marker instead of the raw heading, so nobody reads it as an article of THIS law.
                current["text"] += f"[نص مقتبس من تشريع آخر: {label}]\n"
                in_heading = False
                continue
            first_text = m.group(2) + "\n" if m.re is FIRST_INLINE else ""
            current = {
                "law": path.stem,
                "position": len(articles) + 1,      # unique inside the law
                "number": n, "suffix": suffix, "label": label,
                "context": " | ".join(context),
                "text": first_text,
            }
            articles.append(current)
            if n is not None:
                last_n = n
            in_heading = False
        elif OTHER_HEAD.match(line):       # chapter heading: keep as context
            if not in_heading:
                context = []
            context.append(OTHER_HEAD.match(line).group(1))
            in_heading = True
        elif in_heading:                   # subtitle line of a chapter heading
            context.append(line)
        elif current is not None:          # normal article text
            current["text"] += line + "\n"
    return articles, folded

FOOTNOTE_TITLE = re.compile(r"^\(?\d+\)\s*الأعمال التحضيرية")   # "(1) الأعمال التحضيرية :" or "1) ..."


def clean_article(article, is_last, removed):
    """Remove footnotes (everywhere) and the closing tail (last article only).
    Everything removed is appended to `removed` so we can review it."""
    kept, skip_vote = [], False
    for line in article["text"].split("\n"):
        if skip_vote:                                   # line right after a footnote title
            skip_vote = False
            if line.startswith("مداولة"):               # the parliament-vote line
                removed.append((article["label"], "vote_line", line))
                continue
        if FOOTNOTE_TITLE.match(line):
            removed.append((article["label"], "footnote_title", line))
            skip_vote = True
            continue
        kept.append(line)
    text = "\n".join(kept)
    if is_last:                                         # cut the closing tail from "ينشر هذا "
        pos = text.find("ينشر هذا ")
        if pos >= 0:
            removed.append((article["label"], "closing_tail", text[pos:]))
            text = text[:pos]
    article["text"] = text.strip() + "\n"

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for rel in LAWS:
        path = ROOT / rel
        arts, folded = parse_law(path)
        removed = []
        for i, a in enumerate(arts):
            clean_article(a, i == len(arts) - 1, removed)
        for label, kind, fragment in removed:
            print(f"   removed [{kind}] in {label}: {fragment[:70]!r} ({len(fragment)} chars)")
        # Drop articles that are empty after cleaning (e.g. a pure "published in the JORT" article).
        empty = [a for a in arts if not a["text"].strip()]
        arts = [a for a in arts if a["text"].strip()]
        for a in empty:
            print(f"   dropped empty article: {a['label']} (position {a['position']})")
        labels = [a["label"] for a in arts]
        dup = [k for k, v in Counter(labels).items() if v > 1]
        nums = {a["number"] for a in arts if a["number"] is not None}
        missing = [n for n in range(1, max(nums, default=0) + 1) if n not in nums]
        lengths = [len(a["text"]) for a in arts]
        print(f"{path.stem}: articles={len(arts)} folded={len(folded)} "
              f"duplicates={len(dup)} missing={missing[:10]} "
              f"min_chars={min(lengths, default=0)} max_chars={max(lengths, default=0)}")
        for into, label in folded:
            print(f"   folded into {into}: {label}")
        out = OUT_DIR / f"articles_{path.stem}.json"
        out.write_text(json.dumps(arts, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()