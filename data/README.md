# Data

**Raw and processed legal texts are NOT committed to this repository**
(see `.gitignore`). This file documents where they come from and their limits.

## Source
- GitHub repository `LawCodex/tn`. Its README says the texts come from
  legislation.tn (Presidency of the Government portal) via Internet Archive
  captures, retrieved 2026-10-13.
- The portal was offline at that time, so the texts could not be checked
  against the live site.

## Licence and reuse: UNVERIFIED
- No LICENSE file was visible in the source repository's file list.
- The French consolidated codes carry an "all rights reserved" notice from
  the Imprimerie Officielle. This project does not use them.
- Until reuse terms are verified, the texts stay local and are never
  redistributed.

## Authenticity and legal value
- Only the Arabic text published in the JORT is authentic. This project
  uses the Arabic laws only.
- The texts are laws as originally published, NOT consolidated: later
  amendments are not applied. Every file has `status: unknown`.
- The corpus stops around 2019-2020. Later changes are not covered.
- Government decrees (referenced by many articles) are out of scope.
- This is not legal advice.

## Corpus v1 (7 laws, domain: creating and financing a business)
Article counts come from our own parser (`src/parse_laws.py`), not from an
official source.

| Law | Subject | Articles |
|---|---|---|
| 2018-20 | Startup Act | 20 |
| 2016-71 | Investment Law | 35 |
| 2016-48 | Banks and financial institutions | 198 |
| 2018-52 | National business register | 64 |
| Decree-law 2011-117 | Microfinance | 58 |
| 2000-83 | Electronic exchanges and commerce | 53 |
| 2009-69 | Distribution commerce | 37 |

## Known issues
- Law 2016-71: article 32 is absent from the source text (the numbering
  jumps from 31 to 33). Cause unknown (missing in the source or lost in
  conversion). No evaluation question may rely on it.
- Quoted headings of other laws (for example "Article 78" of the Insurance
  Code quoted inside decree-law 2011-117) look like real headings. The
  parser folds them into the preceding article. The folds in decree-law
  2011-117 (articles 9 and 10) were checked by hand: they quote amended
  articles of the Insurance Code. The quoted headings still appear as
  "######" lines inside the article text; the cleaning step must handle them.
- Corrupted "%" signs: in decree-law 2011-100 (not in the corpus), "%" appeared
  as "?" in numbers. A scan (`src/scan_corruption.py`) found no "?" at all in
  the 7 corpus laws, but 327 of the 591 Arabic files contain a digit followed
  by "?" (not inspected one by one; the cause is assumed to be the same). Any
  law added to the corpus must be scanned first.
- Word spacing: glued words seen in terminal output were a display artifact.
  Checked on decree-law 2011-117 (raw vs cleaned: no glued forms,
  `src/check_known.py`). The other six laws were scanned for tokens of 15+
  letters (`src/check_spacing.py`): none found.
- Excluded after checking: law 2001-65 (repealed by law 2016-48, article 198) and law 2000-82 (only the promulgation text of a code).

------------------------------------------------------------------------------

## Cleaning applied by `src/parse_laws.py`
- Folded headings of quoted laws become a marker line
  `[نص مقتبس من تشريع آخر: الفصل N]` inside the article text.
- Footnotes ("الأعمال التحضيرية" and its vote line) are removed (4 laws).
- The closing tail of each law (publication sentence, date, signature) is
  cut from the last article.
- Decree-law 2011-117, article 59, contained only that tail, so it is
  dropped: 58 indexable articles. Corpus v1 total: 465 articles.
- Every removal is printed by the script and was reviewed by hand once.