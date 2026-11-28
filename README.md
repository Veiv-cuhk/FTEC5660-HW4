# FTEC5660 Homework 4: Retrieval for a RAG Assistant over Company Reports

The generator (a fixed `deepseek-v4-flash` prompt) is given; everything that
decides what it sees is ours: HTML parsing, `table_to_text`, chunking with
metadata, query parsing, lexical retrieval (BM25 — no embeddings, as required)
and abstention. Run it with:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw4.py --data-folder public_test   # the graded pipeline
python3 ablation.py --data-folder public_test   # Task 5: the ablation study
```

Final result on `public_test` (60 questions, 12 tables, 40 documents):
**100% on every graded metric — 75 / 75 estimated points**, reproducible across
runs in about 25 seconds and under USD 0.02 of tokens (ablation: `ablation.csv`).

## Homework 4 solution

![Pipeline](docs/pipeline.png)

**Parsing and chunking (Tasks 1.1, 1.2).** Each HTML file is walked in document
order; `<h2>`/`<h3>` open sections, paragraphs and lists become text units, and
every `<table>` goes through `table_to_text`, which prints the caption (it
carries the unit) and then one line per row, `Row label | 2025: 2,710.4 |
2024: 2,629.1`, so every value stays attached to its row label and its column
header. Metadata (company, fiscal year, doc type) is read from the first lines
of the document — the cover block for annual reports, the broker line for
research reports, the "Full Year 2025" heading for the call — and the walk
also fills a small corpus registry: the companies, the brokers (excluded from
query companies) and the independent auditors. Chunks are packed so that a
chunk never mixes sections, stays within 1,500 characters, and carries a short
contextual header (`[Northgate Robotics | Annual report FY2025 | Consolidated
balance sheet]`); oversized tables are split by lines with the caption
repeated. Every one of the 40 documents passes the metadata and probe checks
(871 chunks in total).

**Query parsing (Task 2.2).** Fully deterministic — no model call, so it is
identical on every run and cannot hallucinate a company. Companies are matched
against the registry by a suffix-insensitive key, with brokers and auditors
excluded, and *capitalised spans* that share their first token with a corpus
company (e.g. "Northgate Robotic **Systems**", "Halcyon **Air Cargo**") are
kept as companies even though they are not in the corpus — they must be listed
so that retrieval can refuse the question. The fiscal year comes from
`FY(\d{4})` first (so "Q4 FY2025 earnings call" parses to 2025 and "12-month"
does not become 12), then from bare years. Doc type follows keyword rules
(results review / target price / rating → research report, earnings call /
guidance → earnings call, else annual report). On public test all three fields
are right for all 60 questions.

**Retrieval (Tasks 2.1–2.3).** BM25 (`rank_bm25`, `k1 = 0.4`) over letter/digit
tokens with one trailing "s" stripped, so "borrowings" matches "borrowing"; a
small synonym map ("headcount ↔ employees", "target ↔ price") closes the rest
of the vocabulary gap. The scores are computed only inside a metadata-filtered
subset: one pool per queried company, restricted to the queried doc type and —
for annual-report questions — to the report of the asked year, falling back to
next year's report, which repeats the prior-year column (FY2023 questions are
answered from the FY2024 report). Because the filter already pins company and
year, those tokens are dropped from the query: they occur in every candidate's
header and only promote prose chunks that mention both years. Comparisons
retrieve per company (2 + 2, sections kept distinct), and the second slot is
upgraded to the best *table* chunk of another section — the balance sheet row
`Cash and cash equivalents | 31 December 2024: 507.2` states the compared fact
once, while a cash flow statement repeats "cash" a dozen times in rows ("net
increase", "beginning of year") that invite the generator to compare the wrong
numbers.

**Abstention (Task 3).** Three gates, cheapest first: `[]` if no queried
company is in the corpus; `[]` for annual-report questions whose year no
report of that company covers (anything before FY2023); and finally one LLM
answerability check per question (explicitly allowed in `retrieve`), which
looks at the five retrieved chunks and rejects questions whose fact ("lobbying
expenses", "customer churn rate") appears in none of them. It fails open on
API errors: a failed check must never silently discard an answerable question.
On public test: kept 100%, rejected 100%.

### Ablation study (Task 5)

`ablation.py` reruns the pipeline on public test, changing one component at a
time from the naive Tutorial-7 baseline to the final system (B0 uses
`RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)` so its
chunks respect the 1,500-character cap; its retrieval is a global BM25 over
lower-cased whitespace tokens that never abstains).

| Variant | One change vs. row above | Parse | Recall@5 | Kept | Rejected | Accuracy | Points |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | naive RAG: `get_text()`, recursive splitter, global BM25, never `[]` | 31.1% | 23.9% | 100% | 0% | 43.3% | 31.78 |
| V1 | + `table_to_text` | 31.1% | 19.6% | 100% | 0% | 36.7% | 30.44 |
| V2 | + section-aware chunking with contextual headers | 31.1% | 82.6% | 100% | 0% | 80.0% | 51.34 |
| V3 | + `parse_query` and metadata filtering | 100% | 93.5% | 100% | 0% | 93.3% | 63.67 |
| V4 | + tokeniser, synonyms, noise-token drop, k1=0.4 | 100% | **100%** | 100% | 0% | 96.7% | 64.33 |
| V5 | + per-company retrieval for comparisons | 100% | 100% | 100% | 0% | 96.7% | 64.33 |
| V6 | + abstention (rules + answerability check) | 100% | 100% | 100% | **100%** | 100% | 75.00 |
| V7 | + comparison second-slot table chunk (final) | 100% | 100% | 100% | 100% | 100% | **75.00** |

Why each change did or did not help:

- **V1 made things worse (recall 23.9% → 19.6%).** Rendering tables correctly
  but then splitting the flattened document with a recursive splitter cuts rows
  into fragments in which the row label, the column header and the value land
  in different chunks — and 1,500-character fragments of a number stream
  outcompete the prose the naive retriever used to find. The lesson: the value
  of `table_to_text` is realised only when the chunker respects the table as a
  unit, which is what V2 buys back (recall 82.6%).
- **V2 (layout-aware chunking) is the single biggest win (+63 pp recall).**
  With one table per chunk group and section headers in the chunk, a question
  about "net accounts receivable" hits the receivables note, not a random
  slice of text.
- **V3 (parsing + metadata filtering, +10.9 pp) fixes the two failure modes
  BM25 cannot see:** similar names ("Northgate Payments" vs "Northgate
  Robotics" share every word but the last) and the two-year trap (every
  document mentions both 2024 and 2025; only the metadata knows which year a
  report *is*).
- **V4 (tokeniser + synonyms + noise-drop, to 100% recall)** closes the
  morphology gap ("borrowings"/"borrowing") and removes the last wrong-chunk
  problem: "inventories" questions used to retrieve "Contents" and MD&A
  introduction chunks that merely contained the year tokens.
- **V5 alone changed nothing on public test** — with year-filtered pools the
  globally-ranked top 5 happened to cover both companies. Its value shows
  through V7: the allocation is the scaffold that makes the table-slot
  upgrade possible.
- **V6 (+10.7 pts) is where the 14 unanswerable questions stop being answered
  with invented confidence** — recall and kept stay at 100%, so no answerable
  question was sacrificed to abstention.
- **V7 fixes the one remaining wrong answer** (below).

### Error analysis

At V5 the only wrong answer was q023, "Which company held more cash and cash
equivalents at 31 December 2024: Lumen Harbor Foods or Sablewood Retail?".
Retrieval was already correct (recall hit, both 2024 balance-sheet facts
retrieved, 507.2 vs 445.1): the failure was *selection* — BM25 ranked the two
companies' cash flow statements first (they contain "cash" with high term
frequency), and the generator, looking at "net increase in cash" (66.8 vs
51.0) or "beginning of year" rows, compared the wrong pair and answered
"Lumen Harbor Foods". The generator is fixed and shared, so the fix had to be
in what it sees: V7 pins one unambiguous statement row per company into the
context ("Cash and cash equivalents | 31 December 2024: 507.2"), after which
the comparison is correct. The other systematic errors the design had to
survive — blended company names, FY2023 facts living only in the FY2024
report's prior-year column, CFO changes where the FY2025 report names both
the old and the new officer — are all handled by the metadata filter plus the
generator's own instruction to check the year, as the 100% across categories
shows. The remaining known weakness is the answerability check: it is one
LLM call, so a wording it misreads could either reject an answerable question
(it fails open only on API errors, not on reasoning errors) or pass an
unanswerable one; on 43 public calls it made no mistake, but a deterministic
score-threshold fallback remains future work.

### Reproduction

`results.csv` is the output of the last full `hw4.py --data-folder
public_test` run; `ablation.csv` holds the table above. Three consecutive
full runs produced identical graded metrics (100% everywhere).

## Reflection (Task 6)

The reflection on the seven questions ("what kind of person would you want to
be in a world of personal AI agents") is in
[`reflection.pdf`](reflection.pdf), written in LaTeX
([`reflection.tex`](reflection.tex)). The short version: when agents can do
most of what I can do, the durable assets are judgment about *what is worth
doing*, accountability for decisions made with imperfect information,
relationships built on trust rather than output, and the willingness to keep
the struggles that shape character — because a person optimised only for
productivity has handed their identity to their tools.
