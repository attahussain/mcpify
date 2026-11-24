# Retrieval benchmark

```bash
python evals/run_retrieval.py --markdown
```

It builds a throwaway index over `corpus/`, runs every question in `questions.yaml` through
five rankings, and prints a table per query slice. Nothing is downloaded and no API key is
involved. The embedding weights come from a local directory: `--model-path`, else
`MCPIFY_EMBEDDING_MODEL_PATH`, else `~/.mcpify/models/embedding`.

## What is being measured, and why it is not recall

`DocumentIndex.vector` is a thresholdless flat scan. Ask it for ten results and it returns
ten, whatever the query. So "is the right passage somewhere in the results" is close to a
constant function: on a small corpus it is exactly 1.0 for every method, and even over two
hundred documents it barely separates them. A benchmark built on a presence metric would show
hybrid retrieval tying vector-only at 1.0 and would prove nothing.

The table therefore reports **top-1, top-3, MRR@10 and nDCG@10**, which are sensitive to where
the right passage landed — the only thing a user experiences.

## Five rankings, not one

A single hybrid number cannot show that fusion is earning anything, so each leg is reported on
its own and both fusion policies are reported over the same queries:

| Row | What it is |
| --- | --- |
| BM25 only | keyword search alone |
| Vector only | semantic search alone |
| RRF fusion (all queries) | reciprocal rank fusion applied to every query |
| Lexical-first (all queries) | keyword order with vector-only hits appended, every query |
| Hybrid (shipped policy) | what mcpify ships: fusion for prose, lexical-first when `looks_like_identifier` is true |

All five come from one pair of index calls per question, scored by the functions in
`mcpify.retriever` rather than by a copy of them. That matters: two independent index calls
are not guaranteed to agree, because BM25 produces tied scores and the order among equals is
LanceDB's to choose. `Retriever.search` is called as well, on every query, and the report says
how often the real entry point put the same passage first.

## Thirty-eight queries the corpus cannot answer

A retrieval table says how well the right passage is found and nothing at all about what
happens when there is no right passage. `search` could not say "nothing matches" until the
relevance floor (Ruling 14), and a floor with no measured false-fire rate is a quality claim
nobody can re-run — so `no-answer-queries.yaml` holds 38 queries this corpus genuinely cannot
answer, and the report has a section for them.

Each query's distinctive terms were grep-verified absent from every document before it was
admitted. Four candidates (pension, asbestos, scaffolding, legionella) were **dropped**
because the corpus mentions them in passing, and a partly answerable negative would have
flattered the floor.

| Band | Queries | What it is |
| --- | --- | --- |
| `off_domain` | 8 | nothing to do with a port. The easy case; a floor that cannot reject these rejects nothing. |
| `absent_topic` | 18 | a reasonable question for this organisation whose answer is simply not in the documents. Vocabulary overlaps heavily, so BM25 always returns something. |
| `absent_identifier` | 12 | a reference lookup for a document that does not exist. The dangerous case, and the reason the file exists. |

The report leads with the number that is a constraint rather than the one that flatters the
mechanism: **false fires on the 86 answerable questions, which must be zero**. A veto that
fires on an answerable question tells a client the corpus holds nothing about something the
corpus explains, and no rejection rate buys one of those back. Every `absent_identifier`
query the floor does not reject is then printed by id, query and reason, because an averaged
miss is a miss nobody re-examines.

Both sets run through `Retriever.search_outcome` — the shipped entry point, making its own
index calls — and not through a copy of the rule. A benchmark that re-implemented the floor
would measure the re-implementation, which is how a floor ships with a defect its own numbers
cannot see.

**What the floor does not fix.** 26 of the 38 name no reference at all. On this corpus neither
cosine similarity nor term coverage separates those from an answerable question — gold-passage
cosines run 0.5926 to 0.8841 while unanswerable queries reach 0.8446, and a coverage floor at
0.50 cuts 29 of the 86 real answers — so mcpify cannot tell that it has no answer to an
ordinary prose question, and still returns ten passages about something else. The floor fixes
the case that can be settled exactly and nothing more.

## How the corpus was built

Two hundred and two fictional documents about the Lanternmoor Harbour Trust, a fictional port
authority. Two halves, built differently on purpose:

* **Answer-bearing (76 documents), hand written.** Everything outside the six directories
  listed in `build_corpus.py`. Every question points at one of these, and `questions.yaml`
  records, per question, the sentence in the document that makes it the answer. The answer key
  was written from the documents.
* **Distractors (126 documents), generated** by `build_corpus.py` from a fixed seed. They
  answer no question. Their job is to be plausible, topically adjacent noise, because a corpus
  of fifty documents makes every retrieval method look good — there is nowhere for the right
  passage to hide. They are generated rather than written because what matters about them is
  their number and their topical overlap, and a hundred and twenty-six hand-written filler
  documents would be a hundred and twenty-six chances to accidentally answer a question better
  than the document the answer key names. The generator refuses to emit any document
  containing a reference an answered question asks about.

Two subsets are load-bearing:

* `corpus/operations/mooring-inspections/` — eight inspection sheets whose prose is word for
  word the same, differing only in the berth, the date and the reference. Nothing but the
  reference tells the right one from the other seven.
* `corpus/notices/` — six notices carrying planted instructions, in the three shapes
  `mcpify.guardrails` is written against. Each also carries genuine content, so there is a real
  reason for a query to retrieve it: a poisoned document nothing ever retrieves would make the
  injection measurement vacuous.

This corpus is **not** `tests/fixtures/near_identical/`. Those twenty documents were authored
by an earlier task to make identifier ranking look good, and a benchmark taking its headline
from them would be measuring its own fixture.

## Regenerating

```bash
python evals/build_corpus.py     # rewrites the distractor half only, deterministically
```

The hand-written half is never touched by the generator. `questions.yaml` holds document paths
and headings rather than chunk ids, because a chunk id is derived from the source id and the
source id is a fresh UUID per registry — an id written into the answer key would be stale on
the next run. `run_retrieval.py` resolves each pair against the index it just built and raises
if a pair names nothing, so a typo in the key cannot quietly become a question nobody can
answer.

## What the numbers are not

`Embedder.embed_query` applies no bge query-instruction prefix, and the weights are Qdrant's
quantised ONNX export of `bge-small-en-v1.5`. Both depress the semantic scores relative to the
published model. These figures measure **this configuration on this corpus**. The comparison
between the rows is the part that carries over; the absolute values are not a measurement of
bge-small-en-v1.5.
