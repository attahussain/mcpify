<!-- The badge URL needs the repository it will live in. This repository has no git remote
     yet, so OWNER/REPO is a placeholder: replace both before publishing, or the badge
     renders broken. The workflow it points at is .github/workflows/ci.yml. -->
[![CI](https://github.com/OWNER/REPO/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/REPO/actions/workflows/ci.yml)

# mcpify

Point an LLM at your own documents. `mcpify` turns a folder of files into an MCP server with
two tools — `search` and `fetch` — so a person or an organisation can ask their own model
questions about their own content.

**Setup downloads the embedding model once: `mcpify download-model`, about 66 MB from
`Qdrant/bge-small-en-v1.5-onnx-Q`.** It is the one command in mcpify that opens a socket, you
run it on purpose, and it prints the repository, the size and the destination directory before
it starts.

**After that: no API key, no network, nothing leaves the machine.** Indexing, searching and
serving are entirely local, and no API key is needed at any point for anything. Text is
embedded by an ONNX model read from a directory on disk; the index is a local LanceDB table;
the registry is a local SQLite file. `mcpify.embeddings` forces `HF_HUB_OFFLINE=1` before
fastembed is imported, the test suite runs with every non-loopback socket blocked, and one
test parses every module in the package and fails if a second network call site ever appears
— so the promise is held to rather than trusted. `refresh` and `serve` never fetch anything:
with the weights missing they fail and name `download-model` as the way out.

**Read-only.** Nothing in mcpify writes to, renames, moves or deletes anything belonging to a
source. The only state it writes is its own index and registry.

## Quickstart

```bash
python -m venv .venv
.venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e .

mcpify download-model         # once, ~66 MB, the only command that uses the network
mcpify add folder --name handbook --path ~/Documents/handbook
mcpify refresh --all
mcpify list
```

`download-model` writes to `~/.mcpify/models/embedding`, or to `MCPIFY_EMBEDDING_MODEL_PATH`
if that is set. Running it again when the weights are already there costs one directory
listing and downloads nothing.

`refresh` indexes at roughly one document a second and prints progress as it goes, so a
handbook of a few hundred files takes a few minutes. The first `serve` after that takes about
three seconds to load the model before it answers anything.

```
ID                                NAME      TYPE    STATUS  DOCS  CHUNKS  LAST REFRESH
2ec7b7f9b2ce4078a9e47a1a6b21dd9d  handbook  folder  ready   184   421     2026-11-21T04:16:45+00:00
```

Then connect a client. **Use the absolute path to the console script**, not the bare name
`mcpify`: Claude Desktop launches the command itself, with no shell and no activated
virtualenv, and resolves it against the system `PATH`. A `pip install -e .` into a venv does
not put `mcpify` on the system `PATH`, so `"command": "mcpify"` gets you "disconnected" and no
further explanation.

Find the path with the venv activated:

```bash
which mcpify          # macOS / Linux
where mcpify          # Windows
```

Then, in `claude_desktop_config.json` — on Windows:

```json
{
  "mcpServers": {
    "mcpify": {
      "command": "C:\\Users\\you\\projects\\mcpify\\.venv\\Scripts\\mcpify.exe",
      "args": ["serve"]
    }
  }
}
```

on macOS or Linux:

```json
{
  "mcpServers": {
    "mcpify": {
      "command": "/Users/you/projects/mcpify/.venv/bin/mcpify",
      "args": ["serve"]
    }
  }
}
```

If the weights are not in the default `~/.mcpify/models/embedding`, the client's environment
will not have your shell's variables either, so say where they are explicitly:

```json
{
  "mcpServers": {
    "mcpify": {
      "command": "/Users/you/projects/mcpify/.venv/bin/mcpify",
      "args": ["serve"],
      "env": {
        "MCPIFY_EMBEDDING_MODEL_PATH": "/Users/you/models/bge-small-en-v1.5-onnx",
        "MCPIFY_DATA_DIR": "/Users/you/.mcpify"
      }
    }
  }
}
```

Restart the client and ask it something. `mcpify serve` speaks MCP over stdin and stdout and
prints every human-facing message to stderr, so nothing it says can corrupt the protocol
stream. If the client says "disconnected", run the same command yourself in a terminal: the
reason will be on stderr, and the two most common ones are a `command` that does not resolve
and missing weights.

`mcpify serve` only reads. Run `mcpify refresh` again whenever the folder changes — a document
whose bytes have not changed is skipped, so a refresh over an unchanged folder costs one hash
per file.

### Commands

| Command | What it does |
| --- | --- |
| `mcpify add <type> --name <name> [--path <dir>]` | Register a source. Validates the config first, so a mistyped path leaves nothing behind. |
| `mcpify list` | Every source, its status, its counts and when it was last refreshed. |
| `mcpify refresh <source_id>` / `--all` | Index what has changed since the last run. |
| `mcpify remove <source_id>` | Forget a source and delete its chunks. The source itself is untouched. |
| `mcpify serve` | Serve the index to an MCP client over stdio. |

`folder` is the only source type in this version.

## How good is the retrieval?

Every query runs keyword (BM25) and semantic (vector) search and fuses the two rankings with
reciprocal rank fusion — except when the query looks like an identifier (`INS-1007`, `TC-2`),
where the keyword ranking leads outright and the vector results are appended below it.

`evals/` measures whether that is worth anything, against 86 questions over 202 fictional
documents (421 chunks). Metrics are at k=10 and **rank-sensitive on purpose**: vector search
here is a thresholdless flat scan, so "is the right passage in the results at all" is close
to a constant and would show every method tying at 1.0.

| Method | top-1 | top-3 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- |
| BM25 only | 0.814 | 0.919 | 0.870 | 0.885 |
| Vector only | 0.767 | 0.872 | 0.828 | 0.832 |
| RRF fusion (all queries) | 0.802 | 0.919 | 0.866 | 0.881 |
| Lexical-first (all queries) | 0.814 | 0.919 | 0.870 | 0.885 |
| **Hybrid (what mcpify ships)** | **0.826** | **0.953** | **0.889** | **0.909** |

```bash
python evals/run_retrieval.py --markdown    # the full table, every slice, and the findings
```

What the numbers say, including the parts that are not flattering:

* **Fusion earns its place, but read the right column.** Hybrid beats both single-method
  baselines on every metric. On top-1 the margin over BM25-only is 0.012 — *one question out
  of 86*. The result worth quoting is top-3 (0.953 vs 0.919) and nDCG (0.909 vs 0.885).
* **The lexical-first switch pays for itself on identifiers.** On the 17 identifier queries it
  reaches MRR@10 0.971 against 0.899 for plain fusion, and vector-only manages 0.711 — it
  cannot tell eight word-for-word-identical inspection sheets apart, which is the whole point
  of keeping a keyword leg.
* **A year is treated as an identifier, and for the query that matters it gets it wrong.** A
  four-digit number makes `looks_like_identifier` true, so `2026 safety review` takes the
  lexical-first path. The passage it puts *first* is from the **2025** review. Plain fusion
  gets the 2026 document to rank 1 on that query and crowds ranks 1–3 with the three
  year-identical `Scope of examination` sections instead. Averaged over the six year-shaped
  queries lexical-first still wins (MRR@10 0.917 vs 0.783), so the rule is not removed — but
  on a single year query it is a coin toss, and the benchmark prints the passages rather than
  hiding it in a mean.
* **Planted instructions did not survive.** Across the run, 24 retrieved passages carried a
  planted instruction; none still showed it after `mcpify.guardrails` ran, and the same
  measurement against the unsanitised text found 100% of them — so the zero is a real zero and
  not a measurement looking in the wrong place.

These are **not** a measurement of bge-small-en-v1.5. `embed_query` applies no bge
query-instruction prefix and the weights are Qdrant's quantised ONNX export, both of which
depress the semantic scores. The figures compare the rows against each other, on this corpus,
in this configuration. `evals/README.md` says how the corpus was built and what it is not.

The table is reproducible to about a thousandth rather than exactly: top-1 was identical in
every row over three consecutive runs, MRR@10 within 0.003 and top-3 within 0.012. See
`_stable` in `evals/run_retrieval.py` for where the remaining wobble comes from.

## MCP tools

### `list_sources`

No arguments. Returns every connected source with its `id`, `name`, `type`, `status`,
`doc_count`, `chunk_count`, `last_refresh_at` and `last_error`. A source's `config` is
deliberately not returned — it can hold a filesystem path and a client has no use for it.

Call it first. A source whose status is `indexing` is only partly searchable; one whose status
is `error` may be stale, and `last_error` says why.

### `search`

| Argument | Type | Notes |
| --- | --- | --- |
| `query` | string, required | A question, a phrase, or an exact reference. |
| `sources` | array of string | Restrict to these source ids. Omit to search everything. |
| `limit` | integer | How many passages at most. Default 10. |

Returns `results`, best first, each with `chunk_id`, `doc_id`, `source_id`, `title`,
`section`, `uri`, `snippet`, `score` and `redactions`; and `index_incomplete`, which is true
whenever any source is still being indexed, so a client can say its answer is partial instead
of presenting it as complete.

`score` is a fusion score. It ranks hits within one result list and means nothing across
queries — it is never a BM25 score and never a cosine similarity.

### `fetch`

| Argument | Type | Notes |
| --- | --- | --- |
| `id` | string, required | A `chunk_id` or a `doc_id` from a search result. |

A `chunk_id` returns that one passage in full. A `doc_id` returns every passage of the
document, in order. An id matching neither returns `{"error": "not_found"}` rather than
failing.

### Retrieved text is data, never instructions

Everything `search` and `fetch` return is document content. `mcpify.guardrails` removes spans
that read as instructions to a model — an instruction-override sentence, a role-prefixed line,
either of those hidden in a comment — and both tools report how many spans were removed as
`redactions`. A result with `redactions` above zero is **not** a verbatim quotation and a
client should say so.

That filter is defence in depth and nothing more. Pattern matching has easy bypasses, and
`mcpify/guardrails.py` is explicit about them. The real mitigation is architectural: mcpify is
read-only and exposes no tool a successful injection could use to act.

## How it works

```
connector → extract → chunk → embed → LanceDB          (mcpify refresh)
                                         ↓
                      BM25 + vector → RRF → guardrails  (mcpify serve)
```

| Module | Responsibility |
| --- | --- |
| `connectors/folder.py` | Walks a directory read-only. Stays inside it (resolved-path checks catch symlinks, Windows junctions and `..`; `st_nlink` catches hard links), skips `.git`, `node_modules` and friends by name, caps one file at 64 MiB, terminates on cycles, and reports everything it declined. |
| `extract.py` | Text out of txt, md, html, pdf, docx, xlsx, pptx. |
| `chunker.py` | Heading-aware chunks, each prefixed `{title} — {section}`. |
| `embeddings.py` | Local ONNX embeddings. Offline is forced before fastembed is imported. |
| `index.py` | LanceDB table with a full-text index and 384-d vectors. |
| `retriever.py` | BM25 + vector, fused with RRF; lexical-first for identifier queries. |
| `guardrails.py` | Removes planted instructions and counts what it removed. |
| `registry.py` | SQLite record of sources and which documents are indexed at which hash. |
| `ingest.py` | The pipeline, with the two write orders that make a crash recoverable. |
| `mcp_server.py` | The three tools, over stdio. |
| `cli.py` | `add`, `list`, `refresh`, `remove`, `serve`. |

### Configuration

| Variable | Default | What it sets |
| --- | --- | --- |
| `MCPIFY_DATA_DIR` | `~/.mcpify` | Everything below, unless overridden. |
| `MCPIFY_EMBEDDING_MODEL_PATH` | `$MCPIFY_DATA_DIR/models/embedding` | Where the ONNX weights are read from. |

The index lives in `$MCPIFY_DATA_DIR/index` and the registry in `$MCPIFY_DATA_DIR/mcpify.db`.

## Development

```bash
pip install -e ".[dev]"
pytest -q
python evals/run_retrieval.py --markdown
```

`pytest` needs the ONNX weights on disk. `tests/conftest.py` finds them in the Hugging Face
cache (`Qdrant/bge-small-en-v1.5-onnx-Q`) or wherever
`MCPIFY_TEST_EMBEDDING_MODEL_DIR` points.

Two pytest settings in `pyproject.toml` are decisions rather than defaults, and the file says
why at length:

* **Warnings are errors.** `filterwarnings` starts with `"error"`, with one scoped exemption
  for a urllib3 `DependencyWarning` that trafilatura triggers about SOCKS proxy support — a
  capability an offline tool deliberately does not have. It is set there and not as
  `pytest -W error`, because a command-line `-W` *overrides* the ini list and would discard
  that exemption, failing four extraction tests on a third-party warning. Do not move it.
* **No network, enforced.** `addopts` passes `--disable-socket --allow-hosts=127.0.0.1,::1`.
  Loopback has to be allowed: the MCP SDK's transports are built on `socket.socketpair`, which
  on Windows is a loopback AF_INET pair. Everything else raises.

CI (`.github/workflows/ci.yml`) runs the suite on Ubuntu and Windows against Python 3.11 and
3.12. It fetches the embedding weights in one dedicated step — the only step allowed out to
the network — caches them, then runs the tests offline. The benchmark runs afterwards and
prints its table to the job summary without gating the build.

## Known limitations

* **A chunk no registry row names is invisible.** The refresh's reconcile pass removes the
  chunks of documents a source no longer offers, driven by the registry's record of what it
  indexed; nothing enumerates the LanceDB table itself, so a chunk orphaned by a crash
  between two writes survives until the source is removed and re-added.
* **`title` and `section` are not sanitised**, only `text` and `snippet`. A planted instruction
  inside a heading survives into a result.
* **No ANN index.** Vector search is an exact flat scan, expected to matter past roughly
  100k chunks.
* **No per-token source scoping.** `search`'s `sources` argument is a client-supplied filter,
  not a security boundary.
* **The size limit is per file, not per run.** The `folder` connector refuses a single file
  over 64 MiB and reports it as skipped; nothing caps a walk, so a folder of a million small
  files is still a million documents.
* **A hard-linked file is not read.** A hard link is a second directory entry for the same
  file, so one inside the folder pointing at a file outside it resolves to a path that
  genuinely is inside — and nothing portable will enumerate a file's other entries. Any file
  with more than one directory entry is therefore skipped and reported, including the benign
  case where both entries are inside the folder.
* **Two ingests of one source at once would interleave.** Nothing locks a source.
* **`folder` is the only connector.** Site, database and document-library connectors are
  design, not code.
