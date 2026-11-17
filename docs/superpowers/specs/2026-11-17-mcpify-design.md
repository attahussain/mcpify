# mcpify — turn any source into your own MCP server

**Date:** 2026-11-17
**Status:** design, awaiting approval
**Author:** Atta Hussain (with Claude)

> `mcpify` is a working name. Rename freely; nothing in this design depends on it.

## Intent and why

People and organizations want their own MCP servers over their own content, and today that
means writing a bespoke server per source. The effort is the barrier, not the idea.

mcpify removes that effort. An admin runs one container inside their own network, adds a
source through a web page — a folder, a website, a SQL database, a REST API, a SharePoint
library — and gets back a URL and token they paste into Claude Desktop, Cursor, or any MCP
client. Their documents and credentials never leave their infrastructure.

The answer to a question is produced by whatever model the user already has: Claude, an
OpenRouter-backed model, a local model, or their own code calling the REST API. mcpify's job
is to find and return the right material, with citations, not to think for them.

## Goals

1. A non-developer admin can go from `docker compose up` to a **configured** MCP server in
   minutes. Indexing continues in the background; see *Freshness*.
2. Five source types in v1: **local folder**, **website crawl**, **SQL database**,
   **REST/OpenAPI**, **SharePoint document library**.
3. Retrieval quality good enough to publish a benchmark table, in the style of
   [SiteBrain](https://github.com/attahussain/sitebrain-agents).
4. Content stays on the operator's infrastructure. No phoning home, no vendor lock-in, and
   **no API key required to run anything in v1**.
5. The same engine is usable from a CLI for developers who would rather skip the UI.
6. Adding a sixth source type is writing one connector class, not touching the core.

## Non-goals

- A hosted, multi-tenant SaaS. Self-hosted only.
- Replacing the client's model. mcpify returns material; the client reasons over it.
- Being a general web scraper, ETL tool, or data warehouse.
- Supporting every database engine. PostgreSQL, MySQL/MariaDB, SQL Server and SQLite cover v1.

## Anti-goals

Things that would make this a failure even if it technically worked:

- **Write access in v1.** See *Security model*. Deferred deliberately, not forgotten.
- **Any feature whose safety depends on a model reliably ignoring hostile text.**
- **Setup that requires reading documentation.** If an admin needs the README to add a source,
  the wizard has failed.
- **Silent staleness.** If an index is out of date, still building, or a refresh failed, the UI
  and the MCP tool output must say so.
- **Requiring a paid API key to evaluate the project.**

## Constraints

- **Prompt injection has no reliable technical fix.** Design assumes retrieved content is
  hostile and bounds the damage rather than pretending to filter it perfectly.
- **No Microsoft 365 tenant is available to the author.** SharePoint cannot be verified against
  live Graph. See *SharePoint without a tenant*.
- **Python 3.11+**, matching the author's existing repos (FastAPI, Docker, LanceDB, CI).
- **Single-node.** No distributed queue, no cluster. One container plus its volume.
- **Must run offline.** Model weights ship in the image; no download on first run.
- Documents in the public repo are fictional demo data. No employer content, ever.

## Approaches

Three were considered.

**1 — Index everything.** Every connector normalizes its source to text chunks in one LanceDB
index; `search` runs hybrid retrieval across all sources at once.
*Trade:* one code path and the simplest mental model, but a two-million-row database does not
belong in a text index, and everything is as stale as the last refresh.

**2 — Query live, index nothing.** `search` fans out to each source's native search and merges.
*Trade:* always fresh and scales to any size, but quality becomes hostage to each backend —
mediocre for SharePoint, absent for most websites — with no semantic matching, no ranking under
our control, and nothing meaningful to benchmark.

**3 — Index documents, query data live. (chosen)** Document sources are ingested and indexed
with hybrid retrieval. Structured sources are exposed as generated, parameterized read tools
alongside an indexed description of their schema.
*Trade:* two code paths, and `search` behaves differently per source type. In exchange each
source is handled the way its shape demands, databases stay fresh without being stuffed into a
vector store, and the parameterized-tool machinery is exactly what v2 write tools require.

**Chosen: 3.** Documents and databases are different problems and option 1 breaks on that.
Option 3 puts proven work — hybrid BM25 + vector retrieval, lexical-first ranking for
identifiers, injection stripping, an eval harness — where it genuinely applies, and leaves the
v2 write path a short step rather than a rewrite.

## Design

### Shape

```
                    ┌─────────────────────────────────┐
                    │   admin web UI (add source,     │
                    │   review, refresh, logs)        │
                    └───────────────┬─────────────────┘
                                    │
  mcpify CLI ───────────────────┐   │
                                ▼   ▼
                    ┌─────────────────────────────────┐
                    │            core                 │
                    │  registry · connectors ·        │
                    │  indexer · retriever ·          │
                    │  tool generator · scheduler     │
                    └───┬─────────────────────┬───────┘
                        │                     │
              ┌─────────▼────────┐   ┌────────▼─────────┐
              │ LanceDB index    │   │ live connections │
              │ (documents)      │   │ (SQL, REST)      │
              └──────────────────┘   └──────────────────┘
                        │
       ┌────────────────▼──────────────────┐
       │  MCP server (stdio + HTTP)        │
       │  REST API (same capabilities)     │
       └───────────────────────────────────┘
```

One container. One SQLite file for configuration, source registry, schedules, tokens and audit
log. One LanceDB directory for the document index. Secrets encrypted at rest with a key from
the environment, never written to the config database in plaintext.

### Source types

| Type | Handling | Produces |
|---|---|---|
| Local folder | Walk a mounted directory, extract text | indexed documents |
| Website | Crawl within scope rules, extract main content, strip boilerplate | indexed documents |
| SharePoint | Microsoft Graph: enumerate a document library, download files, extract text | indexed documents |
| SQL database | Introspect schema; generate parameterized read tools; index a schema description | live read tools + schema docs |
| REST / OpenAPI | Parse the spec; generate parameterized read tools from GET operations | live read tools + endpoint docs |

The **local folder** connector exists so that anyone who clones the repo has a working MCP
server over their own documents in about a minute with no credentials at all. It also gives the
document pipeline full end-to-end test coverage without any network dependency.

### SharePoint without a tenant

The author has no Microsoft 365 tenant, so this connector cannot be verified against live Graph.
It is still worth building, under these terms:

- SharePoint is a **thin adapter** over the same document pipeline the folder and website
  connectors exercise. Only the Graph API calls are unverified; everything downstream is tested.
- The connector is written against Microsoft's **published Graph schema**, with contract tests
  asserting that response parsing matches the documented shapes.
- CI runs it against a **Graph simulator** (Microsoft Dev Proxy or an equivalent local stub),
  covering enumeration, paging, download, delta refresh, throttling (429) and expiry.
- **Auth is app-only** (client credentials). Delegated/device-code auth is out of v1: scheduled
  background refresh is a core feature, and delegated tokens break when no user is present.
- The README states plainly that SharePoint is verified against Graph's published contract and
  a simulator, not a live tenant. No claim beyond that.

### Document pipeline

1. **Connect** — credentials captured in the wizard, validated immediately, stored encrypted.
2. **Pull** — walk, crawl or enumerate. Websites honour `robots.txt`, a same-origin default, a
   page cap and a depth cap, all visible and editable in the wizard.
3. **Extract** — HTML, PDF, DOCX, XLSX, PPTX, Markdown, plain text.
4. **Chunk** — by heading section, each chunk prefixed with "document title — section", as in
   SiteBrain.
5. **Index** — LanceDB with a full-text (BM25) index and a local embedding model
   (`bge-small-en-v1.5`), whose weights ship inside the image. Nothing leaves the network.
6. **Record** — source id, document id, chunk id, URL, title, retrieved-at, content hash.

### Structured pipeline

1. **Introspect** — tables, columns, types, primary and foreign keys, row-count estimates,
   and any schema/column comments. For REST, parse the OpenAPI document.
2. **Propose — deterministic, no model required.** For each table the generator emits a fixed
   set of templates: list-with-filters, get-by-primary-key, and filter-by-indexed-column.
   Descriptions are composed from table and column names plus any schema comments. Each template
   is a **fixed statement with typed parameters**; the model supplies values, never the
   statement. If the operator has configured an OpenAI-compatible endpoint, a "polish
   descriptions" button appears — strictly optional, and it only ever rewrites description text,
   never a statement.
3. **Review** — the admin sees each proposed tool: its name, description, parameters, and the
   exact statement template. They may enable it, reject it, or **edit its name, description and
   parameter metadata**. They may **not** edit the statement template; allowing that would
   reintroduce the free-form-SQL risk through operator error. Nothing is live until enabled.
4. **Index the schema description** so `search` can surface what is askable. Each schema chunk
   **names the exact tool to call and its parameter signature**, so a model goes from "there is
   a table of orders" to a correct call without guessing.

**Scale.** A 200-table database introspects into hundreds of candidates. MCP clients degrade
past a few dozen tools, so: nothing is enabled by default, the review UI is built for bulk
triage (search, filter, enable-selected), and there is a hard cap of **64 enabled structured
tools per instance**, with a clear message when it's reached. Flat tools are kept rather than a
single `query(tool_name, params)` dispatcher, because flat tools are what clients present well
to models. The server emits `notifications/tools/list_changed` when an admin enables or disables
anything.

**REST specifics.** v1 is **GET-only, mechanically enforced** — no admin promotion of POST
endpoints, because "this POST is really a read" is exactly the judgement call that goes wrong.
Upstream auth is captured in the wizard and supports API key header, bearer token, and OAuth2
client credentials; one source carries one auth scheme.

### MCP surface

Always present:

- `list_sources()` — what is connected, what it contains, when each was last refreshed, whether
  that refresh succeeded, and whether indexing is still in progress.
- `search(query, sources?, limit?)` — hybrid retrieval over indexed documents. Returns ranked
  chunks with `chunk_id`, source, title, URL and a snippet. Lexical-first ranking when the query
  contains an exact identifier. Schema descriptions are returned in a **separate
  `schema_matches` section**, never interleaved with document results, so they cannot crowd out
  real content.
- `fetch(chunk_id | document_id)` — the full chunk or document, with provenance.

Plus, per enabled structured tool, a generated read tool such as
`query_orders(status: str, since: date, limit: int = 50)`.

**Transports:** stdio for the CLI and local clients; streamable HTTP for the server, which is
what the admin pastes into a remote client. Tokens are **scoped to a named set of sources**: a
token's `tools/list` shows only the structured tools for sources it can reach, and its `search`
and `fetch` are filtered at the retrieval layer, not after. This is what makes it safe to serve
a public website and an internal document store from one instance.

### Freshness

Each source has a refresh policy: manual, or a schedule the admin sets. Refreshes are
incremental where the source supports it (content hash for folders and crawls, Graph delta
tokens for SharePoint).

**Initial indexing is asynchronous.** "Minutes to a working server" means configured in minutes;
a large crawl keeps running afterwards. Progress is shown in the UI, reported by `list_sources`,
and `search` works against a partially built index while clearly stating that it is incomplete.

**Structured sources are re-introspected on the same schedule.** If a column an approved tool
depends on disappears, that tool is **automatically disabled**, the admin is notified, and
`list_sources` says so. A broken tool never silently returns errors to a model.

Failures surface in the UI **and** in `list_sources` output, so a model can tell the user the
index is stale rather than answering from old material.

### REST API

Every MCP capability is also a REST endpoint, so callers that do not speak MCP — scripts, an
internal app, an OpenRouter-backed agent — get the same search and fetch. Same scoped tokens.

### Optional server-side answering

Off by default. When an operator configures an OpenAI-compatible endpoint and key — OpenRouter,
Azure OpenAI, a local Ollama — an `answer(question)` tool appears that runs retrieval and
composes a cited answer server-side. This exists for non-MCP callers and for benchmarking; it is
never required, and no key ships with the project.

### Security model

v1 is **read-only**. The worst outcome of a successful prompt injection is a misleading answer,
which is the inherent risk of any RAG system.

- **Admin UI** sits behind a single administrator account with a password set on first run and
  a session cookie. There is no multi-user model in v1.
- **Scoped tokens.** Each client token names the sources it may reach; enforcement is in the
  retrieval and tool-listing layers.
- **Retrieved content is treated as data, never instructions.** Known injection patterns are
  stripped from retrieved text, as in SiteBrain, on the explicit understanding that this is
  mitigation and not a guarantee.
- **Read-only credentials.** The wizard asks for a read-only database role and says why.
- **No free-form query execution.** No tool accepts SQL or a URL from the model, and no admin
  can introduce one through the review UI.
- **Egress control** is enforced **in-process**: a single HTTP client wraps every outbound call
  against a per-source host allowlist, re-checked after each redirect and against the resolved
  IP to defeat DNS rebinding. A configured OpenAI-compatible endpoint is an explicit allowlist
  entry. Network-level hardening is documented as a recommended addition, not a substitute.
- **Audit log.** Every tool call recorded: tool, parameters, token identity, timestamp, result
  size. Append-only.
- **Secrets** encrypted at rest; never returned by any API; redacted in logs.

**Deferred to v2, by decision:** write-back tools. When they come, they come under fixed
statement templates with typed parameters, a separate write-scoped credential, human
confirmation showing the exact resolved statement and values, and the same append-only audit.

**Deferred to v2:** proxying third-party public MCP servers. A remote server can silently change
its tool descriptions and inject instructions into a user's model. If it returns, it returns
with pinned tool definitions and re-approval required on any change.

### Evaluation

A benchmark harness in the repo, producing a published results table:

- **Retrieval quality** — a fixture corpus of roughly 200 documents with 60+ questions and
  known-correct chunks; top-1 and top-3 accuracy for BM25 alone, vector alone, and the shipped
  hybrid. **Target: the shipped hybrid beats both single-method baselines on top-1**, which is
  the claim being made. SiteBrain's published numbers are context, not a quota.
- **Identifier queries** — a subset of near-identical documents distinguished only by an ID,
  demonstrating lexical-first ranking where embeddings fail.
- **Injection resistance** — documents containing injected instructions; measures how often they
  survive into tool output.
- **Setup time** — wall-clock from container start to a working MCP endpoint, per source type,
  because ease of setup is the product's actual claim.

Retrieval and injection benchmarks run with **no API key**, so anyone can reproduce them. They
run in CI for regression visibility but **do not gate the build**, since small ranking shifts
shouldn't block unrelated work.

### Connector interface

The extension point. A connector implements discovery, validation, pull (or introspect), and
refresh. Adding a source type means adding one class and registering it; the indexer, retriever,
scheduler, UI wizard and MCP surface need no changes.

## Calls made during builder review

A reviewer read this document as a builder would and found eleven places needing a decision.
These were settled by the author's agent, not by Atta, and are listed here so they can be
checked:

1. **Token scoping** — per-source, not all-or-nothing. Retrofitting authz later is expensive and
   mixing internal and public sources in one instance must be safe.
2. **Admin UI auth** — single admin account, password, session cookie. No multi-user in v1.
3. **Tool proposals are deterministic** — no model required, preserving the no-API-key goal.
   Optional AI description polish only.
4. **Flat tools with a 64-tool cap** rather than a dispatcher. Clients present flat tools better.
5. **Schema chunks name the exact tool to call** and return in a separate `schema_matches`
   section, so they cannot crowd out document results.
6. **REST is GET-only, mechanically** — no admin promotion of POST reads.
7. **Schema drift auto-disables** affected tools and reports it.
8. **"Minutes" means configured**, with async indexing, visible progress, and honest partial
   results.
9. **Egress allowlist is in-process** with redirect and DNS-rebind checks; embedding weights ship
   in the image so it runs offline.
10. **Admins cannot edit statement templates** — only names, descriptions and parameter metadata.
11. **Benchmark target** is beating both single-method baselines on top-1; runs in CI without
    gating it.

Plus one decision following from Atta's answer on tenant access: **a local-folder connector is
added to v1**, and **SharePoint ships verified against Graph's published contract and a
simulator only**, stated as such in the README.

## What's left to the builder

- Internal module layout and class names.
- Web UI framework and styling, subject to it being server-rendered and simple.
- Crawler implementation and the HTML main-content extraction library.
- Chunk size and overlap, tuned against the benchmark rather than guessed.
- Scheduler and background-job mechanism.
- Encryption library for secrets at rest.
- Choice of Graph simulator and the shape of its fixtures.
- Test fixtures and the demo corpus, provided they are fictional.
- Packaging and release mechanics.
