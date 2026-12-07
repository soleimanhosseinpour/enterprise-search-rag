# Enterprise Search — cited Q&A over Slack, email, Jira & Confluence

Company knowledge is scattered across chat threads, email, tickets and wiki pages.
This project is a question-answering service that searches all of them and
**must cite the document behind every sentence it writes**.

Built and evaluated on **[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench)**
(≈512k synthetic documents from a fictional company, 9 source types, 500 labelled questions).

```
question ─► BM25 (keyword) ─┐
                            ├─► Reciprocal Rank Fusion ─► cross-encoder rerank ─► Gemini ─► citation validator ─► answer + [doc ids]
question ─► bge-small (dense) ┘        (top 30)                (top 8)                    (retry / drop uncited)
```

## What's inside

| Stage | Implementation | File |
|---|---|---|
| Ingestion | JSON/Markdown → flat text, keeps every field searchable | `loader.py` |
| Chunking | `fixed` (word windows + overlap) vs `structure` (headings / paragraphs / messages, title-prefixed) | `chunking.py` |
| Embeddings + vector DB | `BAAI/bge-small-en-v1.5`; NumPy exact search or **Qdrant** (embedded or server) | `embeddings.py`, `vectorstore.py` |
| Retrieval | BM25 (`bm25s`), dense, **hybrid via RRF** | `retrieval.py` |
| Reranking | cross-encoder `ms-marco-MiniLM-L-6-v2` (or `BAAI/bge-reranker-base`) on top-30 | `retrieval.py` |
| Enforced citations | JSON output, every sentence needs `[n]`; code validates, retries once, then drops uncited sentences and flags the answer; abstains when the documents don't contain the answer | `generate.py` |
| Deployment | FastAPI `/ask`, Docker + docker-compose with a Qdrant server, async load tester | `api.py`, `scripts/load_test.py` |
| Evaluation | Context Recall, Context Precision (rank-aware), Hit/MRR, LLM-judged Factuality & Correctness, abstention accuracy, P50/P95/P99 | `eval/` |

## Results

### Smoke run (BM25 only, CPU, 50k-doc subset, all 500 questions, top-8 chunks)

Measured in a CPU-only sandbox: every gold document + 46k random distractors (~235k chunks).

| Chunking | Context Recall | Context Precision | Hit@8 | MRR | Retrieval P95 |
|---|---|---|---|---|---|
| structure | 0.779 | 0.668 | 0.823 | 0.731 | 3.6 ms |
| fixed (200w, 40 overlap) | 0.782 | 0.681 | 0.828 | 0.737 | 3.1 ms |

Recall by question type (BM25, structure): basic 0.87 · **semantic 0.52** · project-related 0.69 ·
completeness 0.63 · constrained 0.95 · conflicting-info 0.97.
Keyword search breaks down on *semantic* questions (few shared words), which is the gap that dense and
hybrid retrieval are meant to close; see the full experiment below.

### Retrieval comparison (GitHub Actions CPU runner, 20k-doc subset, all 500 questions, top-8 chunks)

All gold documents + random distractors (20,000 docs → 95,013 structure-aware chunks);
embeddings `BAAI/bge-small-en-v1.5` (256-token cap), reranker `cross-encoder/ms-marco-MiniLM-L-6-v2` on the top 30.

| Retrieval | Context Recall | Context Precision | Hit@8 | MRR | Recall on *semantic* Qs | Latency P95 | P99 |
|---|---|---|---|---|---|---|---|
| BM25 | 0.822 | **0.722** | 0.862 | **0.780** | 0.62 | **2 ms** | 15 ms |
| Dense (bge-small) | 0.617 | 0.518 | 0.674 | 0.570 | 0.33 | 115 ms | 131 ms |
| Hybrid (RRF) | **0.829** | 0.686 | 0.879 | 0.746 | **0.66** | 122 ms | 131 ms |
| Hybrid + rerank | 0.818 | 0.706 | **0.883** | 0.777 | 0.65 | 2.9 s | 2.9 s |

**Findings**

* **A small general-purpose embedder loses to BM25 on company data.** The corpus is full of
  internal names, ticket ids, metric names and config keys; exact-term matching wins on most
  question types, and bge-small is weakest exactly on the *semantic* questions (0.33).
* **Hybrid is still the best for recall**: fusing both lists keeps BM25's strengths and adds the
  documents only the embedder finds (semantic questions 0.62 → 0.66, basic 0.91 → 0.94).
* **Reranking improves ordering, not coverage**: MRR and precision go up versus plain hybrid,
  but on CPU it costs ~2.8 s per query at P95. That is the latency/quality trade-off P95 makes
  visible; on a GPU (or with a smaller candidate list) it drops to tens of milliseconds.
* Indexing throughput on the CPU runner: ~13 chunks/s for embeddings (≈2 h for 95k chunks),
  versus ~4 min for BM25. Large corpora need a GPU or a lighter embedder.

Next experiments: a stronger embedder (`bge-base`, `e5-base`) on GPU, the full 512k corpus, and
answer generation with the LLM judge (Factuality, Correctness) via
`gh workflow run experiment.yml -f generate_limit=100` once a `GEMINI_API_KEY` secret is set.

## Quick start

```bash
git clone https://github.com/onyx-dot-app/EnterpriseRAG-Bench ../EnterpriseRAG-Bench   # ~4 GB
pip install -e ".[models,dev]"
pytest                                   # unit tests, no downloads needed

# 1) index (50k docs ≈ 5 min BM25 on CPU; dense embeddings ≈ 10–15 min on a Colab T4)
python scripts/build_index.py --bench-root ../EnterpriseRAG-Bench --max-docs 50000 \
    --chunking structure --out indexes/structure-50k

# 2) retrieval-only evaluation (no API key needed)
for m in bm25 dense hybrid; do
  python scripts/run_eval.py --bench-root ../EnterpriseRAG-Bench --index indexes/structure-50k --mode $m
done
python scripts/run_eval.py --bench-root ../EnterpriseRAG-Bench --index indexes/structure-50k \
    --mode hybrid --rerank cross-encoder/ms-marco-MiniLM-L-6-v2

# 3) answers + LLM judge (Gemini)
export GEMINI_API_KEY=...
python scripts/run_eval.py --bench-root ../EnterpriseRAG-Bench --index indexes/structure-50k \
    --mode hybrid --rerank cross-encoder/ms-marco-MiniLM-L-6-v2 --generate --judge --limit 150

# 4) serve + load test
INDEX_DIR=indexes/structure-50k uvicorn esearch.api:app --port 8000
python scripts/load_test.py --bench-root ../EnterpriseRAG-Bench --n 200 --concurrency 8
```

Docker: `docker compose up` (API on :8000, Qdrant on :6333; build the index with
`--vector-store http://localhost:6333` first).

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question":"What are the default size limits for multipart uploads?"}' | jq .answer
```

## Metric definitions

* **Context Recall** — share of the question's gold documents present in the final context.
* **Context Precision** — mean of precision@i over the ranks *i* that hold a relevant chunk
  (RAGAS-style), so it rewards putting useful chunks at the top.
* **Factuality** — the judge splits the answer into atomic claims and checks each one against the
  retrieved context; score = supported / total. Catches claims the model added on its own.
* **Correctness** — share of the benchmark's `answer_facts` the answer covers.
* **P95 / P99 latency** — 95% / 99% of requests finished within this time; shows the slow-tail
  experience that an average hides.

## Design decisions

* **RRF instead of score blending** – BM25 scores and cosine similarities live on different scales;
  rank fusion needs no tuning and is robust.
* **Rerank only the top 30** – a cross-encoder is far more accurate than a bi-encoder but costs one
  forward pass per (query, chunk) pair, so it must run on a short list to keep P95 low.
* **Citations are enforced in code, not just requested in the prompt** – the model's output is
  parsed and validated; unsupported sentences never reach the user unflagged.
* **Abstention** – 20 benchmark questions have no answer in the corpus; the system must say so
  instead of guessing.

## Repo layout

```
src/esearch/   loader · chunking · embeddings · vectorstore · retrieval · generate · pipeline · api · eval/
scripts/       build_index.py · run_eval.py · load_test.py
results/       JSON outputs of every run (per-question rows + summary)
tests/         offline unit + end-to-end tests (hashing embedder, scripted LLM)
```
