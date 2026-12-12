# ⚖️ EU AI Act & GDPR RAG — a grounded legal assistant with a statistically rigorous evaluation

[![CI](https://github.com/sekaz06/rag-eu-ai-act/actions/workflows/ci.yml/badge.svg)](https://github.com/sekaz06/rag-eu-ai-act/actions/workflows/ci.yml)
[![Docker image](https://github.com/sekaz06/rag-eu-ai-act/actions/workflows/docker.yml/badge.svg)](https://github.com/sekaz06/rag-eu-ai-act/pkgs/container/rag-eu-ai-act)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

Question-answering assistant over the **EU Artificial Intelligence Act (Regulation (EU) 2024/1689)** and the
**GDPR (Regulation (EU) 2016/679)**. Every answer cites the articles it relies on, and the system explicitly refuses
to answer when the information is not in the corpus.

What sets this project apart is its **evaluation bench**: five retrieval strategies compared on 236 annotated
questions with **bootstrap confidence intervals** and **paired significance tests**, an **error analysis**,
**ablations**, and an evaluation of the **generated answers** (refusals, citations, article mentions).

**Key findings** (details and files in [Results](#results)):

- **Dense retrieval alone is the best configuration**: recall@5 = 0.839 [0.797, 0.879], against 0.603 for BM25.
  Plain hybrid fusion is significantly *worse* than dense (−0.062 recall@5, p = 0.003), and a light cross-encoder
  reranker brings no significant gain while being 5 times slower.
- **The main failure mode is structural**: recitals (the preamble) are 38% of the corpus and outrank the articles
  they paraphrase. Removing them from the index raises recall@5 to 0.916 (+0.085, p < 0.001).
- **Generation**: the local 3B model refuses 19 of 20 out-of-corpus questions and wrongly refuses 3.8% of the
  in-corpus ones, but 30% of its answers carry no citation marker.

![The Streamlit app answering a question with its sources](docs/screenshot.png)

## Architecture

```mermaid
flowchart LR
    A["EUR-Lex PDFs"] --> B["Article-level chunking"]
    B --> C[("Chunks")]
    Q["User question"] --> D["BM25"]
    Q --> E["Dense retrieval (bge-m3)"]
    C --> D
    C --> E
    D --> F["Weighted RRF fusion"]
    E --> F
    E --> G["Cross-encoder reranker"]
    F --> G
    E --> H["LLM answer with citations, or refusal"]
    F --> H
    G --> H
    H -.-> I["Evaluation: retrieval metrics, refusals, citations, bootstrap CIs"]
```

Five retrieval configurations can be benchmarked side by side:

| Config | Pipeline |
|---|---|
| `bm25` | Lexical retrieval only |
| `dense` | Bi-encoder retrieval only (**retained**, see Results) |
| `hybrid` | BM25 + dense, merged with (weighted) Reciprocal Rank Fusion |
| `hybrid_rerank` | `hybrid`, then the top candidates reordered by a cross-encoder |
| `dense_rerank` | `dense`, then the top candidates reordered by a cross-encoder |

| Component | Choice | Why |
|---|---|---|
| Chunking | Split by article, then 250-word windows (50-word overlap) | Follows the legal structure; evaluation labels stay valid when chunk size changes |
| Lexical | BM25 implemented from scratch (inverted index, NumPy) | Essential for article numbers and exact legal terms |
| Dense | `BAAI/bge-m3` (multilingual) | Captures paraphrases; works in English and French |
| Fusion | Reciprocal Rank Fusion, optionally weighted per retriever | Robust, no score calibration needed |
| Reranking | `BAAI/bge-reranker-v2-m3` by default; `cross-encoder/ms-marco-MiniLM-L-6-v2` as a light alternative | The default is multilingual but too slow on a laptop CPU; the benchmark below uses the light model |
| Generation | Any OpenAI-compatible endpoint (Ollama by default) | Runs fully locally, or with a hosted API; the app falls back to retrieval-only mode without an LLM |

## Quick start

```bash
git clone https://github.com/sekaz06/rag-eu-ai-act.git && cd rag-eu-ai-act
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[all]"
```

The corpus is versioned (`data/processed/chunks.jsonl`, 808 chunks of public legal text), so everything runs
right after the install:

```bash
python -m ragbench.eval.run --configs dense bm25 hybrid hybrid_rerank dense_rerank --k 5   # retrieval benchmark
ollama pull qwen2.5:3b-instruct           # or any other model, set via LLM_MODEL
LLM_MODEL=qwen2.5:3b-instruct streamlit run app/streamlit_app.py                          # web UI
```

With `make`: `make eval`, `make app`, `make test`, `make lint`. Without a reachable LLM the app starts in
**retrieval-only mode** and shows the passages it found.

To rebuild the corpus from the sources, download the English PDFs from EUR-Lex into `data/raw/`
(`ai_act.pdf` for Regulation (EU) 2024/1689, `gdpr.pdf` for Regulation (EU) 2016/679 — the file name becomes the
document id used in the labels) and run `python -m ragbench.ingest`.

### Docker

```bash
docker run -p 8501:8501 ghcr.io/sekaz06/rag-eu-ai-act:latest          # retrieval-only mode
docker run -p 8501:8501 -e LLM_BASE_URL=https://api.groq.com/openai/v1 \
  -e LLM_API_KEY=... -e LLM_MODEL=<a chat model of the provider> ghcr.io/sekaz06/rag-eu-ai-act:latest
```

The image is built and published by GitHub Actions when the code, the app or the corpus changes on `main`. It contains the corpus, the
embedding model and the precomputed embeddings, so it starts without downloading anything. The files of the
Hugging Face Space (which simply reuses this image) are in [`deploy/space/`](deploy/space).

### Hosted demo (Streamlit Community Cloud)

The repository deploys as it is on [Streamlit Community Cloud](https://share.streamlit.io): choose
`app/streamlit_app.py` as the entry point and paste [`deploy/streamlit/secrets.example.toml`](deploy/streamlit/secrets.example.toml)
into the app secrets. The free tier has little memory, so the demo uses **lighter models than the benchmark**
(`bge-small-en-v1.5` embeddings, whose corpus embeddings are versioned in `data/cache/` for a fast start): its
retrieval is weaker than the `bge-m3` numbers reported below (recall@5 of 0.727 against 0.831 in the ablations).

### Settings

All settings are environment variables (see `src/ragbench/config.py`); the evaluation scripts also accept them as
command-line options (`--embedding-model`, `--rrf-k`, `--dense-weight`, `--n-candidates`, `--max-words`, `--overlap`).

| Variable | Default | Effect |
|---|---|---|
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | Bi-encoder for dense retrieval |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Cross-encoder for the `*_rerank` configs |
| `N_CANDIDATES` | `50` | Candidate pool per retriever before fusion / reranking |
| `RRF_K`, `DENSE_WEIGHT` | `60`, `0.5` | Fusion constant; weight of dense in the hybrid fusion (BM25 gets the rest) |
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | local Ollama, `qwen2.5:7b-instruct` | OpenAI-compatible endpoint used for generation |
| `LLM_MAX_TOKENS` | `1024` | Upper bound on the answer length |
| `RAG_LANG` | `en` | BM25 stopwords and generation prompt language (`en` or `fr`) |

**The published results do not use all the defaults.** They were produced on a MacBook Air M1 (8 GB, no GPU) with
the default embeddings (`BAAI/bge-m3`) but the light reranker, a smaller candidate pool and a smaller LLM:

```bash
export TOKENIZERS_PARALLELISM=false   # avoids a tokenizer deadlock on macOS
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2 N_CANDIDATES=20 \
  python -m ragbench.eval.run --configs dense bm25 hybrid hybrid_rerank dense_rerank --k 5
LLM_MODEL=qwen2.5:3b-instruct python -m ragbench.eval.generation --config dense --k 5
```

Every result file in `results/` records the models, `k`, the number of questions, the date and the git commit of
the run, and the same information is printed under the title of each report.

### Language

The corpus language is set with `RAG_LANG` (`en` by default, or `fr`). To run on the French texts, ingest the
French PDFs (`ai_act.pdf`, `rgpd.pdf`) and use the French question set (35 questions):

```bash
export RAG_LANG=fr
python -m ragbench.eval.run --questions data/eval/questions_fr.jsonl --configs dense bm25 hybrid
```

## Evaluation methodology

- **Test set**: `data/eval/questions.jsonl`, 256 questions: 236 in-corpus (113 on the AI Act, 110 on the GDPR,
  13 on both) and 20 out-of-corpus. Four in-corpus types: `definition` (40), `factual` (87), `paraphrase` (64,
  everyday wording far from the legal text) and `multi_article` (45, several articles needed).
- **Labels**: each question lists its relevant sections (`"relevant": ["gdpr::Article 33"]`). 201 questions also
  carry `evidence`: short verbatim quotes of the legal text, checked automatically against the labelled articles
  at every run. A label only counts as verified once a human has read the article (`"verified": true`); the
  current count is printed in every report ("Labels checked by hand"). `python -m ragbench.eval.review` prints,
  for each unverified question, the labelled articles and the retrieved sections that are not labelled;
  the corrections applied so far are tracked in [`data/eval/label_suggestions.md`](data/eval/label_suggestions.md).
- **Relevance unit**: the section (article or annex), not the chunk, so that different chunking strategies are
  compared fairly.
- **Retrieval metrics**: Recall@k, Hit@k, MRR, nDCG@k, latency.
- **Uncertainty**: 95% bootstrap confidence intervals over questions (10,000 resamples).
- **Comparisons**: paired bootstrap on the same questions (difference B − A, 95% CI, two-sided p-value).
- **Generation metrics** (`python -m ragbench.eval.generation`): correct refusal rate on out-of-corpus
  questions, false refusal rate on in-corpus questions, citation validity (the cited `[n]` exist), citation
  precision (the cited sources come from a relevant article), mention of the right article number, and an
  optional LLM-judged faithfulness score (`--judge-model`, prompt versioned in the code).

## Results

All numbers below are copied from the files in [`results/`](results), which are produced by the commands above.

### Retrieval

From [`results/latest.md`](results/latest.md) (n=236, k=5, 95% bootstrap CI; commit `af7cdb5`, 2026-12-11):

| config | recall@5 | hit@5 | mrr | ndcg@5 | latency (ms) |
|---|---|---|---|---|---|
| **dense** | 0.839 [0.797, 0.879] | 0.894 [0.856, 0.932] | 0.711 [0.664, 0.757] | 0.720 [0.678, 0.761] | 67 |
| bm25 | 0.603 [0.543, 0.662] | 0.648 [0.589, 0.708] | 0.477 [0.421, 0.532] | 0.488 [0.435, 0.540] | <1 |
| hybrid | 0.776 [0.727, 0.825] | 0.826 [0.775, 0.873] | 0.608 [0.556, 0.659] | 0.630 [0.583, 0.676] | 60 |
| hybrid_rerank | 0.819 [0.773, 0.862] | 0.864 [0.818, 0.907] | 0.679 [0.629, 0.729] | 0.695 [0.650, 0.740] | 360 |
| dense_rerank | 0.817 [0.770, 0.861] | 0.860 [0.814, 0.903] | 0.691 [0.641, 0.740] | 0.702 [0.656, 0.748] | 368 |

Paired comparisons against `dense` (difference, 95% CI, p-value):

| config | recall@5 | mrr |
|---|---|---|
| bm25 | -0.236 [-0.297, -0.175] p<0.001 | -0.234 [-0.291, -0.178] p<0.001 |
| hybrid | -0.062 [-0.105, -0.022] p=0.003 | -0.103 [-0.148, -0.059] p<0.001 |
| hybrid_rerank | -0.020 [-0.067, +0.028] p=0.414 | -0.031 [-0.080, +0.017] p=0.208 |
| dense_rerank | -0.022 [-0.072, +0.027] p=0.385 | -0.020 [-0.069, +0.028] p=0.415 |

How to read this:

- **Dense retrieval alone is the retained configuration.** Nothing beats it, and it is the simplest pipeline.
- **Plain hybrid fusion hurts.** BM25 is far behind dense on this test set (a large share of the questions are
  paraphrases or definitions worded differently from the legal text), so giving it half of the vote in the fusion
  pulls good dense results down. The difference is significant on all four metrics.
- **The light reranker does not pay for itself.** With `ms-marco-MiniLM-L-6-v2`, the reranked configurations are
  statistically indistinguishable from `dense` while being about 5 times slower (about 360 ms vs 67 ms per query on the
  laptop). This says nothing about the larger multilingual `bge-reranker-v2-m3`, which has not been benchmarked
  yet (see [`notebooks/rerank_gpu.ipynb`](notebooks/rerank_gpu.ipynb)).

### Error analysis

`python -m ragbench.eval.errors results/retrieval-<stamp>.json` classifies every miss (no relevant article in the
top 5) by the section ranked first. Full report: [`results/error_analysis.md`](results/error_analysis.md).

| config | misses | recital instead of article | neighbouring article | other article | wrong document |
|---|---|---|---|---|---|
| dense | 25 (10.6%) | 12 | 3 | 9 | 1 |
| bm25 | 83 (35.2%) | 35 | 9 | 25 | 14 |
| hybrid | 41 (17.4%) | 17 | 5 | 14 | 5 |
| hybrid_rerank | 32 (13.6%) | 19 | 2 | 7 | 4 |
| dense_rerank | 33 (14.0%) | 21 | 2 | 7 | 3 |

- **Recitals crowd out the articles.** The preamble of each regulation restates the articles in plainer language.
  Recital chunks are 310 of the 808 chunks (38%) and about 41% of everything `dense` retrieves, and a recital
  ranked first explains 12 of its 25 misses. The rerankers make this worse (19 and 21 misses of this kind): they
  prefer the explanatory wording of the recitals to the normative wording of the articles.
- **Definitions and paraphrases are the hard question types** for `dense`: 22% and 16% of misses, against 3% for
  `factual` and 7% for `multi_article` questions. Definitions all live in one long article per regulation (Article 3 of
  the AI Act, Article 4 of the GDPR), which is split into many chunks that compete with the article that actually
  uses the term (e.g. "binding corporate rules" retrieves GDPR Article 47 instead of the definition in Article 4).
- **BM25 misses 60% of the definitions and 48% of the paraphrases**, and is the only configuration that often
  lands in the wrong regulation (14 misses).
- 11 questions are missed by all five configurations; they are listed in the report with what was retrieved
  instead. Some of them may be labelling issues rather than retrieval errors (see Limitations).

### Ablations

`python -m ragbench.eval.sweep` changes one setting at a time and compares each value with `dense` on the same
questions. Full tables: [`results/ablations.md`](results/ablations.md) (commit `2a15b50`). This run predates the 9
label corrections applied afterwards, so its `dense` baseline (0.831) differs slightly from the table above (0.839).

| Setting changed | recall@5 | Δ recall@5 vs `dense` | Δ MRR vs `dense` |
|---|---|---|---|
| `dense` (baseline) | 0.831 | | |
| `dense`, recitals removed from the index | 0.916 | +0.085 [+0.054, +0.120] p<0.001 | +0.140 [+0.111, +0.171] p<0.001 |
| `dense`, chunks of 150 words (overlap 30) | 0.854 | +0.023 [-0.011, +0.059] p=0.207 | +0.016 [-0.019, +0.051] p=0.364 |
| `dense`, chunks of 400 words (overlap 80) | 0.853 | +0.023 [-0.010, +0.056] p=0.190 | +0.015 [-0.020, +0.050] p=0.400 |
| `dense`, `bge-small-en-v1.5` embeddings | 0.727 | -0.103 [-0.148, -0.061] p<0.001 | -0.085 [-0.127, -0.043] p<0.001 |
| `hybrid`, dense weight 0.3 | 0.714 | -0.117 [-0.171, -0.064] p<0.001 | -0.131 [-0.183, -0.080] p<0.001 |
| `hybrid`, dense weight 0.5 (plain RRF) | 0.777 | -0.054 [-0.100, -0.011] p=0.016 | -0.097 [-0.143, -0.053] p<0.001 |
| `hybrid`, dense weight 0.7 | 0.807 | -0.023 [-0.059, +0.011] p=0.189 | -0.068 [-0.106, -0.032] p<0.001 |
| `hybrid`, dense weight 0.9 | 0.845 | +0.015 [-0.007, +0.039] p=0.209 | -0.026 [-0.052, +0.000] p=0.053 |
| `hybrid`, `rrf_k` = 10 | 0.796 | -0.035 [-0.076, +0.006] p=0.096 | -0.090 [-0.135, -0.048] p<0.001 |
| `hybrid`, `n_candidates` = 10 | 0.807 | -0.023 [-0.063, +0.016] p=0.255 | -0.081 [-0.124, -0.040] p<0.001 |
| `hybrid`, `n_candidates` = 100 | 0.769 | -0.061 [-0.112, -0.012] p=0.014 | -0.093 [-0.141, -0.047] p<0.001 |

- **Removing the recitals is the only change that significantly improves on `dense`** (+8.5 points of recall@5,
  +14 points of MRR). It confirms the error analysis. Two caveats: the labels only point to articles and annexes,
  so this measure cannot credit a recital that would have answered the question; and the effect was found and
  measured on the same questions. The published index still contains the recitals; filtering or down-weighting
  them is the first next step.
- **The more weight dense gets in the fusion, the better.** At 0.9 the hybrid is on par with `dense` (not
  significantly different), at 0.3 it loses 12 points of recall. BM25 adds no measurable value here.
- **`rrf_k` and the candidate pool barely matter**: `rrf_k` = 30, 60 and 100 give identical scores, and a larger
  pool does not help the hybrid.
- **Chunk size is not the bottleneck**: 150- and 400-word chunks are both within noise of the 250-word default.
- **The embedding model matters most**: the small English model loses 10 points of recall against `bge-m3`,
  for a query latency of 23 ms instead of 65–79 ms.

### Generation

`python -m ragbench.eval.generation --config dense --k 5` sends all 256 questions through retrieval and the LLM.
From [`results/generation-latest.md`](results/generation-latest.md) (`qwen2.5:3b-instruct`, temperature 0, commit
`b02d1ec`; this run also predates the 9 label corrections, which concern 9 of the 256 questions):

| metric | n | value | what it measures |
|---|---|---|---|
| correct refusal rate | 20 | 0.950 [0.850, 1.000] | out-of-corpus questions refused (higher = better) |
| false refusal rate | 236 | 0.038 [0.017, 0.064] | in-corpus questions refused (lower = better) |
| false refusal rate, relevant article retrieved | 207 | 0.029 [0.010, 0.053] | same, restricted to questions where retrieval found a relevant article |
| answers with a citation | 228 | 0.697 [0.640, 0.759] | answers containing at least one `[n]` |
| citation validity | 159 | 0.993 [0.983, 1.000] | cited numbers that exist among the k sources |
| citation precision | 158 | 0.740 [0.676, 0.803] | cited sources that come from a relevant article |
| article mention | 227 | 0.568 [0.507, 0.634] | answers naming a relevant article number |

- **Refusals work**: 19 of the 20 out-of-corpus questions are refused, and only 9 of the 236 in-corpus questions
  are refused by mistake. With 20 out-of-corpus questions the interval on the refusal rate is wide.
- **Citations are the weak point of the small model.** Three answers in ten contain no `[n]` marker at all (the
  model sometimes writes the article name in brackets instead, as in the screenshot above). When it does cite,
  the numbers almost always exist (99%), and 74% of the cited passages come from a relevant article.
- These metrics check the form of the answer (refusal, citations, article named), not whether it is legally
  correct. The LLM-judged faithfulness metric is implemented (`--judge-model`) but has not been run: judging a
  3B model with itself would not be informative, and no larger judge fits on the laptop.
- Answers are capped at 1024 tokens (`LLM_MAX_TOKENS`): at temperature 0 the 3B model sometimes repeats the same
  sentence indefinitely.

## Limitations and next steps

- **Labels are mostly unverified.** Only 4 of the 236 in-corpus questions have been checked by hand (the count is
  printed in every report). The 201 questions added to reach this size were drafted with the help of an LLM; their
  labels are backed by verbatim quotes checked automatically, which proves that the labelled article contains the
  quote, not that no other article also answers the question.
  [`data/eval/label_suggestions.md`](data/eval/label_suggestions.md) lists the 9 corrections applied so far.
- **No held-out set.** Ablations are read on the same questions as the main benchmark, so the gain from removing
  the recitals is an optimistic estimate.
- **One reranker, on CPU.** Only the small English MS MARCO cross-encoder was benchmarked.
- **Generation is evaluated on form, with a 3B model**, and not yet with a judge or a larger model.
- **French**: a 35-question French set exists, but no French results are published.
- Latencies are per query on a MacBook Air M1 (8 GB) and only comparable with each other.

Next steps: filter or down-weight recitals at retrieval time; have the labels reviewed; run
`bge-reranker-v2-m3` on a GPU with the Colab notebook; evaluate generation with a larger hosted model and a
judge; put the demo online (the Hugging Face Space files are in [`deploy/space/`](deploy/space)).

Educational project, not legal advice. Consolidated versions, delegated acts and guidelines are not covered.

## Project structure

```
src/ragbench/
  config.py       settings (env variables, language)
  chunking.py     article-level chunking
  ingest.py       PDF/HTML/TXT reading -> chunks
  retrieval.py    BM25, dense, weighted RRF fusion, reranking
  generate.py     grounded prompt + LLM call
  pipeline.py     assembles retrieval configurations
  eval/
    run.py        retrieval benchmark (bootstrap CIs, paired tests)
    generation.py generation benchmark (refusals, citations, LLM judge)
    errors.py     qualitative error analysis
    sweep.py      ablations
    review.py     helper to check the labels by hand
app/              Streamlit UI (retrieval-only fallback)
tests/            unit tests (GitHub Actions CI)
data/eval/        annotated questions (EN and FR), label suggestions
data/processed/   the chunked corpus
notebooks/        Colab notebook for the large reranker on a GPU
deploy/           settings of the hosted demo (Streamlit Cloud), Hugging Face Space files
results/          benchmark outputs (JSON per question, Markdown reports)
```
