"""Run the retrieval benchmark over several configurations.

Usage:
    python -m ragbench.eval.run --configs dense bm25 hybrid hybrid_rerank dense_rerank --k 5

Writes a JSON with the run metadata and per-question scores, and a Markdown summary in results/.
The first configuration is the baseline for paired comparisons.

Every setting can be overridden for ablations, e.g. ``--rrf-k 10 --dense-weight 0.7`` or
``--max-words 150 --overlap 30`` (re-chunks the raw documents on the fly).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path

from ..chunking import Chunk, load_chunks
from ..config import Settings, get_settings
from ..pipeline import CONFIGS, build_retriever
from .metrics import all_metrics
from .stats import bootstrap_ci, paired_bootstrap

DEFAULT_QUESTIONS = Path("data/eval/questions.jsonl")


def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        qs = [json.loads(line) for line in f if line.strip()]
    for q in qs:
        q["relevant"] = set(q["relevant"])
    return qs


def unknown_labels(questions: list[dict], known_keys: set[str]) -> dict[str, set[str]]:
    """Labels that match no chunk: typos, wrong file names, or articles the chunker failed to detect."""
    return {q["id"]: q["relevant"] - known_keys for q in questions if q["relevant"] - known_keys}


def _normalize(text: str) -> str:
    """Lower-case, unify quotes and collapse whitespace, so quotes survive PDF line breaks."""
    text = text.lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip()


def missing_evidence(questions: list[dict], chunks: Sequence[Chunk]) -> dict[str, list[str]]:
    """Evidence quotes that appear in none of the labelled sections.

    ``evidence`` is an optional list of short verbatim quotes from the legal text that justify
    the label. A quote that cannot be found points to a wrong label or a mistyped quote.
    """
    texts: dict[str, list[str]] = {}
    for c in chunks:
        texts.setdefault(c.section_key, []).append(_normalize(c.text))
    out: dict[str, list[str]] = {}
    for q in questions:
        pool = [t for key in q["relevant"] for t in texts.get(key, [])]
        missing = [e for e in q.get("evidence", []) if not any(_normalize(e) in t for t in pool)]
        if missing:
            out[q["id"]] = missing
    return out


def check_questions(questions: list[dict], chunks: Sequence[Chunk]) -> list[dict]:
    """Print sanity warnings and return the questions usable for retrieval metrics."""
    known = {c.section_key for c in chunks}
    for qid, missing in unknown_labels(questions, known).items():
        print(f"WARNING {qid}: label(s) not found in the corpus: {sorted(missing)}")
    for qid, quotes in missing_evidence(questions, chunks).items():
        print(f"WARNING {qid}: evidence not found in the labelled section(s): {quotes}")

    ids = [q["id"] for q in questions]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        print(f"WARNING duplicated question id(s): {duplicates}")

    for q in questions:
        if (q.get("type") == "out_of_corpus") != (not q["relevant"]):
            print(f'WARNING {q["id"]}: "out_of_corpus" type and empty "relevant" must go together')

    unverified = [q["id"] for q in questions if not q.get("verified", False)]
    if unverified:
        print(f'WARNING {len(unverified)} question(s) not yet checked by hand ("verified": false)')

    # Out-of-corpus questions have no relevant section: they test refusals at generation time,
    # and would wrongly score 0 on every retrieval metric.
    usable = [q for q in questions if q["relevant"]]
    if len(usable) < len(questions):
        print(f"Skipping {len(questions) - len(usable)} out-of-corpus question(s) for retrieval metrics")
    return usable


def add_setting_overrides(ap: argparse.ArgumentParser) -> None:
    """CLI options that override the environment-based settings (used for ablations)."""
    g = ap.add_argument_group("setting overrides (default: environment variables, see config.py)")
    g.add_argument("--embedding-model")
    g.add_argument("--reranker-model")
    g.add_argument("--n-candidates", type=int)
    g.add_argument("--rrf-k", type=int)
    g.add_argument("--dense-weight", type=float, help="weight of dense in the hybrid fusion (BM25: 1 - w)")
    g.add_argument("--max-words", type=int, help="re-chunk the raw documents with this window size")
    g.add_argument("--overlap", type=int, dest="overlap_words", help="re-chunk with this overlap")


def apply_overrides(s: Settings, args: argparse.Namespace) -> Settings:
    names = ("embedding_model", "reranker_model", "n_candidates", "rrf_k", "dense_weight", "max_words", "overlap_words")
    changes = {n: getattr(args, n) for n in names if getattr(args, n, None) is not None}
    return dataclasses.replace(s, **changes)


def load_corpus(s: Settings, chunks_path: Path, rechunk: bool) -> list[Chunk]:
    """Load the ingested chunks, or re-chunk the raw documents when the chunking is overridden."""
    if not rechunk:
        return load_chunks(chunks_path)
    from ..ingest import chunk_documents, load_documents

    return chunk_documents(load_documents(s.raw_dir), s.max_words, s.overlap_words)


def git_commit() -> str | None:
    """Short hash of the current commit, with a ``-dirty`` suffix for uncommitted changes."""
    try:
        run = lambda *cmd: subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
        commit = run("git", "rev-parse", "--short", "HEAD")
        return commit + ("-dirty" if run("git", "status", "--porcelain", "--untracked-files=no") else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def run_metadata(s: Settings, k: int, questions: list[dict], chunks: Sequence[Chunk], **extra) -> dict:
    """Everything needed to know how a result file was produced."""
    return {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_commit": git_commit(),
        "k": k,
        "n_questions": len(questions),
        "n_verified": sum(bool(q.get("verified", False)) for q in questions),
        "n_chunks": len(chunks),
        "language": s.language,
        "max_words": s.max_words,
        "overlap_words": s.overlap_words,
        "embedding_model": s.embedding_model,
        "reranker_model": s.reranker_model,
        "n_candidates": s.n_candidates,
        "rrf_k": s.rrf_k,
        "dense_weight": s.dense_weight,
        **extra,
    }


def describe_setup(meta: dict, configs: Sequence[str]) -> str:
    """One-paragraph description of a run, printed under the title of every report."""
    parts = [f"{meta['n_chunks']} chunks ({meta['max_words']}-word windows, overlap {meta['overlap_words']})"]
    if any(c != "bm25" for c in configs):
        parts.append(f"embeddings `{meta['embedding_model']}`")
    if any(c.endswith("_rerank") for c in configs):
        parts.append(f"reranker `{meta['reranker_model']}`")
    if any(c.startswith("hybrid") or c.endswith("_rerank") for c in configs):
        parts.append(f"`n_candidates` = {meta['n_candidates']}")
    if any(c.startswith("hybrid") for c in configs):
        parts.append(f"`rrf_k` = {meta['rrf_k']}, dense weight = {meta['dense_weight']:g}")
    parts.append(f"commit `{meta['git_commit']}`, {meta['date'][:10]}")
    labels = f"Labels checked by hand: {meta['n_verified']} of {meta['n_questions']} questions."
    return "Setup: " + "; ".join(parts) + ".\n\n" + labels


def evaluate(config: str, chunks, questions, k: int, settings, cache: dict | None = None) -> dict:
    retriever = build_retriever(config, chunks, settings, cache)
    per_question, latencies = [], []
    for q in questions:
        t0 = time.perf_counter()
        hits = retriever.search(q["question"], k)
        latencies.append(time.perf_counter() - t0)
        keys = [chunks[i].section_key for i, _ in hits]
        per_question.append({"id": q["id"], "retrieved": keys, **all_metrics(keys, q["relevant"], k)})
    return {"per_question": per_question, "latency_s": sum(latencies) / len(latencies)}


def metric_names(result: dict) -> list[str]:
    return [m for m in result["per_question"][0] if m not in ("id", "retrieved")]


def scores(result: dict, metric: str) -> list[float]:
    return [q[metric] for q in result["per_question"]]


def format_paired(base: dict, other: dict, metric: str) -> str:
    """Paired bootstrap of ``other`` against ``base`` as "diff [low, high] p"."""
    pr = paired_bootstrap(scores(base, metric), scores(other, metric))
    p = "p<0.001" if pr.p_value < 0.001 else f"p={pr.p_value:.3f}"
    return f"{pr.diff.mean:+.3f} [{pr.diff.low:+.3f}, {pr.diff.high:+.3f}] {p}"


def format_latency(seconds: float) -> str:
    ms = 1000 * seconds
    return "<1" if ms < 1 else f"{ms:.0f}"


def render_tables(results: dict[str, dict]) -> str:
    """Metrics table (bootstrap CIs), then paired comparisons against the first configuration."""
    configs = list(results)
    names = metric_names(results[configs[0]])
    lines = ["| config | " + " | ".join(names) + " | latency (ms) |", "|---" * (len(names) + 2) + "|"]
    for c, r in results.items():
        cells = [str(bootstrap_ci(scores(r, m))) for m in names]
        lines.append(f"| {c} | " + " | ".join(cells) + f" | {format_latency(r['latency_s'])} |")

    base = configs[0]
    if len(configs) > 1:
        lines.append(f"\n### Paired comparisons vs `{base}` (difference, 95% CI, p-value)\n")
        lines.append("| config | " + " | ".join(names) + " |")
        lines.append("|---" * (len(names) + 1) + "|")
        for c in configs[1:]:
            cells = [format_paired(results[base], results[c], m) for m in names]
            lines.append(f"| {c} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_report(results: dict[str, dict], meta: dict) -> str:
    title = f"## Retrieval benchmark (n={meta['n_questions']}, k={meta['k']}, 95% bootstrap CI)"
    return "\n\n".join([title, describe_setup(meta, list(results)), render_tables(results)])


def load_run(path: Path) -> tuple[dict, dict[str, dict]]:
    """Read a retrieval result file as (metadata, results per config).

    Files written before the metadata was recorded hold the results at the top level.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "results" in data and "meta" in data:
        return data["meta"], data["results"]
    return {}, data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", type=Path, default=None, help="default: CHUNKS_PATH")
    ap.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    ap.add_argument("--configs", nargs="+", default=["bm25"], choices=CONFIGS)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("results"))
    add_setting_overrides(ap)
    args = ap.parse_args()

    s = apply_overrides(get_settings(), args)
    rechunk = args.max_words is not None or args.overlap_words is not None
    chunks = load_corpus(s, args.chunks or s.chunks_path, rechunk)
    questions = check_questions(load_questions(args.questions), chunks)
    print(f"{len(chunks)} chunks, {len(questions)} questions, k={args.k}\n")

    # Metadata first: the git commit must describe the code as it was when the run started.
    meta = run_metadata(s, args.k, questions, chunks, questions_file=str(args.questions), configs=args.configs)
    cache: dict = {}
    results = {c: evaluate(c, chunks, questions, args.k, s, cache) for c in args.configs}

    report = render_report(results, meta)
    print(report)

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    payload = {"meta": meta, "results": results}
    (args.out / f"retrieval-{stamp}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    (args.out / "latest.md").write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
