"""Evaluate the generated answers: refusals, citations, article mentions, faithfulness.

Usage:
    python -m ragbench.eval.generation --config dense --k 5
    python -m ragbench.eval.generation --config dense --k 5 --judge-model qwen2.5:7b-instruct

Every question goes through retrieval then generation. Out-of-corpus questions (no relevant
section) must be refused with the exact refusal sentence; in-corpus questions must be answered
with citations ``[n]`` pointing to the retrieved sources. Writes results/generation-<stamp>.json
(run metadata + one record per question, with the answer) and results/generation-latest.md.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from ..chunking import Chunk
from ..config import get_settings
from ..generate import LLM, build_context, build_messages, is_refusal, make_llm
from ..pipeline import CONFIGS, build_retriever
from .run import (
    DEFAULT_QUESTIONS,
    add_setting_overrides,
    apply_overrides,
    check_questions,
    load_corpus,
    load_questions,
    run_metadata,
)
from .stats import bootstrap_ci

CITATION_RE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")

# Versioned with the code: changing this prompt changes the meaning of the faithfulness score.
JUDGE_PROMPT_VERSION = "v1"
JUDGE_SYSTEM_PROMPT = """You are a strict evaluator of a legal question-answering system.
You receive numbered SOURCES and an ANSWER written from them.
1. Split the ANSWER into its factual claims (one short sentence each, at most 8 claims).
2. For each claim, decide whether the SOURCES explicitly support it. A claim that adds, changes
   or contradicts anything compared with the SOURCES is not supported. Use only the SOURCES,
   never your own knowledge of the law.
Reply with JSON only, in this exact format:
{"claims": [{"claim": "...", "supported": true}, {"claim": "...", "supported": false}]}"""


def cited_numbers(answer: str) -> list[int]:
    """Distinct source numbers cited as [n] (also [1, 3]), in order of first appearance."""
    out: list[int] = []
    for group in CITATION_RE.findall(answer):
        for n in re.split(r"[,;]", group):
            if int(n) not in out:
                out.append(int(n))
    return out


def citation_validity(cited: Sequence[int], n_sources: int) -> float | None:
    """Share of cited numbers that point to an existing source (None when nothing is cited)."""
    if not cited:
        return None
    return sum(1 <= n <= n_sources for n in cited) / len(cited)


def citation_precision(cited: Sequence[int], source_keys: Sequence[str], relevant: set[str]) -> float | None:
    """Share of the (valid) cited sources that come from a relevant section."""
    valid = [n for n in cited if 1 <= n <= len(source_keys)]
    if not valid:
        return None
    return sum(source_keys[n - 1] in relevant for n in valid) / len(valid)


def mentions_section(answer: str, relevant: set[str]) -> bool:
    """True when the answer names at least one relevant section ("Article 33", "Annex III")."""
    for key in relevant:
        kind, _, number = key.split("::", 1)[1].partition(" ")
        if number and re.search(rf"\b{re.escape(kind)}s?\s+{re.escape(number)}\b(?![\d])", answer, re.IGNORECASE):
            return True
    return False


def parse_judge_reply(reply: str) -> float | None:
    """Share of supported claims in the judge's JSON reply (None when it cannot be parsed)."""
    start, end = reply.find("{"), reply.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        claims = json.loads(reply[start : end + 1])["claims"]
        verdicts = [bool(c["supported"]) for c in claims]
    except (ValueError, KeyError, TypeError):
        return None
    return sum(verdicts) / len(verdicts) if verdicts else None


def judge_faithfulness(answer: str, sources: Sequence[Chunk], cited: Sequence[int], judge: LLM) -> float | None:
    """Ask the judge LLM whether each claim is supported by the cited sources.

    Falls back to all the retrieved sources when the answer cites none (or only invalid numbers):
    missing citations are already measured separately.
    """
    valid = [n for n in cited if 1 <= n <= len(sources)]
    shown = [sources[n - 1] for n in valid] or list(sources)
    user = f"SOURCES:\n{build_context(shown)}\n\nANSWER:\n{answer}"
    reply = judge([{"role": "system", "content": JUDGE_SYSTEM_PROMPT}, {"role": "user", "content": user}])
    return parse_judge_reply(reply)


def evaluate_question(
    q: dict, sources: Sequence[Chunk], answer: str, language: str = "en", judge: LLM | None = None
) -> dict:
    """Score one generated answer. Metrics that do not apply to the question are None."""
    keys = [c.section_key for c in sources]
    in_corpus = bool(q["relevant"])
    refused = is_refusal(answer, language)
    cited = cited_numbers(answer)
    answered = not refused
    return {
        "id": q["id"],
        "type": q.get("type"),
        "in_corpus": in_corpus,
        "retrieved": keys,
        "retrieval_hit": bool(set(keys) & q["relevant"]) if in_corpus else None,
        "answer": answer,
        "refused": float(refused),
        "cited": cited,
        "has_citation": float(bool(cited)) if answered else None,
        "citation_validity": citation_validity(cited, len(keys)) if answered else None,
        "citation_precision": citation_precision(cited, keys, q["relevant"]) if answered and in_corpus else None,
        "article_mention": float(mentions_section(answer, q["relevant"])) if answered and in_corpus else None,
        "faithfulness": judge_faithfulness(answer, sources, cited, judge) if answered and judge else None,
    }


def evaluate_generation(
    questions: Sequence[dict],
    retrieve: Callable[[str], list[Chunk]],
    llm: LLM,
    language: str = "en",
    judge: LLM | None = None,
    verbose: bool = False,
    done: dict[str, dict] | None = None,
    on_record: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Answer and score every question. ``done`` holds records of an interrupted run (by question id),
    which are reused as they are; ``on_record`` is called with each new record (checkpointing)."""
    records = []
    for i, q in enumerate(questions, start=1):
        if done and q["id"] in done:
            records.append(done[q["id"]])
            continue
        sources = retrieve(q["question"])
        t0 = time.perf_counter()
        answer = llm(build_messages(q["question"], sources, language))
        latency = time.perf_counter() - t0
        record = evaluate_question(q, sources, answer, language, judge)
        record["latency_s"] = latency
        records.append(record)
        if on_record:
            on_record(record)
        if verbose:
            status = "refused" if record["refused"] else f"cites {record['cited']}"
            print(f"[{i}/{len(questions)}] {q['id']}: {status} ({latency:.1f}s)", flush=True)
    return records


# (metric name, what it measures, filter on records, field averaged)
METRICS: list[tuple[str, str, Callable[[dict], bool], str]] = [
    (
        "correct refusal rate",
        "out-of-corpus questions refused (higher = better)",
        lambda r: not r["in_corpus"],
        "refused",
    ),
    ("false refusal rate", "in-corpus questions refused (lower = better)", lambda r: r["in_corpus"], "refused"),
    (
        "false refusal rate, relevant article retrieved",
        "same, restricted to questions where retrieval found a relevant article",
        lambda r: bool(r["retrieval_hit"]),
        "refused",
    ),
    ("answers with a citation", "answers containing at least one [n]", lambda r: True, "has_citation"),
    ("citation validity", "cited numbers that exist among the k sources", lambda r: True, "citation_validity"),
    ("citation precision", "cited sources that come from a relevant article", lambda r: True, "citation_precision"),
    ("article mention", "answers naming a relevant article number", lambda r: True, "article_mention"),
    ("faithfulness (LLM judge)", "claims supported by the cited sources", lambda r: True, "faithfulness"),
]


def summarize(records: Sequence[dict]) -> list[dict]:
    """Mean and bootstrap CI of every metric over the questions it applies to."""
    rows = []
    for name, description, keep, field in METRICS:
        values = [r[field] for r in records if keep(r) and r[field] is not None]
        if values:
            ci = bootstrap_ci(values)
            rows.append({"metric": name, "description": description, "n": len(values), "ci": str(ci), "mean": ci.mean})
    return rows


def render_report(records: Sequence[dict], meta: dict) -> str:
    n_in = sum(r["in_corpus"] for r in records)
    title = f"## Generation benchmark (config `{meta['config']}`, k={meta['k']}, LLM `{meta['llm_model']}`)"
    setup = (
        f"Setup: {n_in} in-corpus and {len(records) - n_in} out-of-corpus questions; embeddings "
        f"`{meta['embedding_model']}`; temperature {meta['llm_temperature']:g}, answers capped at "
        f"{meta.get('llm_max_tokens', 'unlimited')} tokens; "
        f"commit `{meta['git_commit']}`, {meta['date'][:10]}. Mean [95% bootstrap CI] over the n questions "
        "each metric applies to; citation metrics are computed on non-refused answers."
    )
    if meta.get("judge_model"):
        setup += f" Faithfulness judge: `{meta['judge_model']}` (prompt {meta['judge_prompt_version']})."
    lines = [title, "", setup, "", "| metric | n | value | what it measures |", "|---|---|---|---|"]
    lines += [f"| {r['metric']} | {r['n']} | {r['ci']} | {r['description']} |" for r in summarize(records)]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", type=Path, default=None, help="default: CHUNKS_PATH")
    ap.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    ap.add_argument("--config", default="dense", choices=CONFIGS)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--llm-model", default=None, help="default: LLM_MODEL")
    ap.add_argument("--judge-model", default=None, help="enable the LLM-judged faithfulness metric")
    ap.add_argument("--sample", type=int, default=None, help="evaluate a random subset of N questions (seed 0)")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--resume", action="store_true", help="reuse the answers of an interrupted run (checkpoint file)")
    ap.add_argument("--timeout", type=float, default=300.0, help="seconds allowed per LLM call")
    add_setting_overrides(ap)
    args = ap.parse_args()

    s = apply_overrides(get_settings(), args)
    rechunk = args.max_words is not None or args.overlap_words is not None
    chunks = load_corpus(s, args.chunks or s.chunks_path, rechunk)
    questions = load_questions(args.questions)
    check_questions(questions, chunks)  # warnings only: out-of-corpus questions are kept here
    if args.sample and args.sample < len(questions):
        questions = random.Random(0).sample(questions, args.sample)
    llm_model = args.llm_model or s.llm_model
    print(f"\n{len(questions)} questions, config={args.config}, k={args.k}, LLM={llm_model}\n")

    # Metadata first: the git commit must describe the code as it was when the run started.
    meta = run_metadata(
        s,
        args.k,
        questions,
        chunks,
        questions_file=str(args.questions),
        config=args.config,
        llm_model=llm_model,
        llm_base_url=s.llm_base_url,
        llm_temperature=s.llm_temperature,
        llm_max_tokens=s.llm_max_tokens,
        judge_model=args.judge_model,
        judge_prompt_version=JUDGE_PROMPT_VERSION if args.judge_model else None,
        sample=args.sample,
    )
    # Every answer is appended to a checkpoint file, so that a long local run can be interrupted and resumed.
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "generation-checkpoint.jsonl"
    done: dict[str, dict] = {}
    if args.resume and checkpoint.exists():
        saved = [json.loads(line) for line in checkpoint.read_text(encoding="utf-8").splitlines() if line.strip()]
        previous = saved[0].get("meta", {}) if saved else {}
        if {**previous, "date": None} != {**meta, "date": None}:
            print("WARNING the checkpoint was produced with another setup or commit: see its first line")
        done = {r["id"]: r for r in saved[1:]}
        print(f"Resuming: {len(done)} answer(s) reused from {checkpoint}")
    else:
        checkpoint.write_text(json.dumps({"meta": meta}, ensure_ascii=False) + "\n", encoding="utf-8")

    def save(record: dict) -> None:
        with checkpoint.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    retriever = build_retriever(args.config, chunks, s)
    records = evaluate_generation(
        questions,
        retrieve=lambda question: [chunks[i] for i, _ in retriever.search(question, args.k)],
        llm=make_llm(s, llm_model, timeout=args.timeout),
        language=s.language,
        judge=make_llm(s, args.judge_model, timeout=args.timeout) if args.judge_model else None,
        verbose=True,
        done=done,
        on_record=save,
    )
    report = render_report(records, meta)
    print("\n" + report)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    payload = {"meta": meta, "summary": summarize(records), "per_question": records}
    (args.out / f"generation-{stamp}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    (args.out / "generation-latest.md").write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
