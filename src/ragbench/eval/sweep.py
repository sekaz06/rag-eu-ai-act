"""Ablations: sweep one setting at a time and compare every value with plain dense retrieval.

Usage:
    python -m ragbench.eval.sweep --params rrf_k dense_weight n_candidates
    python -m ragbench.eval.sweep --params chunking embedding_model recitals

For each parameter, one table of metrics (bootstrap CIs) and one table of paired comparisons
against the `dense` baseline run with the current settings. Writes results/ablations.md and
results/ablations-<stamp>.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import time
from pathlib import Path

from ..config import get_settings
from .run import (
    DEFAULT_QUESTIONS,
    add_setting_overrides,
    apply_overrides,
    check_questions,
    describe_setup,
    evaluate,
    load_corpus,
    load_questions,
    render_tables,
    run_metadata,
)

# parameter -> (configuration it is swept on, values). Chunking values are "max_words/overlap".
GRIDS: dict[str, tuple[str, list]] = {
    "rrf_k": ("hybrid", [10, 30, 60, 100]),
    "dense_weight": ("hybrid", [0.3, 0.5, 0.7, 0.9]),
    "n_candidates": ("hybrid", [10, 20, 50, 100]),
    "chunking": ("dense", ["150/30", "250/50", "400/80"]),
    "embedding_model": ("dense", ["BAAI/bge-small-en-v1.5", "BAAI/bge-m3"]),
    # "drop" removes the recitals (preamble chunks) from the index: only articles and annexes remain.
    "recitals": ("dense", ["drop"]),
}
BASELINE = "dense (baseline)"


def release_components(cache: dict, keep_corpus: int, keep_model: str) -> None:
    """Drop cached retrievers built for another corpus or embedding model, to bound memory use."""
    for key in list(cache):
        other_corpus = key[0] in ("bm25", "dense") and key[1] != keep_corpus
        other_model = key[0] == "dense" and key[2] != keep_model
        if other_corpus or other_model:
            del cache[key]
    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except ImportError:
        pass


def settings_for(base, param: str, value):
    """Settings with one parameter changed."""
    if param == "recitals":
        return base
    if param == "chunking":
        max_words, overlap = (int(x) for x in str(value).split("/"))
        return dataclasses.replace(base, max_words=max_words, overlap_words=overlap)
    return dataclasses.replace(base, **{param: value})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", nargs="+", default=["rrf_k", "dense_weight", "n_candidates"], choices=GRIDS)
    ap.add_argument("--chunks", type=Path, default=None, help="default: CHUNKS_PATH")
    ap.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("results"))
    add_setting_overrides(ap)
    args = ap.parse_args()

    base = apply_overrides(get_settings(), args)
    base_chunks = load_corpus(base, args.chunks or base.chunks_path, rechunk=False)
    questions = check_questions(load_questions(args.questions), base_chunks)
    meta = run_metadata(base, args.k, questions, base_chunks, questions_file=str(args.questions), params=args.params)

    cache: dict = {}
    baseline = evaluate("dense", base_chunks, questions, args.k, base, cache)

    sections, payload = [], {"meta": meta, "baseline": baseline, "sweeps": {}}
    for param in args.params:
        config, values = GRIDS[param]
        results = {BASELINE: baseline}
        for value in values:
            s = settings_for(base, param, value)
            chunks = base_chunks
            if param == "chunking":
                chunks = load_corpus(s, base.chunks_path, rechunk=True)
            elif param == "recitals" and value == "drop":
                chunks = [c for c in base_chunks if c.section != "preambule"]
            print(f"{param} = {value} ({config}, {len(chunks)} chunks)", flush=True)
            results[f"{config}, {param} = {value}"] = evaluate(config, chunks, questions, args.k, s, cache)
            # One model per corpus would not fit in memory on a laptop; freed before `chunks` is rebound.
            release_components(cache, id(base_chunks), base.embedding_model)
        tables = render_tables(results).replace("\n### Paired", "\n#### Paired")
        sections.append(f"### `{param}` (swept on `{config}`)\n\n{tables}")
        payload["sweeps"][param] = {"config": config, "results": results}

    title = f"## Ablations (n={len(questions)}, k={args.k}, 95% bootstrap CI, paired comparisons vs `dense`)"
    note = "Each sweep changes a single setting; everything else is the setup above."
    report = "\n\n".join([title, describe_setup(meta, ["hybrid"]) + "\n\n" + note, *sections])
    print("\n" + report)

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (args.out / f"ablations-{stamp}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    (args.out / "ablations.md").write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
