"""Help a human check the relevance labels of the test set.

Usage:
    python -m ragbench.eval.review                      # every unverified question, to the terminal
    python -m ragbench.eval.review --ids a02 g06        # only these questions
    python -m ragbench.eval.review --out review.md      # write a Markdown file instead

For each question: the labelled articles with an excerpt of their text, the evidence quotes if
any, and the first sections returned by the retriever that are NOT in the labels (candidates
for a relevant article that was forgotten). This script never edits the question file:
"verified" is only set to true by hand, after a human has read the articles.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from ..chunking import Chunk, load_chunks
from ..config import get_settings
from ..pipeline import CONFIGS, build_retriever
from ..retrieval import Retriever
from .run import DEFAULT_QUESTIONS, add_setting_overrides, apply_overrides, load_questions


def excerpt(text: str, n_words: int = 60) -> str:
    """First words of a chunk, without its "[doc — section]" location prefix."""
    body = text.split("\n", 1)[1] if text.startswith("[") and "\n" in text else text
    words = body.split()
    return " ".join(words[:n_words]) + (" …" if len(words) > n_words else "")


def top_sections(retriever: Retriever, chunks: Sequence[Chunk], question: str, n: int = 3) -> list[Chunk]:
    """Best chunk of each of the first ``n`` distinct sections returned by the retriever."""
    seen: dict[str, Chunk] = {}
    for i, _ in retriever.search(question, 4 * n):
        seen.setdefault(chunks[i].section_key, chunks[i])
        if len(seen) == n:
            break
    return list(seen.values())


def review_item(q: dict, chunks: Sequence[Chunk], retriever: Retriever, n: int = 3) -> dict:
    first_chunk: dict[str, Chunk] = {}
    for c in chunks:
        first_chunk.setdefault(c.section_key, c)
    top = top_sections(retriever, chunks, q["question"], n)
    return {
        "question": q,
        "labelled": [
            (key, excerpt(first_chunk[key].text) if key in first_chunk else None) for key in sorted(q["relevant"])
        ],
        "labels_in_top": [key for key in sorted(q["relevant"]) if key in {c.section_key for c in top}],
        "unlabelled": [
            (rank, c.section_key, excerpt(c.text))
            for rank, c in enumerate(top, start=1)
            if c.section_key not in q["relevant"]
        ],
    }


def render_item(item: dict, n: int = 3) -> str:
    q = item["question"]
    lines = [f"### {q['id']} ({q.get('type', '?')}) — {q['question']}", "", "Labelled:"]
    for key, text in item["labelled"]:
        lines.append(f"- `{key}` — {text}" if text else f"- `{key}` — **NOT FOUND IN THE CORPUS**")
    for quote in q.get("evidence", []):
        lines.append(f'- evidence: "{quote}"')
    lines.append("")
    if not item["labels_in_top"]:
        lines.append(f"**No labelled article in the top {n} sections: check the label.**")
    if item["unlabelled"]:
        lines.append(f"In the top {n} sections but not labelled (forgotten relevant article?):")
        lines += [f"- rank {rank}: `{key}` — {text}" for rank, key, text in item["unlabelled"]]
    else:
        lines.append(f"The top {n} sections are all labelled.")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", type=Path, default=None, help="default: CHUNKS_PATH")
    ap.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    ap.add_argument("--config", default="dense", choices=CONFIGS)
    ap.add_argument("--top", type=int, default=3, help="number of retrieved sections to show")
    ap.add_argument("--ids", nargs="+", help="only review these question ids")
    ap.add_argument("--all", action="store_true", help="also show the questions already verified")
    ap.add_argument("--out", type=Path, help="write the review to a Markdown file")
    add_setting_overrides(ap)
    args = ap.parse_args()

    s = apply_overrides(get_settings(), args)
    chunks = load_chunks(args.chunks or s.chunks_path)
    questions = [q for q in load_questions(args.questions) if q["relevant"]]
    if args.ids:
        questions = [q for q in questions if q["id"] in set(args.ids)]
    elif not args.all:
        questions = [q for q in questions if not q.get("verified", False)]

    retriever = build_retriever(args.config, chunks, s)
    blocks = [render_item(review_item(q, chunks, retriever, args.top), args.top) for q in questions]
    text = f"# Label review — {len(blocks)} question(s), retriever `{args.config}`\n\n" + "\n".join(blocks)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(f"Wrote {len(blocks)} question(s) to {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
