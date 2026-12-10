"""Qualitative error analysis of a retrieval benchmark.

Usage:
    python -m ragbench.eval.errors results/retrieval-<stamp>.json

Lists the questions missed by each configuration (hit@k = 0) and by all of them, classifies
every miss by what was ranked first instead of the expected article, and crosses the error
categories with the question types. Writes results/error_analysis.md.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

from .run import DEFAULT_QUESTIONS, load_questions, load_run

CATEGORIES = ("recital instead of article", "neighbouring article", "other article", "annex", "wrong document")
NEIGHBOUR_DISTANCE = 3  # articles at most this far apart usually belong to the same chapter or section


def _parts(key: str) -> tuple[str, str]:
    doc, _, section = key.partition("::")
    return doc, section


def _article_number(section: str) -> int | None:
    m = re.fullmatch(r"Article (\d+)", section)
    return int(m.group(1)) if m else None


def classify_miss(retrieved: list[str], relevant: set[str]) -> str:
    """Name what the retriever ranked first instead of a relevant section."""
    if not retrieved:
        return "nothing retrieved"
    doc, section = _parts(retrieved[0])
    relevant_docs = {_parts(key)[0] for key in relevant}
    if doc not in relevant_docs:
        return "wrong document"
    if section == "preambule":
        return "recital instead of article"
    if section.startswith("Annex"):
        return "annex"
    number = _article_number(section)
    expected = [_article_number(_parts(key)[1]) for key in relevant if _parts(key)[0] == doc]
    if number is not None and any(e is not None and abs(e - number) <= NEIGHBOUR_DISTANCE for e in expected):
        return "neighbouring article"
    return "other article"


def find_misses(result: dict, questions: dict[str, dict], hit_metric: str) -> list[dict]:
    misses = []
    for row in result["per_question"]:
        if row[hit_metric] == 0:
            q = questions[row["id"]]
            category = classify_miss(row["retrieved"], q["relevant"])
            misses.append({"id": row["id"], "retrieved": row["retrieved"], "category": category, "question": q})
    return misses


def _table(header: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    return lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def render_analysis(results: dict[str, dict], questions: dict[str, dict], source: str = "") -> str:
    configs = list(results)
    first = results[configs[0]]["per_question"]
    hit_metric = next(m for m in first[0] if m.startswith("hit@"))
    k = hit_metric.split("@")[1]
    n = len(first)
    misses = {c: find_misses(results[c], questions, hit_metric) for c in configs}
    seen = {m["category"] for ms in misses.values() for m in ms}
    categories = [c for c in (*CATEGORIES, "nothing retrieved") if c in seen]

    lines = [f"## Retrieval error analysis (n={n}, miss = no relevant article in the top {k})", ""]
    if source:
        lines += [f"Source: `{source}`. A miss is classified by the section ranked first.", ""]

    lines += ["### Misses per configuration, by error category", ""]
    rows = []
    for c in configs:
        counts = Counter(m["category"] for m in misses[c])
        rows.append([c, f"{len(misses[c])} ({len(misses[c]) / n:.1%})", *[counts.get(cat, 0) for cat in categories]])
    lines += _table(["config", "misses", *categories], rows)

    types = sorted({q.get("type", "?") for q in (questions[r["id"]] for r in first)})
    n_by_type = Counter(questions[r["id"]].get("type", "?") for r in first)
    lines += ["", "### Miss rate by question type", ""]
    rows = []
    for c in configs:
        counts = Counter(m["question"].get("type", "?") for m in misses[c])
        rows.append([c, *[f"{counts.get(t, 0)}/{n_by_type[t]} ({counts.get(t, 0) / n_by_type[t]:.0%})" for t in types]])
    lines += _table(["config", *types], rows)

    base = configs[0]
    lines += ["", f"### Error category by question type (`{base}`)", ""]
    cross = Counter((m["category"], m["question"].get("type", "?")) for m in misses[base])
    rows = [[cat, *[cross.get((cat, t), 0) for t in types]] for cat in categories]
    rows = [row for row in rows if any(row[1:])]
    lines += _table(["category", *types], rows) if rows else ["No miss."]

    lines += ["", "### Share of recital (preamble) chunks among all retrieved chunks", ""]
    rows = []
    for c in configs:
        keys = [key for r in results[c]["per_question"] for key in r["retrieved"]]
        rows.append([c, f"{sum(key.endswith('::preambule') for key in keys) / max(len(keys), 1):.1%}"])
    lines += _table(["config", "recital chunks"], rows)

    missed_by_all = set.intersection(*[{m["id"] for m in ms} for ms in misses.values()])
    lines += ["", f"### Questions missed by all {len(configs)} configurations ({len(missed_by_all)})", ""]
    for m in misses[base]:
        if m["id"] in missed_by_all:
            q = m["question"]
            lines.append(f"- **{q['id']}** ({q.get('type', '?')}) {q['question']}")
            lines.append(f"  - expected: {', '.join(f'`{key}`' for key in sorted(q['relevant']))}")
            lines.append(f"  - `{base}` returned: {', '.join(f'`{key}`' for key in m['retrieved'])} → {m['category']}")

    lines += ["", "### Misses per configuration", ""]
    for c in configs:
        ids = ", ".join(f"{m['id']}" for m in misses[c]) or "none"
        lines.append(f"- `{c}` ({len(misses[c])}): {ids}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, help="a results/retrieval-<stamp>.json file")
    ap.add_argument("--questions", type=Path, default=None, help="default: the file recorded in the results")
    ap.add_argument("--out", type=Path, default=Path("results/error_analysis.md"))
    args = ap.parse_args()

    meta, results = load_run(args.results)
    questions_path = args.questions or Path(meta.get("questions_file", DEFAULT_QUESTIONS))
    questions = {q["id"]: q for q in load_questions(questions_path)}
    report = render_analysis(results, questions, source=args.results.name)
    print(report)
    args.out.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
