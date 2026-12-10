import argparse
import json

from ragbench.chunking import Chunk
from ragbench.config import Settings
from ragbench.eval.run import (
    apply_overrides,
    check_questions,
    evaluate,
    load_run,
    missing_evidence,
    render_report,
    run_metadata,
    unknown_labels,
)

CHUNKS = [Chunk("c0", "gdpr", "Article 33", "text"), Chunk("c1", "ai_act", "Article 5", "text")]


def test_unknown_labels_flags_typos():
    qs = [{"id": "q1", "relevant": {"gdpr::Article 33"}}, {"id": "q2", "relevant": {"rgpd::Article 33"}}]
    assert unknown_labels(qs, {c.section_key for c in CHUNKS}) == {"q2": {"rgpd::Article 33"}}


def test_out_of_corpus_questions_are_skipped():
    qs = [
        {"id": "q1", "relevant": {"gdpr::Article 33"}, "verified": True},
        {"id": "o1", "relevant": set(), "type": "out_of_corpus", "verified": True},
    ]
    assert [q["id"] for q in check_questions(qs, CHUNKS)] == ["q1"]


def test_evidence_must_appear_in_a_labelled_section():
    text = "[gdpr — Article 33]\nnot later than 72\nhours after having become aware"
    chunks = [Chunk("c0", "gdpr", "Article 33", text)]
    qs = [
        {"id": "ok", "relevant": {"gdpr::Article 33"}, "evidence": ["Not later than 72 hours"]},
        {"id": "bad", "relevant": {"gdpr::Article 33"}, "evidence": ["one month"]},
        {"id": "none", "relevant": {"gdpr::Article 33"}},
    ]
    assert missing_evidence(qs, chunks) == {"bad": ["one month"]}


def test_report_and_result_file_round_trip(tmp_path):
    qs = [{"id": "q1", "question": "data breach notification", "relevant": {"gdpr::Article 33"}, "verified": True}]
    s = Settings()
    results = {"bm25": evaluate("bm25", CHUNKS, qs, 5, s)}
    meta = run_metadata(s, 5, qs, CHUNKS, configs=["bm25"])
    assert meta["n_verified"] == 1 and meta["embedding_model"] == s.embedding_model
    assert "Labels checked by hand: 1 of 1" in render_report(results, meta)

    new, old = tmp_path / "new.json", tmp_path / "old.json"
    new.write_text(json.dumps({"meta": meta, "results": results}))
    old.write_text(json.dumps(results))
    assert load_run(new) == (meta, results)
    assert load_run(old) == ({}, results)


def test_cli_overrides_replace_settings():
    args = argparse.Namespace(rrf_k=10, dense_weight=0.7, max_words=None)
    s = apply_overrides(Settings(), args)
    assert (s.rrf_k, s.dense_weight, s.max_words) == (10, 0.7, Settings().max_words)
