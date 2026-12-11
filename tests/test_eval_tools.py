import dataclasses

from ragbench.chunking import Chunk
from ragbench.config import Settings
from ragbench.eval.errors import classify_miss, render_analysis
from ragbench.eval.review import excerpt, render_item, review_item
from ragbench.eval.sweep import settings_for
from ragbench.retrieval import BM25Retriever

CHUNKS = [
    Chunk("c0", "gdpr", "Article 33", "[gdpr — Article 33]\nNotification of a personal data breach to the authority"),
    Chunk("c1", "gdpr", "Article 34", "[gdpr — Article 34]\nCommunication of a data breach to the data subject"),
    Chunk("c2", "ai_act", "Article 5", "[ai_act — Article 5]\nProhibited artificial intelligence practices"),
]


def test_classify_miss_categories():
    relevant = {"gdpr::Article 33"}
    assert classify_miss(["ai_act::Article 5"], relevant) == "wrong document"
    assert classify_miss(["gdpr::preambule", "gdpr::Article 33"], relevant) == "recital instead of article"
    assert classify_miss(["gdpr::Article 34"], relevant) == "neighbouring article"
    assert classify_miss(["gdpr::Article 83"], relevant) == "other article"
    assert classify_miss(["ai_act::Annex III"], {"ai_act::Article 6"}) == "annex"
    assert classify_miss([], relevant) == "nothing retrieved"


def test_error_analysis_report():
    questions = {
        "q1": {"id": "q1", "question": "breach?", "relevant": {"gdpr::Article 33"}, "type": "factual"},
        "q2": {"id": "q2", "question": "banned AI?", "relevant": {"ai_act::Article 5"}, "type": "paraphrase"},
    }
    hit = {"id": "q2", "retrieved": ["ai_act::Article 5"], "hit@5": 1.0}
    results = {
        "dense": {"per_question": [{"id": "q1", "retrieved": ["gdpr::preambule"], "hit@5": 0.0}, hit]},
        "bm25": {"per_question": [{"id": "q1", "retrieved": ["gdpr::Article 34"], "hit@5": 0.0}, hit]},
    }
    report = render_analysis(results, questions)
    assert "| dense | 1 (50.0%) | 1 | 0 |" in report
    assert "missed by all 2 configurations (1)" in report
    assert "**q1** (factual) breach?" in report
    assert "| dense | 1/1 (100%) | 0/1 (0%) |" in report


def test_excerpt_drops_location_prefix_and_truncates():
    assert excerpt("[gdpr — Article 33]\none two three four", n_words=3) == "one two three …"


def test_review_flags_unlabelled_sections():
    q = {"id": "q1", "question": "personal data breach", "relevant": {"gdpr::Article 33"}, "type": "factual"}
    item = review_item(q, CHUNKS, BM25Retriever(CHUNKS), n=2)
    assert [key for key, _ in item["labelled"]] == ["gdpr::Article 33"]
    assert [key for _, key, _ in item["unlabelled"]] == ["gdpr::Article 34"]
    text = render_item(item, n=2)
    assert "`gdpr::Article 34`" in text and "forgotten relevant article" in text


def test_review_warns_when_no_label_is_retrieved():
    q = {"id": "q1", "question": "prohibited practices", "relevant": {"gdpr::Article 33"}, "type": "factual"}
    assert "check the label" in render_item(review_item(q, CHUNKS, BM25Retriever(CHUNKS), n=1), n=1)


def test_sweep_settings():
    base = Settings()
    s = settings_for(base, "chunking", "150/30")
    assert (s.max_words, s.overlap_words) == (150, 30)
    assert settings_for(base, "rrf_k", 10) == dataclasses.replace(base, rrf_k=10)


def test_release_components_keeps_only_the_base_corpus_and_model():
    from ragbench.eval.sweep import release_components

    cache = {
        ("bm25", 1, "en"): "a",
        ("dense", 1, "m"): "b",
        ("dense", 2, "m"): "c",
        ("dense", 1, "other"): "d",
        ("bm25", 2, "en"): "e",
        ("cross_encoder", "r"): "f",
    }
    release_components(cache, keep_corpus=1, keep_model="m")
    assert set(cache) == {("bm25", 1, "en"), ("dense", 1, "m"), ("cross_encoder", "r")}
