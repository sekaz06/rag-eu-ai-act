from ragbench.chunking import Chunk
from ragbench.eval.generation import (
    citation_precision,
    citation_validity,
    cited_numbers,
    evaluate_generation,
    mentions_section,
    parse_judge_reply,
    render_report,
    summarize,
)
from ragbench.generate import REFUSAL, is_refusal

SOURCES = [
    Chunk("c0", "gdpr", "Article 33", "notify the breach within 72 hours"),
    Chunk("c1", "gdpr", "Article 34", "communicate the breach to the data subject"),
]
QUESTIONS = [
    {"id": "in1", "question": "breach deadline?", "relevant": {"gdpr::Article 33"}, "type": "factual"},
    {"id": "in2", "question": "erasure?", "relevant": {"gdpr::Article 17"}, "type": "factual"},
    {"id": "out1", "question": "corporate tax rate?", "relevant": set(), "type": "out_of_corpus"},
]


class FakeLLM:
    """Stands in for the OpenAI-compatible client: canned answers, no network."""

    def __init__(self, answers: dict[str, str]):
        self.answers = answers
        self.calls: list[list[dict]] = []

    def __call__(self, messages: list[dict]) -> str:
        self.calls.append(messages)
        return next(a for question, a in self.answers.items() if question in messages[-1]["content"])


def test_cited_numbers_handles_groups_and_duplicates():
    assert cited_numbers("A [2]. B [1, 3] and again [2][7].") == [2, 1, 3, 7]
    assert cited_numbers("See Article 5(1) and [note]") == []


def test_citation_validity_and_precision():
    assert citation_validity([1, 2, 9], n_sources=5) == 2 / 3
    assert citation_validity([], n_sources=5) is None
    keys = ["gdpr::Article 33", "gdpr::Article 34"]
    assert citation_precision([1, 2, 9], keys, {"gdpr::Article 33"}) == 0.5
    assert citation_precision([9], keys, {"gdpr::Article 33"}) is None


def test_mentions_section_needs_the_exact_number():
    relevant = {"gdpr::Article 3", "ai_act::Annex III"}
    assert mentions_section("This follows from Article 3(2) of the GDPR.", relevant)
    assert mentions_section("Listed in annex III.", relevant)
    assert not mentions_section("See Article 33 and Annex II.", relevant)


def test_is_refusal_ignores_case_and_final_period():
    assert is_refusal(REFUSAL["en"])
    assert is_refusal("Sorry. i cannot find this information in the provided sources")
    assert is_refusal(REFUSAL["fr"], "fr")
    assert not is_refusal("The deadline is 72 hours [1].")


def test_parse_judge_reply():
    reply = 'Here you go: {"claims": [{"claim": "a", "supported": true}, {"claim": "b", "supported": false}]}'
    assert parse_judge_reply(reply) == 0.5
    assert parse_judge_reply("not json") is None
    assert parse_judge_reply('{"claims": []}') is None


def test_evaluate_generation_with_fake_llm():
    llm = FakeLLM(
        {
            "breach deadline?": "Under Article 33, the controller notifies within 72 hours [1][2].",
            "erasure?": REFUSAL["en"],
            "corporate tax rate?": REFUSAL["en"],
        }
    )
    judge = FakeLLM({"ANSWER": '{"claims": [{"claim": "72 hours", "supported": true}]}'})
    records = evaluate_generation(QUESTIONS, retrieve=lambda q: SOURCES, llm=llm, judge=judge)
    by_id = {r["id"]: r for r in records}

    assert by_id["in1"]["refused"] == 0.0
    assert by_id["in1"]["citation_validity"] == 1.0
    assert by_id["in1"]["citation_precision"] == 0.5
    assert by_id["in1"]["article_mention"] == 1.0
    assert by_id["in1"]["faithfulness"] == 1.0
    # A refusal has no citation metric, and the judge is only called on real answers.
    assert by_id["in2"]["refused"] == 1.0 and by_id["in2"]["citation_validity"] is None
    assert by_id["in2"]["retrieval_hit"] is False
    assert by_id["out1"]["refused"] == 1.0 and by_id["out1"]["citation_precision"] is None
    assert len(judge.calls) == 1
    # The system prompt carries the exact refusal sentence the metric looks for.
    assert REFUSAL["en"] in llm.calls[0][0]["content"]

    rows = {r["metric"]: r for r in summarize(records)}
    assert rows["correct refusal rate"]["mean"] == 1.0 and rows["correct refusal rate"]["n"] == 1
    assert rows["false refusal rate"]["mean"] == 0.5 and rows["false refusal rate"]["n"] == 2
    assert rows["false refusal rate, relevant article retrieved"]["mean"] == 0.0
    assert rows["citation precision"]["n"] == 1

    meta = {
        "config": "dense", "k": 5, "llm_model": "fake", "embedding_model": "none", "llm_temperature": 0.0,
        "git_commit": "abc", "date": "2026-01-01T00:00:00", "judge_model": "fake", "judge_prompt_version": "v1",
    }  # fmt: skip
    assert "| correct refusal rate | 1 |" in render_report(records, meta)


def test_llm_available_is_false_without_an_endpoint():
    from ragbench.config import Settings
    from ragbench.generate import llm_available

    assert llm_available(Settings(llm_base_url="")) is False
    # Nothing listens on this port: the check must fail fast instead of raising.
    assert llm_available(Settings(llm_base_url="http://127.0.0.1:9/v1"), timeout=0.5) is False


def test_evaluate_generation_reuses_done_records_and_checkpoints_new_ones():
    calls, saved = [], []

    def llm(messages):
        calls.append(messages)
        return "Answer [1]."

    done = {QUESTIONS[0]["id"]: {"id": QUESTIONS[0]["id"], "reused": True}}
    records = evaluate_generation(QUESTIONS, retrieve=lambda q: SOURCES, llm=llm, done=done, on_record=saved.append)
    assert records[0] == {"id": QUESTIONS[0]["id"], "reused": True}
    assert len(calls) == len(QUESTIONS) - 1
    assert saved == records[1:]
