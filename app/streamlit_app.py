"""Demo UI: `streamlit run app/streamlit_app.py`.

Without a reachable LLM endpoint (LLM_BASE_URL / LLM_API_KEY / LLM_MODEL), the app runs in
retrieval-only mode: it shows the passages found instead of a generated answer.
"""

import os

import streamlit as st

# Streamlit Community Cloud passes settings as secrets: expose them as the environment variables
# read by ragbench.config (which is why this runs before the ragbench imports).
try:
    for _name, _value in st.secrets.items():
        if isinstance(_value, str):
            os.environ.setdefault(_name, _value)
except Exception:  # no secrets file: local run or Docker, settings come from the environment
    pass

from ragbench.config import get_settings  # noqa: E402
from ragbench.generate import generate_answer, llm_available  # noqa: E402
from ragbench.pipeline import CONFIGS, get_pipeline  # noqa: E402

EXAMPLES = [
    "Which AI practices are prohibited under the AI Act?",
    "Do people have to be told that they are talking to a chatbot?",
    "Within what time limit must a personal data breach be notified?",
    "When must a data protection officer be appointed?",
]

st.set_page_config(page_title="EU AI Act & GDPR — grounded assistant", page_icon="⚖️", layout="wide")
st.title("⚖️ EU AI Act & GDPR Assistant")
st.caption("Retrieval-augmented answers over the two regulations — every statement cites its source article.")

settings = get_settings()


@st.cache_data(ttl=60, show_spinner=False)
def llm_is_up() -> bool:
    return llm_available(settings)


@st.cache_resource(show_spinner="Loading the retriever…")
def load_pipeline(config: str):
    return get_pipeline(config)


def show_sources(sources, expanded: bool) -> None:
    for i, c in enumerate(sources, start=1):
        with st.expander(f"[{i}] {c.doc_id} — {c.section}", expanded=expanded):
            st.write(c.text.split("\n", 1)[-1])


with st.sidebar:
    config = st.selectbox("Retrieval configuration", CONFIGS, index=CONFIGS.index("dense"))
    k = st.slider("Number of passages", 1, 10, 5)
    st.divider()
    has_llm = llm_is_up()
    st.markdown(f"**Embeddings**: `{settings.embedding_model}`")
    if has_llm:
        st.markdown(f"**LLM**: `{settings.llm_model}`")
    else:
        st.markdown("**LLM**: not reachable — retrieval-only mode")
    st.caption("Educational project, not legal advice.")

if "question" not in st.session_state:
    st.session_state.question = st.query_params.get("q", "")

st.write("Try an example:")
for col, example in zip(st.columns(len(EXAMPLES)), EXAMPLES, strict=True):
    if col.button(example, use_container_width=True):
        st.session_state.question = example

question = st.text_input("Your question", key="question", placeholder=EXAMPLES[0])

if question:
    pipe = load_pipeline(config)
    with st.spinner("Retrieving…"):
        sources = pipe.retrieve(question, k=k)

    answer = None
    if has_llm:
        try:
            with st.spinner("Generating the answer…"):
                answer = generate_answer(question, sources, settings)
        except Exception as exc:  # the endpoint went down or rejected the request: keep the passages
            st.warning(f"The language model could not answer ({type(exc).__name__}). Showing the passages only.")

    if answer is not None:
        st.markdown(answer.text)
        st.subheader("Sources")
        show_sources(sources, expanded=False)
    else:
        if not has_llm:
            st.info("No language model is reachable: retrieval-only mode. These are the most relevant passages.")
        st.subheader("Most relevant passages")
        show_sources(sources, expanded=True)
