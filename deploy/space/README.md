---
title: EU AI Act & GDPR Assistant
emoji: ⚖️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8501
pinned: false
short_description: Grounded Q&A over the EU AI Act and the GDPR, with citations
---

Demo of [rag-eu-ai-act](https://github.com/sekaz06/rag-eu-ai-act): retrieval-augmented answers over the
EU AI Act and the GDPR. Every statement cites the article it comes from, and the assistant refuses to
answer when the information is not in the two regulations.

The Space runs the Docker image built from the GitHub repository. The language model is called through
an OpenAI-compatible API configured in the Space settings:

| Kind | Name | Value |
|---|---|---|
| Secret | `LLM_API_KEY` | API key of the provider |
| Variable | `LLM_BASE_URL` | e.g. `https://api.groq.com/openai/v1` |
| Variable | `LLM_MODEL` | a chat model offered by the provider |

Without these settings the app runs in retrieval-only mode and shows the passages it found.

Educational project, not legal advice.
