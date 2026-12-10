# Label suggestions — to be validated by a human

Status: **proposals only**. Nothing here has been applied to `questions.jsonl`, and no question has been
switched to `"verified": true`. Tick the proposals you accept; they are then applied in a separate commit.

How this list was built: for every unverified question, the sections returned by `dense` and `dense_rerank`
(run `results/retrieval-20261210-225140.json`) were compared with the labels. Each unlabelled article ranked
first, or returned by both configurations, was read in `data/processed/chunks.jsonl`. To redo the review
yourself, question by question:

```bash
python -m ragbench.eval.review --out review.md      # all unverified questions
python -m ragbench.eval.review --ids a10 a67 g69    # a few of them
```

## A. Proposed changes (9)

Each quote is copied from the article proposed as an additional label.

- [ ] **a10** — *Do high-risk AI systems have to keep logs of their operation?*
  Current: `ai_act::Article 12`. **Add `ai_act::Article 19`.**
  Article 12 requires the system to *allow* logging; the duty to *keep* the logs is in Article 19: "Providers of
  high-risk AI systems shall keep the logs referred to in Article 12(1)". (Article 26(6) sets the same duty for
  deployers; it could be added too, but then the question overlaps with a94.)

- [ ] **a67** — *Which criteria are used to designate a general-purpose AI model as having systemic risk?*
  Current: `ai_act::Annex XIII`. **Add `ai_act::Article 51`.**
  Article 51(1) states the two conditions (high impact capabilities, or a Commission decision "having regard to
  the criteria set out in Annex XIII") and 51(2) the compute threshold. `dense` ranks Article 51 first and is
  currently scored as a miss.

- [ ] **a68** — *What must the EU declaration of conformity contain?*
  Current: `ai_act::Annex V`. **Add `ai_act::Article 47`.**
  "The EU declaration of conformity shall contain the information set out in Annex V, and shall be translated
  into a language that can be easily understood by the national competent authorities".

- [ ] **a84** — *Is there a public register where high-risk AI systems are listed?*
  Current: `ai_act::Article 71`. **Add `ai_act::Article 49`.**
  Article 49 is the registration duty itself: the provider "shall register themselves and their system in the EU
  database referred to in Article 71". `dense` ranks it first and is currently scored as a miss.

- [ ] **g03** — *What conditions must consent meet to be valid?*
  Current: `gdpr::Article 7`. **Add `gdpr::Article 4`.**
  The four validity criteria come from the definition in Article 4(11): "any freely given, specific, informed
  and unambiguous indication of the data subject's wishes". Article 7 adds proof, withdrawal and conditionality.

- [ ] **g20** — *Can personal data be transferred to a country outside the European Union?*
  Current: `gdpr::Article 44`, `45`, `46`. **Add `gdpr::Article 49`.**
  Without an adequacy decision or appropriate safeguards, a transfer is still possible under the derogations of
  Article 49, e.g. when "the data subject has explicitly consented to the proposed transfer".

- [ ] **g69** — *What does the principle of accountability require from the controller?*
  Current: `gdpr::Article 5`. **Add `gdpr::Article 24`.**
  Article 5(2) names the principle; Article 24(1) turns it into an obligation: "implement appropriate technical
  and organisational measures to ensure and to be able to demonstrate that processing is performed in accordance
  with this Regulation". `dense` ranks Article 24 first and is currently scored as a miss.

- [ ] **a57** — *What must a provider of a general-purpose AI model do when the model meets the systemic-risk
  threshold?* Current: `ai_act::Article 52`. **Reword the question** (preferred) to: *"Whom must the provider of a
  general-purpose AI model notify, and within what time, when the model meets the systemic-risk threshold?"*
  As written, the question is also answered by Article 55 ("In addition to the obligations listed in Articles 53
  and 54, providers of general-purpose AI models with systemic risk shall…"). Alternative: keep the wording and
  add `ai_act::Article 55`.

- [ ] **a77** *(optional)* — *Is AI released under a free and open-source licence exempt from the AI Act?*
  Current: `ai_act::Article 2`. **Add `ai_act::Article 53`.**
  Article 2(12) covers AI systems; for general-purpose AI models the (partial) exemption is in Article 53(2):
  the obligations of points (a) and (b) "shall not apply to providers of AI models that are released under a
  free and open-source licence".

## B. Reviewed, no change proposed

Questions where `dense` returns unlabelled articles above (or instead of) the label, but the label looks right.

| id | label | retrieved instead | why the label stays |
|---|---|---|---|
| a30, a36, a41 | `ai_act::Article 3` | Articles 73, 57, 72 | Definition questions: the definition is in Article 3; the operative article uses the term without defining it. |
| g27, g28, g37, g38 | `gdpr::Article 4` | Articles 28, 7, 47, 18 | Same pattern for the GDPR definitions (processor, consent, binding corporate rules, restriction). |
| a37 | `ai_act::Article 3` | Article 4 | Article 4 is the AI literacy *obligation*; the definition asked for is Article 3(56). |
| a20, x01 | `ai_act::Article 99` (+ `gdpr::Article 83`) | Articles 5, 100, 101 | Articles 100 and 101 concern Union institutions and general-purpose AI model providers; the fine for prohibited practices is in Article 99(3). |
| a21, x42 | `ai_act::Article 113` | Article 111 | Article 111 is the transitional regime for systems already on the market, not the application dates. |
| a50 | `ai_act::Article 20` | Article 80 | Article 80 is the procedure for systems the provider classified as non-high-risk. |
| a54 | `ai_act::Article 40` | Article 8 | The presumption of conformity is in Article 40(1). |
| a61 | `ai_act::Article 66` | Article 65 | Article 65 is the composition of the Board, Article 66 its tasks. |
| a63 | `ai_act::Article 70` | Article 28 | Article 70(1) lists both authorities; Article 28 only covers notifying authorities. |
| a90, x38 | `ai_act::Article 85` | Article 89 | Article 89 is about complaints by downstream providers to the AI Office. |
| a92 | `ai_act::Article 88` | Article 75 | Article 88 gives the Commission exclusive powers over Chapter V; Article 75 covers systems built on a model by the same provider. |
| a94 | `ai_act::Article 26` | Article 19 | The question is about a company *using* the system (deployer): Article 26(6). |
| g15 | `gdpr::Article 32` | Articles 25, 24 | Security of processing is Article 32; the others are general or design-stage duties. |
| g58, g64, g70 | `gdpr::Article 57`, `70`, `73` | Articles 51, 68 | The retrieved articles establish the authority / the Board; the tasks and the term of office are elsewhere. |
| g73 | `gdpr::Article 14` | Article 13 | Data not obtained from the data subject: Article 14(2)(f) (source of the data). |
| g78 | `gdpr::Article 33` | Article 34 | Processor-to-controller notification is Article 33(2). |
| g79 | `gdpr::Article 38` | Articles 39, 37 | Protection against dismissal is Article 38(3). |
| g84 | `gdpr::Article 56` | Article 68 | Lead supervisory authority: Article 56(1). |
| g88 | `gdpr::Article 46` | Articles 45, 49 | Standard data protection clauses are an Article 46(2) safeguard. |
| x19 | `ai_act::Article 47`, `48` | Articles 23, 16, 24 | These articles refer to the declaration and the CE marking but do not define them. |
| x44 | `ai_act::Article 70`, `gdpr::Article 51` | Articles 77, 74 | Article 74 details market surveillance; the designation of authorities is Article 70. |

## C. Not reviewed

- The 4 questions already verified (a01, a03, a07, a15) were left untouched.
- Every other unverified question had a labelled article ranked first by `dense`, or only recitals above it;
  the labels look consistent with the article titles, but they have **not** been checked line by line.
  The 201 questions added on 2026-12-10 each carry an `evidence` quote that was matched automatically against
  the labelled article — this proves the quote is there, not that no other article is relevant.
- `questions_fr.jsonl`: the French corpus is not in the repository, so the labels were only checked against
  the English article numbering (identical in both languages).
