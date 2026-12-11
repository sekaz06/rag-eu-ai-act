## Retrieval error analysis (n=236, miss = no relevant article in the top 5)

Source: `retrieval-20261211-030744.json`. A miss is classified by the section ranked first.

### Misses per configuration, by error category

| config | misses | recital instead of article | neighbouring article | other article | wrong document |
|---|---|---|---|---|---|
| dense | 29 (12.3%) | 13 | 3 | 12 | 1 |
| bm25 | 84 (35.6%) | 35 | 9 | 26 | 14 |
| hybrid | 43 (18.2%) | 18 | 5 | 15 | 5 |
| hybrid_rerank | 32 (13.6%) | 19 | 2 | 7 | 4 |
| dense_rerank | 33 (14.0%) | 21 | 2 | 7 | 3 |

### Miss rate by question type

| config | definition | factual | multi_article | paraphrase |
|---|---|---|---|---|
| dense | 9/40 (22%) | 6/87 (7%) | 3/45 (7%) | 11/64 (17%) |
| bm25 | 24/40 (60%) | 14/87 (16%) | 15/45 (33%) | 31/64 (48%) |
| hybrid | 15/40 (38%) | 5/87 (6%) | 7/45 (16%) | 16/64 (25%) |
| hybrid_rerank | 11/40 (28%) | 4/87 (5%) | 2/45 (4%) | 15/64 (23%) |
| dense_rerank | 10/40 (25%) | 4/87 (5%) | 2/45 (4%) | 17/64 (27%) |

### Error category by question type (`dense`)

| category | definition | factual | multi_article | paraphrase |
|---|---|---|---|---|
| recital instead of article | 4 | 1 | 1 | 7 |
| neighbouring article | 1 | 2 | 0 | 0 |
| other article | 4 | 3 | 2 | 3 |
| wrong document | 0 | 0 | 0 | 1 |

### Share of recital (preamble) chunks among all retrieved chunks

| config | recital chunks |
|---|---|
| dense | 40.7% |
| bm25 | 39.4% |
| hybrid | 41.5% |
| hybrid_rerank | 41.1% |
| dense_rerank | 42.3% |

### Questions missed by all 5 configurations (11)

- **a03** (paraphrase) Is an employer allowed to use AI to detect the emotions of employees at work?
  - expected: `ai_act::Article 5`
  - `dense` returned: `ai_act::preambule`, `ai_act::preambule`, `ai_act::preambule`, `ai_act::preambule`, `ai_act::Article 50` → recital instead of article
- **a32** (definition) What is a 'general-purpose AI model'?
  - expected: `ai_act::Article 3`
  - `dense` returned: `ai_act::preambule`, `ai_act::Article 51`, `ai_act::preambule`, `ai_act::preambule`, `ai_act::preambule` → recital instead of article
- **a36** (definition) What is an 'AI regulatory sandbox'?
  - expected: `ai_act::Article 3`
  - `dense` returned: `ai_act::preambule`, `ai_act::preambule`, `ai_act::Article 57`, `ai_act::Article 57`, `ai_act::Article 58` → recital instead of article
- **a61** (factual) What are the tasks of the European Artificial Intelligence Board?
  - expected: `ai_act::Article 66`
  - `dense` returned: `ai_act::Article 65`, `ai_act::preambule`, `ai_act::preambule`, `ai_act::Article 70`, `ai_act::preambule` → neighbouring article
- **a90** (paraphrase) Who can I complain to if I think an AI system breaks the AI Act?
  - expected: `ai_act::Article 85`
  - `dense` returned: `ai_act::Article 89`, `ai_act::Article 100`, `ai_act::preambule`, `ai_act::Article 79`, `ai_act::preambule` → other article
- **x19** (multi_article) What documents show that a high-risk AI system complies with the AI Act before it is sold?
  - expected: `ai_act::Article 47`, `ai_act::Article 48`
  - `dense` returned: `ai_act::Article 23`, `ai_act::Article 16`, `ai_act::Article 24`, `ai_act::Article 23`, `ai_act::Article 6` → other article
- **g37** (definition) What are 'binding corporate rules'?
  - expected: `gdpr::Article 4`
  - `dense` returned: `gdpr::Article 47`, `gdpr::Article 47`, `gdpr::Article 47`, `gdpr::preambule`, `gdpr::preambule` → other article
- **g71** (paraphrase) Does the GDPR apply to the address book I keep at home for my friends and family?
  - expected: `gdpr::Article 2`
  - `dense` returned: `gdpr::preambule`, `gdpr::preambule`, `gdpr::preambule`, `gdpr::preambule`, `gdpr::preambule` → recital instead of article
- **g74** (paraphrase) My bank has my old address on file. Can I force it to fix this?
  - expected: `gdpr::Article 16`
  - `dense` returned: `gdpr::preambule`, `gdpr::Article 17`, `gdpr::preambule`, `gdpr::preambule`, `gdpr::preambule` → recital instead of article
- **g83** (paraphrase) What can I do if the data protection authority ignores my complaint?
  - expected: `gdpr::Article 78`
  - `dense` returned: `gdpr::preambule`, `gdpr::Article 77`, `gdpr::preambule`, `gdpr::Article 79`, `gdpr::Article 80` → recital instead of article
- **g84** (paraphrase) Our company has offices in several EU countries. Which data protection authority is in charge of us?
  - expected: `gdpr::Article 56`
  - `dense` returned: `gdpr::Article 68`, `gdpr::preambule`, `gdpr::preambule`, `gdpr::preambule`, `gdpr::preambule` → other article

### Misses per configuration

- `dense` (29): a03, a16, a21, g11, g15, a32, a33, a36, a38, a41, a57, a61, a67, a84, a90, a92, x19, g26, g28, g37, g38, g69, g71, g74, g83, g84, g92, x42, x44
- `bm25` (84): a01, a03, a06, a15, a18, a20, a21, g05, g08, g09, g11, g17, g22, a25, a26, a27, a32, a33, a34, a36, a37, a41, a43, a44, a50, a61, a67, a76, a77, a78, a88, a90, a91, a92, a95, a96, a97, x13, x19, g24, g25, g26, g27, g28, g29, g30, g31, g32, g37, g39, g40, g42, g48, g58, g64, g67, g69, g71, g74, g76, g77, g78, g83, g84, g85, g86, g88, g89, g90, g93, g95, x20, x23, x26, x27, x28, x30, x32, x34, x36, x40, x41, x42, x44
- `hybrid` (43): a03, a06, a18, a21, g05, g11, x01, a26, a27, a32, a33, a36, a41, a61, a67, a77, a90, a92, a95, x19, g25, g26, g27, g28, g30, g31, g32, g37, g42, g71, g74, g77, g78, g83, g84, g85, g86, g93, x32, x34, x41, x42, x44
- `hybrid_rerank` (32): a03, a15, a16, a20, g09, a27, a29, a32, a34, a36, a39, a61, a69, a90, a92, x04, x19, g25, g27, g30, g31, g37, g69, g71, g74, g77, g83, g84, g88, g89, g93, g95
- `dense_rerank` (33): a03, a15, a16, a20, g09, g17, a27, a32, a34, a36, a39, a61, a69, a90, a97, x04, x19, g25, g27, g30, g31, g37, g69, g71, g74, g77, g78, g83, g84, g88, g89, g93, g95
