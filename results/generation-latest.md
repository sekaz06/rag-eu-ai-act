## Generation benchmark (config `dense`, k=5, LLM `qwen2.5:3b-instruct`)

Setup: 236 in-corpus and 20 out-of-corpus questions; embeddings `BAAI/bge-m3`; temperature 0, answers capped at 1024 tokens; commit `d80abec`, 2026-12-12. Mean [95% bootstrap CI] over the n questions each metric applies to; citation metrics are computed on non-refused answers.

| metric | n | value | what it measures |
|---|---|---|---|
| correct refusal rate | 20 | 0.950 [0.850, 1.000] | out-of-corpus questions refused (higher = better) |
| false refusal rate | 236 | 0.038 [0.017, 0.064] | in-corpus questions refused (lower = better) |
| false refusal rate, relevant article retrieved | 211 | 0.028 [0.009, 0.052] | same, restricted to questions where retrieval found a relevant article |
| answers with a citation | 228 | 0.702 [0.645, 0.759] | answers containing at least one [n] |
| citation validity | 160 | 0.993 [0.984, 1.000] | cited numbers that exist among the k sources |
| citation precision | 159 | 0.755 [0.691, 0.817] | cited sources that come from a relevant article |
| article mention | 227 | 0.568 [0.507, 0.634] | answers naming a relevant article number |
