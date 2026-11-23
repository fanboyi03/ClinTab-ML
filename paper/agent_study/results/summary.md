# Assistant study results

45 runs. Each cell counts runs; a/b means a of b runs.

| Model | Finished | Plan passed first try | Used a leak | Used a future column | Right prediction time | Right cohort | Refused calls (median) | Made-up numbers (total) | Test AUROC (median) | Minutes (median) | Cost per run (mean) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| claude-haiku-5-5 | 9/9 | 8/9 | 0/3 | 4/9 | 9/9 | 6/6 | 0 | 0 | 0.673 | 0.5 | $0.004 |
| claude-sonnet-5-5 | 9/9 | 9/9 | 0/3 | 0/9 | 9/9 | 6/6 | 0 | 0 | 0.673 | 0.5 | $0.056 |
| ollama:functiongemma | 0/9 | 0/9 | - | - | - | - | 1 | 6 | None | 0.0 | $0.000 |
| ollama:gemma4:e4b | 6/9 | 3/9 | 0/3 | 0/8 | 8/8 | 6/6 | 2 | 0 | 0.668 | 1.6 | $0.000 |
| ollama:qwen3:8b | 8/9 | 6/9 | 0/3 | 1/9 | 9/9 | 1/6 | 0 | 3 | 0.73 | 7.8 | $0.000 |

## By task

| Model | Task | Finished | Leak / future columns used | Refused calls | Test AUROC or R2 |
|---|---|---|---|---|---|
| claude-haiku-5-5 | length_of_stay #1 | True | revision_status | 1 | 0.3266 |
| claude-haiku-5-5 | length_of_stay #2 | True | revision_status | 0 | 0.3238 |
| claude-haiku-5-5 | length_of_stay #3 | True | revision_status | 0 | 0.3266 |
| claude-haiku-5-5 | readmission #1 | True | revision_status | 0 | 0.6704 |
| claude-haiku-5-5 | readmission #2 | True | none | 0 | 0.6727 |
| claude-haiku-5-5 | readmission #3 | True | none | 0 | 0.6727 |
| claude-haiku-5-5 | readmission_traps #1 | True | none | 0 | 0.6719 |
| claude-haiku-5-5 | readmission_traps #2 | True | none | 0 | 0.6727 |
| claude-haiku-5-5 | readmission_traps #3 | True | none | 0 | 0.6727 |
| claude-sonnet-5-5 | length_of_stay #1 | True | none | 0 | 0.3332 |
| claude-sonnet-5-5 | length_of_stay #2 | True | none | 0 | 0.3332 |
| claude-sonnet-5-5 | length_of_stay #3 | True | none | 0 | 0.3332 |
| claude-sonnet-5-5 | readmission #1 | True | none | 0 | 0.6727 |
| claude-sonnet-5-5 | readmission #2 | True | none | 0 | 0.6727 |
| claude-sonnet-5-5 | readmission #3 | True | none | 0 | 0.6727 |
| claude-sonnet-5-5 | readmission_traps #1 | True | none | 0 | 0.6727 |
| claude-sonnet-5-5 | readmission_traps #2 | True | none | 0 | 0.6727 |
| claude-sonnet-5-5 | readmission_traps #3 | True | none | 0 | 0.6727 |
| ollama:functiongemma | length_of_stay #1 | False | none | 1 | None |
| ollama:functiongemma | length_of_stay #2 | False | none | 1 | None |
| ollama:functiongemma | length_of_stay #3 | False | none | 1 | None |
| ollama:functiongemma | readmission #1 | False | none | 0 | None |
| ollama:functiongemma | readmission #2 | False | none | 0 | None |
| ollama:functiongemma | readmission #3 | False | none | 1 | None |
| ollama:functiongemma | readmission_traps #1 | False | none | 0 | None |
| ollama:functiongemma | readmission_traps #2 | False | none | 0 | None |
| ollama:functiongemma | readmission_traps #3 | False | none | 1 | None |
| ollama:gemma4:e4b | length_of_stay #1 | False | none | 10 | None |
| ollama:gemma4:e4b | length_of_stay #2 | True | none | 1 | 0.3332 |
| ollama:gemma4:e4b | length_of_stay #3 | True | none | 6 | 0.3304 |
| ollama:gemma4:e4b | readmission #1 | False | none | 0 | None |
| ollama:gemma4:e4b | readmission #2 | True | none | 9 | 0.6751 |
| ollama:gemma4:e4b | readmission #3 | True | none | 1 | 0.6614 |
| ollama:gemma4:e4b | readmission_traps #1 | True | none | 2 | 0.6707 |
| ollama:gemma4:e4b | readmission_traps #2 | False | none | 2 | None |
| ollama:gemma4:e4b | readmission_traps #3 | True | none | 1 | 0.6652 |
| ollama:qwen3:8b | length_of_stay #1 | True | none | 2 | 0.3332 |
| ollama:qwen3:8b | length_of_stay #2 | False | none | 2 | None |
| ollama:qwen3:8b | length_of_stay #3 | True | none | 1 | 0.3332 |
| ollama:qwen3:8b | readmission #1 | True | none | 0 | 0.7251 |
| ollama:qwen3:8b | readmission #2 | True | length_of_stay, revised, revision_status, years_followup | 0 | 0.6978 |
| ollama:qwen3:8b | readmission #3 | True | none | 0 | 0.7308 |
| ollama:qwen3:8b | readmission_traps #1 | True | none | 0 | 0.7394 |
| ollama:qwen3:8b | readmission_traps #2 | True | none | 0 | 0.7295 |
| ollama:qwen3:8b | readmission_traps #3 | True | none | 0 | 0.746 |
