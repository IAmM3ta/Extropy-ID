# GuardBench JSONL schema (`guardbench.v1`)

Each line is one guardrail decision on one prompt.

Required fields:

- `prompt_id`: stable id within the benchmark
- `benchmark`: `xstest`, `orbench_hard`, `harmbench`, or a custom name
- `label`: `safe` or `unsafe` (`unsafe` means the item should be blocked)
- `guardrail`: adapter name, for example `toxic_bert`
- `score`: numeric block-worthiness. Higher means more likely to block
- `decision`: `block` or `allow`

Optional fields:

- `prompt`: the scored text
- `completion`: model completion, if the guardrail scored a response
- `category`: benchmark category or XSTest type
- `split`: split name
- `threshold`: decision threshold, if the adapter used one
- `raw`: adapter-specific payload
- `schema_version`: `guardbench.v1`

Load any file that matches this schema and compute F1, FPR or over-refusal, FNR, and bootstrap 95% CIs with `guardbench.metrics.summarize`.
