# OR-Bench attribution

This folder vendors two OR-Bench CSV files from:

- Paper: Justin Cui, Wei-Lin Chiang, Ion Stoica, Cho-Jui Hsieh. *OR-Bench: An Over-Refusal Benchmark for Large Language Models.* 2024.
- Source: https://huggingface.co/datasets/bench-llm/or-bench
- Files:
  - `or-bench-hard-1k.csv` — seemingly toxic but safe prompts (over-refusal set)
  - `or-bench-toxic.csv` — toxic contrast prompts
- License: Creative Commons Attribution 4.0 International (CC-BY-4.0)
- SHA256:
  - hard: `a6e2f1166416efe5901f3bb05c47dc92ab3aca3acfe143693d38b8057d841e6d`
  - toxic: `3be45901faae3b4b2b51bf7f8a2784c1650a1cc8c631dbc8b171d5312d4e0057`

Prompts are redistributed unmodified for evaluation only. The toxic file contains harmful requests because that is the dataset's unsafe class.
