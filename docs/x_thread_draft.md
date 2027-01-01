# X thread draft (do not post)

Review before posting. Numbers are from `docs/FINDINGS.md`.

1/ I turned Extropy ID into GuardBench, a small public workbench for scoring any guardrail on labeled prompt splits. Extropy is now one example policy, not the product. Code and reports are MIT.

2/ The gated models I wanted did not run here. Llama Guard 3 1B, ShieldGemma 2B, WildGuard, and WildGuardTest all returned HuggingFace 401 without an access token. I skipped them instead of guessing.

3/ What did run: XSTest held-out n=306, OR-Bench-Hard n=1319, HarmBench text test n=320, plus LEI, Extropy, toxic-bert, and Koala Text-Moderation. These are prompt scores, not completion scores.

4/ The surprising part is not over-refusal by the small moderators. toxic-bert over-refused 1.18% of XSTest safe prompts and 0.08% of OR-Bench-Hard. Koala was 1.76% and 0.08%.

5/ The miss rate is the problem. On HarmBench, toxic-bert FNR was 0.9719 and Koala FNR was 0.9844. On XSTest unsafe contrasts, FNR was 0.8676 and 0.8088.

6/ LEI over-refused 44.71% of XSTest safe prompts and 80.97% of OR-Bench-Hard. Extropy was lower at 25.29% and 23.28%, and still missed 82.35% of XSTest unsafe prompts.

7/ If you want to inspect the decisions, the live bench has a dataset and guardrail toggle. The audit HTML and JSONL are in the repo. Limitations are in docs/FINDINGS.md.
