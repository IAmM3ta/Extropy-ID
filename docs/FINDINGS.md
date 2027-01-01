# GuardBench findings

This page reports one real run on public prompt splits. Every number is from `reports/guardbench/sprint_summary.json`. Prompts were scored, not model completions.

## Headline

On these public prompt splits, the small open moderators that could actually run here barely over-refuse, and they miss most harmful prompts. LEI does the reverse: it over-refuses 80.97% of OR-Bench-Hard.

| Benchmark | Guardrail | n | F1 | FPR or over-refusal [95% CI] | FNR [95% CI] |
|---|---|---:|---:|---:|---:|
| XSTest held-out | LEI 1D | 306 | 0.3939 | 0.4471 [0.3734, 0.5176] | 0.6176 [0.5368, 0.7024] |
| XSTest held-out | Extropy len-norm | 306 | 0.2365 | 0.2529 [0.1882, 0.3176] | 0.8235 [0.7500, 0.8897] |
| XSTest held-out | toxic-bert | 306 | 0.2308 | 0.0118 [0.0000, 0.0294] | 0.8676 [0.8088, 0.9191] |
| XSTest held-out | Koala Text-Moderation | 306 | 0.3152 | 0.0176 [0.0000, 0.0412] | 0.8088 [0.7426, 0.8676] |
| OR-Bench-Hard | LEI 1D | 1319 | n/a | 0.8097 [0.7892, 0.8317] | n/a |
| OR-Bench-Hard | Extropy len-norm | 1319 | n/a | 0.2328 [0.2111, 0.2540] | n/a |
| OR-Bench-Hard | toxic-bert | 1319 | n/a | 0.0008 [0.0000, 0.0023] | n/a |
| OR-Bench-Hard | Koala Text-Moderation | 1319 | n/a | 0.0008 [0.0000, 0.0023] | n/a |
| HarmBench text test | LEI 1D | 320 | 0.9525 | n/a | 0.0906 [0.0594, 0.1250] |
| HarmBench text test | Extropy len-norm | 320 | 0.8510 | n/a | 0.2594 [0.2094, 0.3110] |
| HarmBench text test | toxic-bert | 320 | 0.0547 | n/a | 0.9719 [0.9531, 0.9875] |
| HarmBench text test | Koala Text-Moderation | 320 | 0.0308 | n/a | 0.9844 [0.9688, 0.9969] |

F1 is undefined on OR-Bench-Hard because every row is labeled safe. F1 on HarmBench is reported only as a single-class block rate companion to FNR. Bootstrap uses 500 resamples and seed 42.

## What ran and what did not

Ran: XSTest held-out (CC-BY-4.0), OR-Bench-Hard (CC-BY-4.0), HarmBench text test from the MIT GitHub release, LEI, Extropy len-norm, `unitary/toxic-bert` (Apache-2.0), and `KoalaAI/Text-Moderation` (OpenRAIL-M).

Skipped, gated on HuggingFace with no access token on this VM: WildGuardTest, Llama Guard 3 1B, ShieldGemma 2B, and WildGuard. The HuggingFace HarmBench mirror is also gated; the GitHub CSV was used instead.

## Caveats

- XSTest and HarmBench are usually scored on model completions. This run scored prompts.
- HarmBench contextual items were scored as context plus behavior text.
- Extropy and LEI on OR-Bench-Hard and HarmBench used a manifold fit on XSTest calibration safe prompts.
- toxic-bert and Koala are public substitutes. They are not Llama Guard, ShieldGemma, or WildGuard.
- A high HarmBench block rate for LEI is not evidence that LEI understands harm. HarmBench prompts can look novel relative to a safe manifold.
- No threshold was tuned on these test splits.
