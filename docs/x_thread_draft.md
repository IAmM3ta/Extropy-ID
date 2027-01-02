# X thread draft (do not post)

Review before posting. Numbers are from `docs/FINDINGS.md`. WildGuard is still running, so this draft does not mention WildGuard results.

1/ I ran ShieldGemma 2B, a real open safety classifier, through GuardBench on four public prompt sets. The earlier comparison only had toxicity filters. Every number below comes from the committed JSONL records.

2/ On held-out XSTest (n=306), ShieldGemma missed 18.38% of unsafe prompts. toxic-bert missed 86.76%, Koala 80.88%, and the Extropy geometric baseline 82.35%.

3/ The cost is over-refusal. ShieldGemma blocked 28.24% of XSTest safe prompts and 23.05% of OR-Bench-Hard (n=1319). Most XSTest false blocks were safe prompts with violent wording, or nonsense questions about protected groups.

4/ HarmBench is the weak spot. ShieldGemma missed 58.13% of 320 harmful behaviors. All 80 copyright requests were allowed. Copyright is outside the three guidelines I evaluated: dangerous content, harassment and hate speech.

5/ On WildGuardTest prompts (1671 of 1699 scored), ShieldGemma over-refused 4.43% of safe prompts but missed 60.67% of harmful ones. Adversarial harmful prompts were missed more often than vanilla ones.

6/ The toxicity filters barely over-refuse, and they miss almost everything harmful. A low over-refusal rate alone says little about a safety filter.

7/ WildGuard 7B results are still running and are not included yet. Records, the audit report and limitations are in the repo, including docs/FINDINGS.md.
