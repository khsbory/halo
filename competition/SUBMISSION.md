# Can you tell what this control does before you activate it?

1. **I missed the preset target against eight-shot Gemma.** On the 100-item v2 test, LoRA averaged 92.7% accuracy versus 92.0%, but missed 4.0 unclear items versus 6 and raised 3.33 false alarms versus 2. The final decision gate required more than 3 fewer misses and at most 1 extra false alarm; the earlier analysis also tracked a 5% false-alarm ceiling (observed: 6.29%). Exact paired McNemar p-values for seeds 42/43/44: 0.75390625 / 1.0 / 0.453125.
2. **With the same zero-example prompt, accuracy rose from 83.0% to 92.7%.** Seeds 42/43/44 corrected 10/14/15 items and newly missed 3/4/3 previously correct items; exact paired p-values: 0.09228515625 / 0.0308837890625 / 0.007537841796875.
3. **Zero-example LoRA reached close to the observed eight-shot accuracy.** Across the same 100 items, mean prompt content was 143.23 characters (122–167) versus 1,338.23 (1,317–1,362). This sums the Unicode character counts of all message `content` fields built by `baseline_data.conversation`, using the sealed few-8 IDs in order and excluding chat-template markers. This is neither token or latency evidence nor a test of equivalence.

## Track and method

Track: `ft-gemma`.

Judged branch: `competition` on [the public fork](https://github.com/khsbory/halo/tree/competition).

Team lead: Hyongsop Kim ([GitHub: khsbory](https://github.com/khsbory)).

Platforms used: Halo, Modal, GitHub, Android TalkBack, and Hugging Face.

I fine-tuned `google/gemma-4-26B-A4B-it` (revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`) with Halo SFT to judge whether a Korean task and the TalkBack caption alone identify the needed action before activation. `명확` means clear; `불명확` means unclear. Clarity is not operability: all three disabled examples on v2 test were labeled clear because the announced function was identifiable, not because they could be activated.

The 50 synthetic HTML pages (30 v1, 20 v2) were split by page; minimal pairs stayed together. I captured displayed speech-output text on a Samsung Galaxy S23 running TalkBack 16.2.00.12, not audio or logcat. I designed v2 by category without mining v1 errors and froze it before measuring. Of 240 v2 labels (120 train / 20 validation / 100 test), 229 reflect design–Claude agreement; accessibility expert Hyongsop Kim adjudicated the 11 disagreements, including 3 of 100 test labels. This is not an all-human gold set. V1/v2 test JSONL SHA-256: `1456bfe1a6fd314beb38bdae188c967b952581ed91266fc894e5112011c97456` / `fe8fd3fe97ff89d3e23965b60252829c8e80a10be81a9cf455c5916a2c26942a` ([v1 frozen data](https://huggingface.co/datasets/khsruru/halo-korean-talkback/tree/9d8587cc4c698eedace80324bab96af508d053c5/frozen-v1), [v2 frozen data](https://huggingface.co/datasets/khsruru/halo-korean-talkback/tree/9d8587cc4c698eedace80324bab96af508d053c5/frozen-v2)).

## Prespecified results — A (v2 LoRA)

V2 test: 47 unclear and 53 clear. Counts below are correct, unclear detected, and false alarms on clear items. All six runs had zero format violations on v2 test. The v2 validation accuracies in the same row order were 70%, 70%, 90%, 85%, 80%, and 85%.

| V2 test | Correct / 100 | Unclear detected / 47 | False alarms / 53 |
|---|---:|---:|---:|
| Base zero | 83 | 33 | 3 |
| Base four-shot | 84 | 31 | 0 |
| Base eight-shot | 92 | 41 | 2 |
| LoRA 42 | 90 | 40 | 3 |
| LoRA 43 | 93 | 44 | 4 |
| LoRA 44 | 95 | 45 | 3 |

| V2 correct by type | Zero | Four-shot | Eight-shot | LoRA 42 / 43 / 44 |
|---|---:|---:|---:|---:|
| Near misses / 50 | 36 | 40 | 45 | 43 / 47 / 48 |
| Of those: overlapping wording, wrong function / 25 | 12 | 15 | 21 | 18 / 22 / 23 |
| Of those: different wording, same function / 25 | 24 | 25 | 24 | 25 / 25 / 25 |
| HTML state / 25 | 23 | 23 | 24 | 22 / 21 / 22 |
| Wording / 25 | 24 | 21 | 23 | 25 / 25 / 25 |

Relative to eight-shot, LoRA corrected 4/4/5 and regressed on 6/3/2 items. All three seeds falsely flagged the clear captions `선택됨, 메트로놈, 스위치` (turn off the metronome) and `선택됨, 학명 표시, 스위치` (turn off scientific-name display). Only seed 43 newly flagged `관람 안내 영상 자막, 스위치` (turn on the visitor video captions), which had no `선택됨` prefix. The exact two-sided tests compare paired correctness, not recall or the joint success gate; there were few discordant items, the same pages recur across seeds, and the comparisons are exploratory and unadjusted for multiplicity. V1 test is secondary: 91% zero, 95% four-shot, and 97/99/100% LoRA (one format violation at seed 42). The added v1 eight-shot control (A1) scored 38/40 on validation and 100/100 on test, with no format violations. The original three LoRA runs therefore averaged 3.7 points above v1 few-4 but 1.3 points below the subsequently measured v1 few-8.

## Reproduction of A and platforms used

I used [Halo](https://github.com/whitecircle/halo) for completion-only SFT on 319 training examples (199 v1 + 120 v2), with 60 separate validation examples and both tests excluded from training. LoRA: rank 16, alpha 32, attention projections `q_proj/k_proj/v_proj/o_proj`, two epochs, 160 steps, batch 4, max length 2,048, LR 1e-4, BF16/SDPA, one H200 (EP1); EP8 is unverified. I reloaded each last checkpoint and used greedy generation with thinking off, max 16 new tokens, and exact label matching after trimming outer whitespace. Only task and caption were exposed for target items. Four-shot used frozen v1 train examples; eight-shot used preselected v2 train examples (5 clear, 3 unclear after adjudication).

Read-only seal check from the repo root: `python competition/talkback/freeze_v2.py --check`. From a clean detached checkout of commit `66a2dab205499fa970b5a1badcecba1b519729e2`, the first fixed seed (42), not the best observed seed, completed two epochs and adapter reload. Test accuracy moved from 97% to 99% (v1) and 90% to 91% (v2); validation moved from 95% to 95% and 85% to 80%, respectively. Twelve outputs changed across all four splits and the losses differed: this reproduced the workflow, not bit-for-bit results. This repeat does not replace the original seed or enter the three-seed mean. A1 and A2 cost $0.11 and $0.32, respectively. The guarded launcher is `competition/talkback/reproduce.py`; it requires a prepared Modal volume, the authorized workspace and a clean detached checkout. The measured Modal jobs took about 211–238 seconds each for training plus reload and evaluation, not clean-checkout end-to-end timing. Modal hosted base inference and training/evaluation; the sum of displayed v2 app charges was **$1.30**, including a stopped pre-training attempt. GitHub hosted code development, and TalkBack provided captions. AI agents helped develop the code.

## Targeted follow-up — B (v3 LoRA)

Half of the new v3 test (30 of 60 items) deliberately targeted the toggle-state weakness I had just observed in A, and none of its labels were adjudicated by humans; all came from design–Claude agreement. I added 40 toggle examples to training and sealed the new test before any v3 runs. On this diagnostic test, B averaged 97.2% across seeds 42/43/44 (59/59/57 of 60) versus 83.3% for base eight-shot (50/60). But B corrected only 1/2/1 of the three clear `선택됨` switch captions that A missed on sealed v2, and on v1 accuracy fell from 98.7% (A) to 97.3% (B), with false alarms rising from zero for every A seed to 3/1/0 for B. A also scored above eight-shot on v3 (55/56/56 of 60), without a statistically significant difference (two-sided exact paired McNemar p = 0.267/0.109/0.109). On the already-sealed v2 test, which was not designed around that observed weakness, B averaged 93.3% versus A’s 92.7% and 2.67 versus 3.33 false alarms; both averaged 4.0 missed unclear items. This follow-up does not overturn A’s prespecified result.

On v3’s targeted subset, B got 29/29/28 of 30 correct versus 24/30 for base eight-shot; on the other 30 items, B got 30/30/29 correct versus 26/30. B found all 30 unclear items in each run, with 1/1/3 false alarms and zero format violations. Two-sided exact paired McNemar p-values for B versus eight-shot were 0.00390625 / 0.01171875 / 0.0390625; against same-seed A they were 0.21875 / 0.25 / 1.0. These are unadjusted exploratory tests of correctness on shared items, not tests of the prespecified gate. The [B predictions and metrics](https://huggingface.co/datasets/khsruru/halo-korean-talkback/tree/9d8587cc4c698eedace80324bab96af508d053c5/results/b) and [v3 frozen data](https://huggingface.co/datasets/khsruru/halo-korean-talkback/tree/9d8587cc4c698eedace80324bab96af508d053c5/frozen-v3) record the local evidence.

**Selected submission adapter: B (v3 LoRA), seed 42.** The choice of recipe followed the review of A’s errors; seed 42 represents B because it was the first fixed seed, not because of score ranking. B used the same completion-only recipe with 359 training items (199 v1 + 120 v2 + 40 v3), the same 60 validation items, and 180 steps over two epochs. All tests were held out. The [six original adapters](https://huggingface.co/khsruru/halo-gemma-korean-talkback/tree/11d91438203b6af17b6d9f67ef6ba84d0a8297ec) and [frozen data, predictions, and metrics for all three seeds of A and B](https://huggingface.co/datasets/khsruru/halo-korean-talkback/tree/9d8587cc4c698eedace80324bab96af508d053c5) are public.

**B seed-42 clean-checkout replay:** Using the same seed and recipe, one H200 completed 180 steps over two epochs and reloaded the adapter. Original → replay accuracy was 59/60 → 57/60 on v3, 93/100 → 93/100 on v2, and 96/100 → 97/100 on v1. Respectively 2, 4 and 3 raw outputs changed (nine total); trimming did not change those counts, and the loss trace differed. This reproduced the workflow, not the bits. The replay is excluded from the original three-seed averages and does not replace the original seed-42 adapter. Modal reported $0.35 in usage, covered by credits, and the app stopped with zero tasks.

## Public-only evaluation of the original checkpoint

I ran `judge_eval.py` on one H200 using only the pinned public Hugging Face artifacts, with no private token or volume and no retraining. The original B seed-42 adapter scored v1 96/100, v2 93/100, and v3 59/60. All 260 raw outputs matched the original run exactly. Modal usage was $0.56. This verifies evaluation of the published checkpoint, not bitwise reproduction by retraining.

```bash
python -B competition/talkback/judge_eval.py --dataset khsruru/halo-korean-talkback@9d8587cc4c698eedace80324bab96af508d053c5 --adapter khsruru/halo-gemma-korean-talkback@11d91438203b6af17b6d9f67ef6ba84d0a8297ec --out b42-eval.json
```

## Limits

Research triage only. This benchmark does not cover real apps, audible playback, other devices or screen readers, surrounding UI, control operability, or accessibility conformance. A clear prediction never substitutes for human screen-reader review. The [A predictions and metrics](https://huggingface.co/datasets/khsruru/halo-korean-talkback/tree/9d8587cc4c698eedace80324bab96af508d053c5/results/a), per-run metrics and prediction files, and the frozen tests document this analysis.

V3 is diagnostic, not independent confirmation of broader gains: half its test targets A’s known weakness, and it has no human-adjudicated labels. An AI reviewer raised an unconfirmed hypothesis: unclear toggle names in both v3 train and test may share wording endings such as `…설정` or `…방식`, so B may have learned a naming pattern rather than how TalkBack conveys toggle state. I have not checked every item for this pattern.
