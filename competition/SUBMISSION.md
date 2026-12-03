# Korean TalkBack control clarity with Halo Gemma LoRA

**Track:** `ft-gemma` · **Team lead:** @khsbory · **Judged branch:** [competition](https://github.com/khsbory/halo/tree/competition)

I fine-tuned `google/gemma-4-26B-A4B-it` with Halo completion-only SFT and LoRA to predict whether a Korean task and its TalkBack caption identify the needed action before activation. I used synthetic HTML controls and on-device captions, and kept evaluation rows out of training. AI agents helped develop the code.

**Result.** Experiment A missed its prespecified target. B is a separate, targeted diagnostic follow-up. On its frozen diagnostic test, original adapters averaged **97.22%** exact-label accuracy across the training seeds, versus **68.33%** for the zero-shot base across the original evaluation and two serial follow-ups in one additional job. These were not independent paired jobs. Half of the diagnostic test targets a previously observed weakness, and its labels have no human adjudication. A public-artifact evaluation reproduced the selected original adapter's outputs; clean-checkout retraining was not bitwise identical.

**Reproduce.** In the Halo environment on an H200, run the `run.command` in [submission.yaml](submission.yaml) from the repository root:

```sh
python -B competition/talkback/judge_eval.py \
  --dataset khsruru/halo-korean-talkback@b69765da4d1746d771876502c9e4e954cf636ced \
  --adapter khsruru/halo-gemma-korean-talkback@a2e72926010ca17680e12cd53c9fe21edca560da \
  --out /tmp/halo-talkback-b42-eval.json
```

Omit `--adapter` for the zero-shot base; see the [manifest](submission.yaml) for the other adapters and [dataset generation](talkback/DATA_GENERATION.md) for fixture sources and seals. [Full writeup](https://halo-korean-talkback-insights.lovable.app/).

**Reused:** [Halo](https://github.com/whitecircle/halo) and [Google Gemma](https://huggingface.co/google/gemma-4-26B-A4B-it). **Platforms:** Modal (GPU runs), Lovable (writeup), and Hugging Face (artifacts).

**Limits:** Synthetic captions, not real-app usability, operability, general screen-reader behavior, or accessibility conformance. A clear prediction never replaces a human review.

## Acknowledgment

GitHub handle: khsbory

Date: 2026-12-04

I confirm my acceptance into Halo and that I read the Terms and branch README, understand the December 10, 23:59 CET cutoff and that later GitHub or Hugging Face pushes do not count, installed the recording app on the selected private repository and understand its approximately 30-minute no-reply logging, and understand that the final public fork with both submission files constitutes the entry and that both public code and a public writeup are required for a prize.
