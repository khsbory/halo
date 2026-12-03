# TalkBack dataset generation

This artifact is for the White Circle Halo Competition. The full frozen train, validation and test rows are in the [Hugging Face dataset](https://huggingface.co/datasets/khsruru/halo-korean-talkback). Use the exact revision in `finetune.dataset` in the [submission manifest](../submission.yaml). The Git checkout contains the generators, authored fixture inputs and SHA-256 seals, not a second copy of the dataset.

| Stage | Inputs and implementation |
|---|---|
| v1 fixtures and split | [`source/`](source/) → [`generate_fixtures.py`](generate_fixtures.py) → synthetic HTML and per-page manifests. [`baseline_data.py`](baseline_data.py) joins the evidence, selects few-shot rows from training and seals the split. |
| v2 fixtures and split | [`v2_train.txt`](v2_train.txt), [`v2_test.txt`](v2_test.txt) and the locked v1 prompt → [`build_v2.py`](build_v2.py) → HTML, manifests and the training-only eight-example selection. [`freeze_v2.py`](freeze_v2.py) joins the evidence and checks the v1 predecessor. |
| v3 diagnostic fixtures and split | [`v3_source.txt`](v3_source.txt) and the v2 comparison manifests → [`build_v3.py`](build_v3.py) → HTML, manifests and a design lock. [`freeze_v3.py`](freeze_v3.py) requires unanimous labels and checks both predecessor seals. |

The HTML simulates controls; it does not simulate TalkBack output. The dataset uses displayed TalkBack speech captions recorded on a device, not audio, logcat, or labels inferred from HTML. Fixture design labels were compared with independent judgments from Claude Opus 5.5 in Claude Code. Human decisions resolved v1/v2 disagreements; v3 had none and was not human-adjudicated. The Python sealers join recorded evidence; they do not call a model or re-label examples. [`train_public.py`](train_public.py) consumes the resulting frozen rows and checks their hashes; it does not generate them.

## Rebuild the public fixtures

From the repository root, on Linux, copy the tooling to a fresh scratch directory. Set `FROZEN_DATASET` to an absolute directory holding a downloaded snapshot of the pinned public dataset. Use Python 3.12 or newer; no third-party Python packages are needed for the builders or tests.

```sh
scratch=$(mktemp -d)
mkdir -p "$scratch/competition"
cp -R competition/talkback "$scratch/competition/"
cd "$scratch/competition/talkback"
for version in v1 v2 v3; do
    cp "$FROZEN_DATASET/frozen-$version/"*.jsonl "frozen-$version/"
done
cp "$FROZEN_DATASET/frozen-v1/prompt.txt" frozen-v1/
python -B generate_fixtures.py
python -B build_v2.py
python -B build_v3.py
python -B generate_fixtures.py --check
python -B build_v2.py --check
python -B build_v3.py --check
python -B -m unittest discover -s . -p 'test_*.py' -v
```

The checked-in seal JSON files list the digests of the frozen outputs under `files`. The v1 seal also pins the generated `manifests/`; the v2 and v3 seals pin the generated artifacts and their source inputs under `inputs`. They retain the recorded evidence digests without including the evidence itself.

## Replay the original evidence join

Byte-exact resealing requires the original caption JSONL files (`captures/utterances.jsonl`, `captures/utterances-v2.jsonl`, `captures/utterances-v3.jsonl`), the corresponding `second_judge_claude*.jsonl` votes and `human_adjudication*.jsonl` v1/v2 decisions. These original collection and adjudication records are not in the public Git tree or required for the frozen-data training or scoring commands. Do not substitute browser labels or fresh model responses and call it an original reseal.

With those exact inputs placed at the stated paths in the scratch copy above, `python -B baseline_data.py`, `python -B freeze_v2.py --check`, and `python -B freeze_v3.py --check` recompute and verify the existing seals. The public tests exercise sealing with synthetic evidence without requiring these original records.
