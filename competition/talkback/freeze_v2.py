"""Verify the recorded TalkBack v2 evidence and seal it without model execution."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re

from baseline_data import LABEL, check, jsonl_bytes, sha
import build_v2

ROOT = Path(__file__).resolve().parent
CAPTURE = 'captures/utterances-v2.jsonl'
JUDGE = 'second_judge_claude_v2.jsonl'
HUMAN = 'human_adjudication_v2.jsonl'
VOTES = ('split', 'task', 'utterance', 'design', 'claude')
APPROVED = {
    'tb-31-09': 'clear', 'tb-32-04': 'clear', 'tb-33-01': 'clear',
    'tb-34-03': 'clear', 'tb-35-02': 'unclear', 'tb-35-04': 'clear',
    'tb-37-12': 'clear', 'tb-39-12': 'clear', 'tb-44-12': 'clear',
    'tb-46-12': 'clear', 'tb-50-06': 'clear',
}


def keyed(rows, key, name):
    result = {key(row): row for row in rows}
    check(len(result) == len(rows), f'duplicate {name} key')
    return result


def join_evidence(items, captures, judges, humans, approved):
    caps = keyed(captures, lambda r: (r['page_id'], r['button_id']), 'capture')
    keys = keyed(items, lambda r: (r['page'], r['button_id']), 'manifest button')
    ids = keyed(items, lambda r: r['id'], 'manifest ID')
    votes = keyed(judges, lambda r: r['id'], 'judge')
    decisions = keyed(humans, lambda r: r['id'], 'human')
    check(caps.keys() == keys.keys(), 'capture keys do not match manifest buttons')
    check(votes.keys() == ids.keys(), 'judge IDs do not match manifest IDs')
    disagreements = {i for i, vote in votes.items() if vote['design'] != vote['claude']}
    check(disagreements == decisions.keys() == approved.keys(), 'disagreement IDs do not match approved adjudications')
    rows = {split: [] for split in ('train', 'val', 'test')}
    observed = set()
    for i, item in ids.items():
        c = caps[item['page'], item['button_id']]
        j = votes[i]
        ts = c['focus_ts']
        check(isinstance(ts, str) and re.fullmatch(r'[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}', ts),
              f'{i}: invalid focus timestamp shape')
        try:
            datetime.strptime('2000-' + ts, '%Y-%m-%d %H:%M:%S.%f')
        except ValueError:
            raise ValueError(f'{i}: invalid focus timestamp') from None
        speech = c['utterance']
        check(c['method'] == 'talkback_caption' and c['talkback_version'] == '16.2.00.12'
              and c['capture_note'] == '' and isinstance(speech, str) and speech.strip(),
              f'{i}: invalid caption evidence')
        split, task, design = (item[k] for k in ('split', 'task', 'design_intent'))
        check((j['split'], j['task'], j['utterance'], j['design']) == (split, task, speech, design)
              and design in LABEL and j['claude'] in LABEL, f'{i}: judge mismatch')
        label, source = design, 'design+claude'
        if i in decisions:
            h = decisions[i]
            check(all(h[k] == j[k] for k in VOTES), f'{i}: human mismatch')
            check(h['final'] == approved[i] and h['final'] in LABEL and isinstance(h['note'], str)
                  and h['note'].strip(), f'{i}: human final or note mismatch')
            label, source = h['final'], 'human'
        check((task, speech) not in observed, f'{i}: duplicate observed input')
        observed.add((task, speech))
        rows[split].append(dict(id=i, task=task, utterance=speech, label=LABEL[label],
                                reason_code=item['reason_code'], page=item['page'], split=split,
                                source=c['method'], label_source=source, category=item['category'],
                                subtype=item['subtype']))
    return rows, dict(agreement=dict(agree=len(items)-len(disagreements), disagree=len(disagreements)))


def regular(path):
    return path.is_file() and path.resolve() == path


def read_jsonl(raw):
    return [json.loads(line) for line in raw.decode('utf-8-sig').splitlines() if line.strip()]


def verify_outputs(out, files):
    check(out.is_dir() and out.resolve() == out and {p.name for p in out.iterdir()} == files.keys()
          and all(regular(out/name) and (out/name).read_bytes() == raw for name, raw in files.items()),
          'existing freeze differs or is incomplete; never overwrite it')


def write_new(path, raw):
    with path.open('xb') as f:
        f.write(raw)
    check(path.read_bytes() == raw, f'{path.name}: readback differs')


def freeze(root, source=None, *, verify_only=False, approved=None):
    root = root.resolve(strict=True)
    local = root/CAPTURE
    out = root/'frozen-v2'
    check(local.parent.resolve() == local.parent and local.resolve() == local, 'linked local capture path')
    check(out.resolve() == out, 'linked freeze path')
    check(source is not None or verify_only, 'creation requires an explicit capture source')
    source = source.resolve(strict=True) if source is not None else local
    snapshots = {}

    def read(path):
        if path not in snapshots:
            check(regular(path), f'{path.name}: missing or linked input file')
            snapshots[path] = path.read_bytes()
        return snapshots[path]

    def verify_inputs():
        for path, raw in snapshots.items():
            check(regular(path) and path.read_bytes() == raw, f'{path.name}: input changed during freeze')

    capture = read(source)
    if local.exists():
        check(read(local) == capture, 'local capture differs from source; never overwrite it')
    else:
        check(not verify_only, 'local capture missing')

    old = root/'frozen-v1'
    old_seal = read(old/'seal.json')
    old_files = json.loads(old_seal)['files']
    check(old_files.keys() == {'train.jsonl', 'val.jsonl', 'test.jsonl', 'prompt.txt', 'few-shot.jsonl'},
          'unexpected frozen-v1 inventory')
    check({p.name for p in old.iterdir()} == old_files.keys() | {'seal.json'}, 'unexpected frozen-v1 files')
    check(all(sha(read(old/name)) == digest for name, digest in old_files.items()), 'frozen-v1 hash mismatch')

    sources = {name: read(root/name) for name in build_v2.SOURCES}
    expected, counts = build_v2.build_outputs(sources, old_files['prompt.txt'])
    for folder in ('pages-v2', 'manifests-v2'):
        check({p.name for p in (root/folder).iterdir()} ==
              {Path(name).name for name in expected if name.startswith(folder + '/')},
              f'{folder}: unexpected or missing fixture files')
    fixtures = {name: read(root/name) for name in expected}
    check(fixtures == expected, 'v2 fixtures differ from source build or locked prompt')
    items = [i for name, raw in sorted(fixtures.items()) if name.startswith('manifests-v2/')
             for i in json.loads(raw)['items']]
    judge_raw, human_raw = read(root/JUDGE), read(root/HUMAN)
    rows, seal = join_evidence(items, read_jsonl(capture), read_jsonl(judge_raw), read_jsonl(human_raw),
                               APPROVED if approved is None else approved)
    check({split: len(items) for split, items in rows.items()} == counts, 'unexpected split counts')
    files = {f'{split}.jsonl': jsonl_bytes(items) for split, items in rows.items()}
    lock = json.loads(fixtures['few8-v2.json'])
    train = {r['id']: r for r in rows['train']}
    few_ids = lock['ids']
    seal.update(version=2, split_counts=counts,
                split_labels={s: dict(Counter(r['label'] for r in rs)) for s, rs in rows.items()},
                split_label_sources={s: dict(Counter(r['label_source'] for r in rs)) for s, rs in rows.items()},
                capture_rows=len(items),
                files={name: sha(raw) for name, raw in files.items()},
                inputs={CAPTURE: sha(capture), JUDGE: sha(judge_raw), HUMAN: sha(human_raw),
                        **{name: sha(raw) for name, raw in sources.items()},
                        **{name: sha(raw) for name, raw in fixtures.items()},
                        'frozen-v1/prompt.txt': old_files['prompt.txt']},
                frozen_v1=dict(old_files, **{'seal.json': sha(old_seal)}),
                few_shot_ids=few_ids,
                few_shot_final_labels=dict(Counter(train[i]['label'] for i in few_ids)))
    files['seal-v2.json'] = build_v2.json_bytes(seal)

    verify_inputs()
    if out.exists() or verify_only:
        verify_outputs(out, files)
    if not local.exists():
        local.parent.mkdir(exist_ok=True)
        write_new(local, capture)
    check(read(local) == capture, 'local capture readback differs')
    if not out.exists():
        out.mkdir()
        # Write the seal last; an interrupted freeze is never mistaken for a valid one.
        for name, raw in files.items():
            write_new(out/name, raw)
            (out/name).chmod(0o444)
    verify_outputs(out, files)
    verify_inputs()
    return seal


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='path to original capture (required for creation)')
    parser.add_argument('--check', action='store_true', help='verify existing freeze without writing')
    args = parser.parse_args(argv)
    if not (args.source or args.check):
        parser.error('--source is required unless using --check')
    try:
        seal = freeze(ROOT, args.source, verify_only=args.check)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f'freeze_v2: {exc}\n')
    fields = ('agreement', 'split_counts', 'split_labels', 'split_label_sources', 'files', 'few_shot_final_labels')
    print(json.dumps({**{k: seal[k] for k in fields}, 'capture_sha256': seal['inputs'][CAPTURE],
                      'seal_sha256': sha((ROOT/'frozen-v2/seal-v2.json').read_bytes())}, ensure_ascii=False))


if __name__ == '__main__':
    main()
