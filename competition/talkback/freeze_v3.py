"""Seal the recorded v3 TalkBack captions and unanimous labels on CPU."""
import argparse
from collections import Counter
import json
from pathlib import Path

from baseline_data import LABEL, check, jsonl_bytes, sha
import build_v3
from freeze_v2 import join_evidence, read_jsonl, regular, verify_outputs, write_new

ROOT = build_v3.ROOT
CAPTURE = 'captures/utterances-v3.jsonl'
JUDGE = 'second_judge_claude_v3.jsonl'
SEAL = 'seal-v3.json'
PREDECESSORS = {
    'frozen-v1': ('seal.json', ('train.jsonl', 'val.jsonl', 'test.jsonl', 'prompt.txt', 'few-shot.jsonl')),
    'frozen-v2': ('seal-v2.json', ('train.jsonl', 'val.jsonl', 'test.jsonl')),
}


def freeze(root, source=None, *, verify_only=False, dry_run=False):
    root = root.resolve(strict=True)
    local, out = root/CAPTURE, root/'frozen-v3'
    for path in (local.parent, local, out):
        check(path.resolve() == path and not path.is_symlink(), f'{path.name}: linked output path')
    check(not (verify_only and dry_run), 'choose check or dry run')
    check(source is not None or verify_only, 'an explicit capture source is required')
    source = source.absolute() if source is not None else local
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

    previous = {}
    for folder, (seal_name, names) in PREDECESSORS.items():
        directory = root/folder
        raw = read(directory/seal_name)
        seal = json.loads(raw)
        expected = set(names)
        check(set(seal['files']) == expected and {p.name for p in directory.iterdir()} == expected | {seal_name},
              f'unexpected {folder} inventory')
        actual = {name: sha(read(directory/name)) for name in names}
        check(actual == seal['files'], f'{folder} hash mismatch')
        if folder == 'frozen-v2':
            check(seal['frozen_v1'] == previous['frozen-v1'], 'frozen-v2 predecessor link mismatch')
        previous[folder] = {**actual, seal_name: sha(raw)}

    # Rebuild locked artifacts in memory against the v2 comparison manifests.
    refs = {f'manifests-v2/tb-{n}.json': read(root/f'manifests-v2/tb-{n}.json') for n in range(31, 51)}
    design = read(root/build_v3.SOURCE)
    fixtures, stats = build_v3.outputs(design, refs)
    for folder in build_v3.FOLDERS:
        check({p.name for p in (root/folder).iterdir()} ==
              {Path(name).name for name in fixtures if name.startswith(folder + '/')},
              f'{folder}: unexpected or missing fixture files')
    for name, raw in fixtures.items():
        check(read(root/name) == raw, f'{name}: differs from design build')
    items = [row for name, raw in sorted(fixtures.items()) if name.startswith('manifests-v3/')
             for row in json.loads(raw)['items']]
    judge = read(root/JUDGE)
    joined, summary = join_evidence(items, read_jsonl(capture), read_jsonl(judge), [], {})
    check(not joined.pop('val'), 'unexpected validation rows')
    by_id = {row['id']: row for row in items}
    for rows in joined.values():
        for row in rows:
            row.update({key: by_id[row['id']][key] for key in ('direction', 'pair_id')})
    counts = {s: len(rs) for s, rs in joined.items()}
    labels = {s: dict(Counter(r['label'] for r in rs)) for s, rs in joined.items()}
    check(counts == {'train': 40, 'test': 60} and counts == {s: v['rows'] for s, v in stats.items()},
          'unexpected split counts')
    check(labels == {s: {LABEL[k]: v for k, v in stats[s]['design_intents'].items()} for s in stats},
          'unexpected split labels')
    files = {f'{s}.jsonl': jsonl_bytes(rs) for s, rs in joined.items()}
    summary.update(version=3, capture_rows=len(items), split_counts=counts, split_labels=labels,
                   split_label_sources={s: dict(Counter(r['label_source'] for r in rs)) for s, rs in joined.items()},
                   split_categories={s: v['categories'] for s, v in stats.items()},
                   capture_method='talkback_caption', human_adjudications=0,
                   files={name: sha(raw) for name, raw in files.items()},
                   inputs={CAPTURE: sha(capture), JUDGE: sha(judge), build_v3.SOURCE: sha(design),
                           **{name: sha(raw) for name, raw in {**refs, **fixtures}.items()}},
                   predecessors=previous)
    files[SEAL] = build_v3.json_bytes(summary)

    verify_inputs()
    if out.exists() or verify_only:
        verify_outputs(out, files)
        check(local.exists(), 'existing freeze has no local capture')
    elif not dry_run:
        if not local.exists():
            local.parent.mkdir(exist_ok=True)
            write_new(local, capture)
        check(read(local) == capture, 'local capture readback differs')
        out.mkdir()
        for name, raw in files.items():  # Seal last: partial publication is not valid.
            write_new(out/name, raw)
        verify_outputs(out, files)
    verify_inputs()
    return summary


def main(argv=None, *, root=ROOT):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='path to original caption file, required unless checking')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='reassemble and verify existing seal without writing')
    mode.add_argument('--dry-run', action='store_true', help='validate evidence and calculate hashes without writing')
    args = parser.parse_args(argv)
    if not (args.source or args.check):
        parser.error('--source is required unless using --check')
    try:
        seal = freeze(root, args.source, verify_only=args.check, dry_run=args.dry_run)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f'freeze_v3: {exc}\n')
    fields = ('agreement', 'capture_rows', 'split_counts', 'split_labels', 'split_label_sources',
              'split_categories', 'files')
    print(json.dumps(dict(mode='dry-run' if args.dry_run else 'check' if args.check else 'seal',
                          **{k: seal[k] for k in fields}, capture_sha256=seal['inputs'][CAPTURE],
                          seal_sha256=sha(build_v3.json_bytes(seal))), ensure_ascii=False))


if __name__ == '__main__':
    main()
