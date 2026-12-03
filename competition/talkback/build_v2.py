"""Build local Halo v2 fixtures, or verify existing outputs with --check.

Run with python -B build_v2.py. The two source files are read-only inputs.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parent
SOURCES = {'v2_train.txt': range(31, 43), 'v2_test.txt': range(43, 51)}
STATES = {'pressed_on', 'pressed_off', 'disabled', 'unnamed', 'mismatch'}
WORDING = {'mixed', 'numeric', 'truncated'}
NEAR_REASONS = {'clear': 'near_paraphrase_same_function',
                'unclear': 'near_overlap_other_function'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def split_for(number):
    return 'train' if number <= 40 else 'val' if number <= 42 else 'test'


def html_attrs(subtype, label):
    return {'aria-pressed': {'pressed_on': 'true', 'pressed_off': 'false'}.get(subtype),
            'disabled': subtype == 'disabled', 'aria-label': label or None,
            'text_aria_hidden': subtype == 'unnamed'}


def parse_source(filename, text):
    """Parse a source string; preserve exact authored text and reject malformed rows."""
    pages, page, seen = [], None, set()
    for line_no, line in enumerate(text.splitlines(), 1):
        where = f'{filename}:{line_no}'
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        fields = line.split('|')
        kind = fields[0]
        require(all(value == value.strip() and not re.search(r'[\x00-\x1f\x7f]', value)
                    for value in fields), f'{where}: surrounding whitespace or control character')
        if re.fullmatch(r'@[0-9]{2}', kind):
            require(len(fields) == 2 and fields[1], f'{where}: expected @NN|theme')
            number = int(kind[1:])
            require(number in SOURCES[filename] and number not in seen,
                    f'{where}: duplicate or out-of-range page')
            seen.add(number)
            pid = f'tb-{number:02d}'
            page = dict(schema_version=2, page=pid, html=f'pages-v2/{pid}.html',
                        split=split_for(number), theme=fields[1],
                        provenance='synthetic_design_review_only',
                        notice='Synthetic design metadata only; not observed TalkBack speech or adjudicated labels.',
                        items=[])
            pages.append(page)
            continue
        require(page is not None, f'{where}: expected page header first')
        require(len(fields) == {'P': 5, 'S': 7, 'L': 6}.get(kind), f'{where}: malformed row')
        _, task, action, *rest = fields
        require(task and action, f'{where}: task and intended action required')

        def add(category, subtype, visible, intent, reason, pair=None, label=None):
            require(visible and intent in NEAR_REASONS, f'{where}: invalid text or design intent')
            page['items'].append(dict(page=page['page'], split=page['split'], task=task,
                                      intended_action=action, category=category, subtype=subtype,
                                      design_intent=intent, reason_code=reason, pair_id=pair,
                                      visible_text=visible, html_attrs=html_attrs(subtype, label)))

        if kind == 'P':
            pair = f"{page['page']}-p{len(page['items']) + 1:02d}"
            for intent, visible in zip(NEAR_REASONS, rest):
                reason = NEAR_REASONS[intent]
                add('near_miss', reason, visible, intent, reason, pair)
        elif kind == 'S':
            subtype, visible, label, intent = rest
            require(subtype in STATES and bool(label) == (subtype == 'mismatch'),
                    f'{where}: invalid state or aria label')
            require(subtype != 'mismatch' or label != visible, f'{where}: mismatch names must differ')
            require(subtype != 'unnamed' or intent == 'unclear', f'{where}: unnamed must be unclear')
            add('html_state', subtype, visible, intent, subtype, label=label)
        else:
            subtype, visible, intent = rest
            require(subtype in WORDING, f'{where}: invalid wording subtype')
            add('wording', subtype, visible, intent, subtype)
    for page in pages:
        order_buttons(page)
    return pages


def order_buttons(page):
    items = page['items']
    for attempt in range(1000):
        def rank(index):
            return sha256(f"halo-v2:{page['page']}:{attempt}:{index}".encode('ascii')).digest()

        ordered = [items[i] for i in sorted(range(len(items)), key=rank)]
        if not any(a['pair_id'] and a['pair_id'] == b['pair_id'] for a, b in zip(ordered, ordered[1:])):
            break
    else:
        raise ValueError(f"{page['page']}: cannot separate paired buttons")
    page['items'] = ordered
    for index, item in enumerate(ordered, 1):
        item.update(id=f"{page['page']}-{index:02d}", button_id=f'btn-{index:02d}')


def text_key(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text).casefold() if c.isalnum())


def validate_manifests(pages):
    expected = {f'tb-{n:02d}': n for n in range(31, 51)}
    require(Counter(p['page'] for p in pages) == Counter(expected.keys()), 'incorrect page inventory')
    counts, categories = Counter(), Counter()
    tasks, pairs = {}, defaultdict(list)
    for page in pages:
        pid = page['page']
        n = expected[pid]
        split = split_for(n)
        items = page['items']
        size = 10 if 41 <= n <= 42 else 13 if 43 <= n <= 46 else 12
        require(page['schema_version'] == 2 and page['split'] == split
                and page['html'] == f'pages-v2/{pid}.html', f'{pid}: incorrect manifest metadata')
        require(len(items) == size, f'{pid}: expected {size} buttons')
        counts[split] += size
        prev_pair = None
        for index, row in enumerate(items, 1):
            rid = f'{pid}-{index:02d}'
            require((row['id'], row['button_id'], row['page'], row['split']) ==
                    (rid, f'btn-{index:02d}', pid, split), f'{rid}: invalid item identity')
            key = text_key(row['task'])
            require(key and tasks.setdefault(key, split) == split, f'{rid}: task reused across splits or empty')
            intent, category, subtype = (row[k] for k in ('design_intent', 'category', 'subtype'))
            pair, attrs = row['pair_id'], row['html_attrs']
            require(intent in NEAR_REASONS, f'{rid}: invalid design intent')
            require(row['reason_code'] == subtype, f'{rid}: invalid reason code')
            if category == 'near_miss':
                require(subtype == NEAR_REASONS[intent], f'{rid}: invalid near-miss reason')
                require(isinstance(pair, str) and re.fullmatch(fr'{pid}-p[0-9]{{2}}', pair)
                        and pair != prev_pair, f'{rid}: invalid pair identity or adjacent pair')
                pairs[pair].append(row)
            else:
                allowed = {'html_state': STATES, 'wording': WORDING}
                require(subtype in allowed.get(category, ()) and pair is None,
                        f'{rid}: invalid category, subtype, or pair')
            label = attrs.get('aria-label')
            require(type(attrs.get('disabled')) is bool and type(attrs.get('text_aria_hidden')) is bool
                    and attrs == html_attrs(subtype, label), f'{rid}: incorrect HTML attribute mirror')
            require((isinstance(label, str) and bool(label) and label != row['visible_text'])
                    if subtype == 'mismatch' else label is None, f'{rid}: incorrect aria-label')
            require(subtype != 'unnamed' or intent == 'unclear', f'{rid}: unnamed must be unclear')
            categories[category] += 1
            prev_pair = pair
    for pair, rows in pairs.items():
        require(len(rows) == 2 and {row['design_intent'] for row in rows} == set(NEAR_REASONS),
                f'{pair}: expected one row of each direction')
        for field in ('task', 'intended_action', 'page', 'split'):
            require(rows[0][field] == rows[1][field], f'{pair}: variants disagree on {field}')
        require(text_key(rows[0]['visible_text']) != text_key(rows[1]['visible_text']),
                f'{pair}: variants have the same name')
    require(len(pairs) == 60 and categories == {'near_miss': 120, 'html_state': 60, 'wording': 60},
            f'incorrect category inventory: {dict(categories)}')
    return dict(counts)


def render(page):
    buttons = []
    for item in page['items']:
        attrs = item['html_attrs']
        tag = f'<button type="button" id="{escape(item["button_id"])}"'
        if attrs['aria-pressed'] is not None:
            tag += f' aria-pressed="{escape(attrs["aria-pressed"])}"'
        if attrs['disabled']:
            tag += ' disabled'
        if attrs['aria-label'] is not None:
            tag += f' aria-label="{escape(attrs["aria-label"])}"'
        visible = escape(item['visible_text'])
        if attrs['text_aria_hidden']:
            visible = f'<span aria-hidden="true">{visible}</span>'
        buttons.append(f'    {tag}>{visible}</button>')
    content = '\n'.join(buttons)
    return f'''<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>합성 버튼 연습</title>
  <style>
    body {{ margin: 1rem auto; padding: 0 1rem; max-width: 42rem; font: 1rem/1.5 system-ui, sans-serif; }}
    main {{ display: grid; gap: .65rem; }}
    button {{ min-height: 48px; padding: .5rem .75rem; font: inherit; text-align: start; }}
    button:focus-visible {{ outline: 3px solid currentColor; outline-offset: 2px; }}
  </style>
</head>
<body>
  <h1>합성 버튼 연습</h1>
  <main>
{content}
  </main>
</body>
</html>
'''


def json_bytes(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False) + '\n').encode('utf-8')


def select_few(pages):
    train = sorted((row for page in pages if page['split'] == 'train' for row in page['items']),
                   key=lambda row: sha256(f"halo-few8:{row['id']}".encode('ascii')).digest())
    used, ids = set(), []
    for near in (True, False, True, False):
        for intent in ('clear', 'unclear'):
            candidate = next((row for row in train if row['design_intent'] == intent
                              and (row['category'] == 'near_miss') == near
                              and text_key(row['task']) not in used), None)
            require(candidate is not None, f'not enough distinct train tasks for few8 ({intent}, near={near})')
            used.add(text_key(candidate['task']))
            ids.append(candidate['id'])
    # Avoid an alternating class pattern in the fixed example order.
    return sorted(ids, key=lambda rid: sha256(f'halo-few8-order:{rid}'.encode('ascii')).digest())


def build_outputs(sources, prompt_hash):
    require(set(sources) == set(SOURCES), 'expected both v2 source files')
    require(re.fullmatch('[0-9a-f]{64}', prompt_hash), 'invalid frozen prompt hash')
    pages = sorted((page for name in SOURCES for page in parse_source(name, sources[name].decode('utf-8'))),
                   key=lambda page: page['page'])
    counts = validate_manifests(pages)
    outputs = {}
    for page in pages:
        outputs[page['html']] = render(page).encode('utf-8')
        outputs[f"manifests-v2/{page['page']}.json"] = json_bytes(page)
    outputs['few8-v2.json'] = json_bytes(dict(
        ids=select_few(pages),
        source_sha256={name: sha256(sources[name]).hexdigest() for name in SOURCES},
        prompt_sha256=prompt_hash,
    ))
    return outputs, counts


def sync_outputs(root, outputs, *, check):
    """Verify all existing files before writing; never replace an existing lock or artifact."""
    folders = ('pages-v2', 'manifests-v2')
    for folder in folders:
        path = root / folder
        require(path.resolve() == path, f'{folder}: linked output directory')
        if path.exists():
            expected = {Path(name).name for name in outputs if name.startswith(folder + '/')}
            require({entry.name for entry in path.iterdir()} <= expected, f'{folder}: unexpected output files')
    missing = []
    for name, expected in outputs.items():
        path = root / name
        require(not path.is_symlink(), f'{name}: linked output')
        if path.exists():
            require(path.is_file() and path.read_bytes() == expected, f'{name}: output differs from current build')
        else:
            missing.append(path)
    require(not check or not missing, f'missing outputs: {", ".join(p.name for p in missing)}')
    if not check:
        for folder in folders:
            (root / folder).mkdir(exist_ok=True)
        for path in missing:
            with path.open('xb') as target:
                target.write(outputs[path.relative_to(root).as_posix()])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='verify all outputs without writing')
    args = parser.parse_args(argv)
    try:
        missing = [name for name in SOURCES if not (ROOT / name).is_file()]
        require(not missing, f'missing source files: {", ".join(missing)}')
        sources = {name: (ROOT / name).read_bytes() for name in SOURCES}
        seal_path = ROOT / 'frozen-v1/seal.json'
        prompt_path = ROOT / 'frozen-v1/prompt.txt'
        seal = seal_path.read_bytes()
        prompt_hash = sha256(prompt_path.read_bytes()).hexdigest()
        require(prompt_hash == json.loads(seal).get('files', {}).get('prompt.txt'),
                'frozen-v1 prompt does not match seal')
        outputs, counts = build_outputs(sources, prompt_hash)
        sync_outputs(ROOT, outputs, check=args.check)
        require(seal_path.read_bytes() == seal and sha256(prompt_path.read_bytes()).hexdigest() == prompt_hash,
                'frozen-v1 seal or prompt changed during build')
        require(all((ROOT / name).read_bytes() == raw for name, raw in sources.items()),
                'v2 source bytes changed during build')
    except (ValueError, OSError) as exc:
        parser.exit(1, f'build_v2: {exc}\n')
    verb = 'Verified' if args.check else 'Built'
    print(f'{verb} 20 pages, 20 manifests and few8-v2.json: {counts}; frozen-v1 seal and prompt unchanged.')


if __name__ == '__main__':
    main()
