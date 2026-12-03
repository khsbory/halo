"""Build the local B-1 v3 design fixtures; --check verifies without writing."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parent
SOURCE = 'v3_source.txt'
LOCK = 'design-lock-v3.json'
FOLDERS = ('pages-v3', 'manifests-v3')
SIZES = dict(zip(range(51, 59), (14, 14, 12, 12, 12, 12, 12, 12)))
DIRECTIONS = ('enable', 'disable')
LABELS = ('clear', 'unclear')
WORDING = ('mixed', 'numeric', 'truncated')
NEAR = ('near_paraphrase_same_function', 'near_overlap_other_function')
PROVENANCE = 'synthetic_design_review_only'
NOTICE = 'Provisional synthetic design only; not observed TalkBack speech or adjudicated labels.'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def key(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text).casefold() if c.isalnum())


def digest(raw):
    return sha256(raw).hexdigest()


def read_source(path):
    return parse_source(path.read_bytes().decode('utf-8'))


def parse_source(text):
    pages, page = [], None
    design_cells = Counter()
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line or line.startswith('#'):
            continue
        where = f'{SOURCE}:{line_no}'
        fields = line.split('|')
        require(all(f and f == f.strip() and f.isprintable() for f in fields), f'{where}: invalid field')
        kind = fields[0]
        if re.fullmatch(r'@[0-9]{2}', kind):
            n = int(kind[1:])
            require(len(fields) == 2 and n in SIZES and n == 51 + len(pages), f'{where}: invalid page header')
            pid = f'tb-{n}'
            page = dict(schema_version=3, page=pid, html=f'pages-v3/{pid}.html',
                        split='train' if n < 54 else 'test', theme=fields[1],
                        provenance=PROVENANCE, notice=NOTICE, items=[])
            pages.append(page)
            continue
        require(page is not None and len(fields) == {'T': 6, 'P': 5, 'L': 6}.get(kind),
                f'{where}: invalid row')

        def add(task, action, category, subtype, intent, name, pair=None, direction=None, role=None):
            state = str(direction == 'disable').lower() if direction else None
            attrs = {'aria-pressed': state if direction and role is None else None,
                     'disabled': False, 'aria-label': None, 'text_aria_hidden': False,
                     'role': role, 'aria-checked': state if role == 'switch' else None}
            page['items'].append(dict(page=page['page'], split=page['split'], task=task,
                                      intended_action=action, category=category, subtype=subtype,
                                      design_intent=intent, reason_code=subtype, pair_id=pair,
                                      direction=direction, visible_text=name, html_attrs=attrs))

        if kind == 'T':
            _, direction, intent, task, action, name = fields
            require(direction in DIRECTIONS and intent in LABELS, f'{where}: invalid toggle design')
            cell = (page['split'], direction, intent)
            role = 'switch' if (design_cells[cell] + (direction == 'disable')) % 2 else None
            design_cells[cell] += 1
            add(task, action, 'toggle_state', 'switch' if role else 'pressed_button',
                intent, name, direction=direction, role=role)
        elif kind == 'P':
            _, task, action, clear, unclear = fields
            pair = f"{page['page']}-p{len(page['items']) + 1:02d}"
            for subtype, intent, name in zip(NEAR, LABELS, (clear, unclear)):
                add(task, action, 'near_miss', subtype, intent, name, pair=pair)
        else:
            _, task, action, subtype, intent, name = fields
            require(subtype in WORDING and intent in LABELS, f'{where}: invalid wording design')
            add(task, action, 'wording', subtype, intent, name)
    for page in pages:
        order_items(page)
    validate(pages)
    return pages


def order_items(page):
    items, pid = page['items'], page['page']
    for attempt in range(1000):
        order = sorted(range(len(items)), key=lambda i: sha256(f'B-1-v3:{pid}:{attempt}:{i}'.encode()).digest())
        rows = [items[i] for i in order]
        if not any(a['pair_id'] and a['pair_id'] == b['pair_id'] for a, b in zip(rows, rows[1:])):
            break
    else:
        raise ValueError(f'{pid}: failed to separate contrast pairs')
    for i, row in enumerate(rows, 1):
        row.update(id=f'{pid}-{i:02d}', button_id=f'btn-{i:02d}')
    page['items'] = rows


def validate(pages):
    require([p['page'] for p in pages] == [f'tb-{n}' for n in SIZES], 'invalid page inventory')
    themes, tasks, names, pairs = set(), {}, set(), defaultdict(list)
    grids, forms, labels = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for (n, size), page in zip(SIZES.items(), pages):
        pid, split = f'tb-{n}', 'train' if n < 54 else 'test'
        rows = page['items']
        require((page['split'], page['schema_version'], page['html'], page['provenance'], page['notice']) ==
                (split, 3, f'pages-v3/{pid}.html', PROVENANCE, NOTICE), f'{pid}: invalid page metadata')
        theme = key(page['theme'])
        require(theme and theme not in themes, f'{pid}: invalid or repeated theme')
        themes.add(theme)
        require(len(rows) == size and Counter(r['category'] for r in rows) == (
            {'toggle_state': size} if split == 'train' else {'toggle_state': 6, 'near_miss': 4, 'wording': 2}),
            f'{pid}: invalid category inventory')
        prev_pair = None
        for i, row in enumerate(rows, 1):
            rid = f'{pid}-{i:02d}'
            require((row['id'], row['button_id'], row['page'], row['split']) ==
                    (rid, f'btn-{i:02d}', pid, split), f'{rid}: invalid row identity')
            task, action, name = (key(row[f]) for f in ('task', 'intended_action', 'visible_text'))
            pair, category, subtype, intent, direction = (row[f] for f in
                ('pair_id', 'category', 'subtype', 'design_intent', 'direction'))
            require(task and action and name and name not in names, f'{rid}: empty text or repeated name')
            names.add(name)
            owner = (pid, pair or rid)
            require(tasks.setdefault(task, owner) == owner, f'{rid}: task repeats outside its contrast pair')
            require(intent in LABELS and row['reason_code'] == subtype, f'{rid}: invalid design metadata')
            role, pressed, checked = None, None, None
            if category == 'toggle_state':
                require(direction in DIRECTIONS and pair is None and subtype in ('switch', 'pressed_button'),
                        f'{rid}: invalid toggle metadata')
                grids[split][direction, intent] += 1
                forms[split][direction, intent, subtype] += 1
                state = 'true' if direction == 'disable' else 'false'
                if subtype == 'switch':
                    role, checked = 'switch', state
                else:
                    pressed = state
            elif category == 'near_miss':
                require(direction is None and isinstance(pair, str) and
                        re.fullmatch(fr'{pid}-p[0-9]{{2}}', pair) and pair != prev_pair and
                        subtype == NEAR[LABELS.index(intent)], f'{rid}: invalid contrast metadata')
                pairs[pair].append(row)
            else:
                require(subtype in WORDING and direction is None and pair is None, f'{rid}: invalid wording metadata')
            require(row['html_attrs'] == {'role': role, 'aria-checked': checked, 'aria-pressed': pressed,
                                         'aria-label': None, 'disabled': False, 'text_aria_hidden': False}
                    and row['html_attrs']['disabled'] is False and row['html_attrs']['text_aria_hidden'] is False,
                    f'{rid}: invalid HTML attribute mirror')
            labels[split, category][intent] += 1
            prev_pair = pair
    require(len(pairs) == 10 and all(len(rs) == 2 and {r['design_intent'] for r in rs} == set(LABELS) and
            all(rs[0][f] == rs[1][f] for f in ('task', 'intended_action', 'page', 'split')) for rs in pairs.values()),
            'invalid minimal contrast pairs')
    expected = {'train': (10, 10, 10, 10), 'test': (8, 7, 7, 8)}
    for split, counts in expected.items():
        cells = [(d, label) for d in DIRECTIONS for label in LABELS]
        require(grids[split] == dict(zip(cells, counts)), f'{split}: imbalanced toggle design')
        for d, label in cells:
            a, b = (forms[split][d, label, s] for s in ('switch', 'pressed_button'))
            require(a > 0 and b > 0 and abs(a - b) <= 1, f'{split}: imbalanced toggle markup')
    require(labels['test', 'wording'] == {'clear': 5, 'unclear': 5}, 'imbalanced wording design')


# Both controls are native buttons: clicks, keyboard activation, and accessibility
# activation share this handler. Only state changes, never the accessible name.
SCRIPT = '''document.querySelectorAll('button[aria-pressed], button[role="switch"]').forEach(button => {
  const state = button.getAttribute('role') === 'switch' ? 'aria-checked' : 'aria-pressed';
  button.addEventListener('click', () => {
    button.setAttribute(state, String(button.getAttribute(state) === 'false'));
  });
});'''


def render(page):
    buttons = []
    for row in page['items']:
        attrs = row['html_attrs']
        extra = ''.join(f' {attr}="{attrs[attr]}"' for attr in ('role', 'aria-pressed', 'aria-checked')
                        if attrs[attr] is not None)
        buttons.append(f'    <button type="button" id="{row["button_id"]}"{extra}>'
                       f'{escape(row["visible_text"])}</button>')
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
  <script>
{SCRIPT}
  </script>
</body>
</html>
'''


def check_v2_overlap(pages, manifests):
    require([p['page'] for p in manifests] == [f'tb-{n}' for n in range(31, 51)] and
            sum(len(p['items']) for p in manifests) == 240, 'invalid v2 comparison inventory')
    v2_themes = {key(p['theme']) for p in manifests}
    v2_items = [r for p in manifests for r in p['items']]
    v2_tasks = {key(r['task']) for r in v2_items}
    v2_names = {key(r['visible_text']) for r in v2_items} | {
        key(r['html_attrs']['aria-label']) for r in v2_items if r['html_attrs']['aria-label']}
    for p in pages:
        require(key(p['theme']) not in v2_themes, f"{p['page']}: theme repeats v2")
        for r in p['items']:
            require(key(r['task']) not in v2_tasks, f"{r['id']}: task repeats v2")
            require(key(r['visible_text']) not in v2_names, f"{r['id']}: name repeats v2")


def json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def outputs(source, predecessors):
    pages = parse_source(source.decode('utf-8'))
    check_v2_overlap(pages, [json.loads(raw) for raw in predecessors.values()])
    files = {}
    stats = {}
    for page in pages:
        files[page['html']] = render(page).encode('utf-8')
        files[f"manifests-v3/{page['page']}.json"] = json_bytes(page)
    for split in ('train', 'test'):
        rows = [r for p in pages if p['split'] == split for r in p['items']]
        toggles = [r for r in rows if r['category'] == 'toggle_state']
        stats[split] = dict(pages=[p['page'] for p in pages if p['split'] == split], rows=len(rows),
                           categories=dict(Counter(r['category'] for r in rows)),
                           design_intents=dict(Counter(r['design_intent'] for r in rows)),
                           toggle_by_direction={d: dict(Counter(r['design_intent'] for r in toggles
                                                               if r['direction'] == d)) for d in DIRECTIONS},
                           toggle_markup=dict(Counter(r['subtype'] for r in toggles)))
    files[LOCK] = json_bytes(dict(version=3, phase='B-1', status='provisional_design_only', notice=NOTICE,
                                 design_shift='Train: toggle-state only. Test: 50% toggle-state, '
                                 '33⅓% near-miss, 16⅔% wording; v2 overall: 50% near-miss, '
                                 '25% HTML-state, 25% wording.', splits=stats,
                                 source_sha256={SOURCE: digest(source)},
                                 v2_overlap_reference_sha256={n: digest(raw) for n, raw in predecessors.items()},
                                 files={name: digest(raw) for name, raw in files.items()}))
    return files, stats


def sync(root, files, *, check):
    for name in FOLDERS:
        folder = root / name
        require(not folder.is_symlink() and folder.resolve() == folder, f'{name}: linked output folder')
        if folder.exists():
            expected = {Path(rel).name for rel in files if rel.startswith(name + '/')}
            require({p.name for p in folder.iterdir()} <= expected, f'{name}: unexpected files')
    missing = []
    for name, raw in files.items():
        path = root / name
        require(not path.is_symlink(), f'{name}: linked output file')
        if path.exists():
            require(path.is_file() and path.read_bytes() == raw, f'{name}: output differs from design build')
        else:
            missing.append(name)
    require(not missing or not check, f'missing outputs: {", ".join(missing)}')
    require(not missing or LOCK in missing, 'locked design is missing files; refusing to modify it')
    if missing:
        for folder in FOLDERS:
            (root / folder).mkdir(exist_ok=True)
        for name in missing:  # Design lock written last.
            with (root / name).open('xb') as output:
                output.write(files[name])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='verify all local files without writing')
    args = parser.parse_args(argv)
    try:
        paths = sorted((ROOT / 'manifests-v2').glob('tb-*.json'))
        inputs = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in paths}
        source = (ROOT / SOURCE).read_bytes()
        files, stats = outputs(source, inputs)
        sync(ROOT, files, check=args.check)
        sync(ROOT, files, check=True)
        require((ROOT / SOURCE).read_bytes() == source and
                {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in paths} == inputs,
                'source or comparison inputs changed during build')
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'build_v3: {exc}\n')
    print(('Verified' if args.check else 'Built') + ' 8 pages and manifests; ' +
          ', '.join(f"{split}={values['rows']}" for split, values in stats.items()) +
          '; provisional design only.')


if __name__ == '__main__':
    main()
