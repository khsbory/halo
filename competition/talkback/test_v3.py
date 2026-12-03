"""Offline B-1 v3 dataset acceptance tests."""
from collections import Counter
from contextlib import redirect_stderr
from copy import deepcopy
from html.parser import HTMLParser
import importlib.util
from io import StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch


def builder():
    if importlib.util.find_spec('build_v3') is None:
        raise AssertionError('B-1 v3 builder is not implemented')
    import build_v3
    return build_v3


class DOM(HTMLParser):
    def __init__(self, raw):
        super().__init__()
        self.buttons = []
        self.tags = []
        self.button = None
        self.feed(raw.decode('utf-8'))
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, attrs))
        if tag == 'button':
            self.button = (attrs, [])
            self.buttons.append(self.button)

    def handle_data(self, data):
        if self.button:
            self.button[1].append(data)

    def handle_endtag(self, tag):
        if tag == 'button':
            self.button = None


class V3Tests(unittest.TestCase):
    @classmethod
    def artifacts(cls):
        b = builder()
        inputs = {p.relative_to(b.ROOT).as_posix(): p.read_bytes()
                  for p in sorted((b.ROOT / 'manifests-v2').glob('tb-*.json'))}
        return b.outputs((b.ROOT / b.SOURCE).read_bytes(), inputs)[0]

    def test_authored_inventory_and_balance(self):
        b = builder()
        pages = b.read_source(b.ROOT / 'v3_source.txt')
        self.assertEqual([(p['page'], p['split'], len(p['items'])) for p in pages],
                         [(f'tb-{n}', 'train' if n < 54 else 'test', size)
                          for n, size in enumerate((14, 14, 12, 12, 12, 12, 12, 12), 51)])
        for split, expected in [('train', {'toggle_state': 40}),
                                ('test', {'toggle_state': 30, 'near_miss': 20, 'wording': 10})]:
            items = [r for p in pages if p['split'] == split for r in p['items']]
            self.assertEqual(Counter(r['category'] for r in items), expected)
            grid = Counter((r['direction'], r['design_intent']) for r in items if r['category'] == 'toggle_state')
            self.assertEqual(grid, {('enable', 'clear'): 10, ('enable', 'unclear'): 10,
                                    ('disable', 'clear'): 10, ('disable', 'unclear'): 10} if split == 'train'
                             else {('enable', 'clear'): 8, ('enable', 'unclear'): 7,
                                   ('disable', 'clear'): 7, ('disable', 'unclear'): 8})

    def test_html_name_and_state_match_manifest_without_design_fields(self):
        files = self.artifacts()
        for path, raw in files.items():
            if not path.startswith('manifests-v3/'):
                continue
            with self.subTest(path=path):
                manifest = json.loads(raw)
                html = files[manifest['html']]
                dom = DOM(html)
                self.assertEqual([a for t, a in dom.tags if t == 'html'], [[('lang', 'ko')]])
                self.assertEqual(len(dom.buttons), len(manifest['items']))
                self.assertTrue(all(t in {'html', 'head', 'meta', 'title', 'style', 'body', 'h1', 'main',
                                          'button', 'script'} for t, a in dom.tags))
                for row, (attrs, text) in zip(manifest['items'], dom.buttons):
                    self.assertEqual(''.join(text), row['visible_text'])
                    expected = [('type', 'button'), ('id', row['button_id'])]
                    initial = 'true' if row['direction'] == 'disable' else 'false'
                    if row['subtype'] == 'switch':
                        expected += [('role', 'switch'), ('aria-checked', initial)]
                    elif row['subtype'] == 'pressed_button':
                        expected += [('aria-pressed', initial)]
                    self.assertEqual(attrs, expected)
                    self.assertNotIn(row['task'].encode(), html)
                for marker in ('design_intent', 'near_miss', 'unclear', 'utterance', 'data-', manifest['page']):
                    self.assertNotIn(marker.encode(), html)

    def test_validation_refuses_split_leakage_and_wrong_initial_state(self):
        b = builder()
        pages = b.read_source(b.ROOT / b.SOURCE)
        changed = deepcopy(pages)
        changed[3]['items'][0]['task'] = changed[0]['items'][0]['task'] + '!'
        with self.assertRaisesRegex(ValueError, 'task repeats'):
            b.validate(changed)
        attrs = pages[0]['items'][0]['html_attrs']
        state = 'aria-checked' if attrs['role'] == 'switch' else 'aria-pressed'
        attrs[state] = 'false' if attrs[state] == 'true' else 'true'
        with self.assertRaisesRegex(ValueError, 'invalid HTML attribute mirror'):
            b.validate(pages)

    def test_lock_binds_outputs_to_source(self):
        b = builder()
        files = self.artifacts()
        self.assertEqual(files, self.artifacts())
        lock = json.loads(files.pop(b.LOCK))
        self.assertEqual(lock['status'], 'provisional_design_only')
        self.assertEqual(lock['files'], {p: b.digest(raw) for p, raw in files.items()})
        self.assertEqual(lock['source_sha256'], {b.SOURCE: b.digest((b.ROOT / b.SOURCE).read_bytes())})
        self.assertEqual(len(lock['v2_overlap_reference_sha256']), 20)

    def test_check_is_read_only_and_build_refuses_drift(self):
        b = builder()
        read = Path.read_bytes
        opened = Path.open

        def read_only(path, mode='r', *args, **kwargs):
            self.assertEqual(mode, 'rb', f'unexpected write: {path}')
            return opened(path, mode, *args, **kwargs)

        def drift(path):
            raw = read(path)
            return raw + b'\n' if path == b.ROOT / b.SOURCE else raw

        with patch.object(Path, 'open', read_only), patch.object(Path, 'mkdir', side_effect=AssertionError):
            b.main(['--check'])
            for flags in ([], ['--check']):
                with patch.object(Path, 'read_bytes', drift), redirect_stderr(StringIO()) as errors:
                    with self.assertRaises(SystemExit) as outcome:
                        b.main(flags)
                    self.assertEqual(outcome.exception.code, 1)
                    self.assertIn('design-lock-v3.json: output differs', errors.getvalue())
