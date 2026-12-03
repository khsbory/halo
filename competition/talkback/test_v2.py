import importlib
from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch


def builder():
    try:
        return importlib.import_module('build_v2')
    except ModuleNotFoundError as exc:
        if exc.name != 'build_v2':
            raise
        raise AssertionError('v2 builder is not implemented') from exc


class DOM(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.tags = []
        self.text = []
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def handle_data(self, data):
        self.text.append(data)


class V2Tests(unittest.TestCase):
    @staticmethod
    def sources():
        """Synthetic full inventory, in memory only; never write source fixtures."""
        result = {}
        for name, numbers in (('v2_train.txt', range(31, 43)), ('v2_test.txt', range(43, 51))):
            lines = []
            for n in numbers:
                lines.append(f'@{n}|주제 {n}')
                pairs = {41: 2, 46: 4}.get(n, 3)
                states = {42: 2, 43: 4}.get(n, 3)
                total = 12 if n <= 40 or n >= 47 else 10 if n <= 42 else 13
                for i in range(pairs):
                    lines.append(f'P|과제 {n} P{i}|동작|바른 {n} P{i}|다른 {n} P{i}')
                for i in range(states):
                    intent = ('clear', 'unclear')[(n + i) % 2]
                    lines.append(f'S|과제 {n} S{i}|동작|pressed_on|상태 {n} S{i}||{intent}')
                for i in range(total - pairs * 2 - states):
                    intent = ('clear', 'unclear')[(n + i) % 2]
                    lines.append(f'L|과제 {n} L{i}|동작|numeric|값 {n} L{i}|{intent}')
            result[name] = ('\n'.join(lines) + '\n').encode('utf-8')
        return result

    def inventory(self):
        b = builder()
        return [page for name, raw in self.sources().items()
                for page in b.parse_source(name, raw.decode('utf-8'))]

    def test_inventory_and_split_leakage(self):
        b = builder()
        pages = self.inventory()
        self.assertEqual(b.validate_manifests(pages), {'train': 120, 'val': 20, 'test': 100})
        test = next(row for row in pages[-1]['items'] if row['pair_id'] is None)
        test['task'] = pages[0]['items'][0]['task'].upper() + '!'
        with self.assertRaisesRegex(ValueError, 'task reused across splits'):
            b.validate_manifests(pages)

    def test_rejects_broken_pair_reason_and_inventory(self):
        b = builder()
        pages = self.inventory()
        with self.assertRaisesRegex(ValueError, 'page inventory'):
            b.validate_manifests(pages[:-1])
        item = next(row for row in pages[0]['items'] if row['pair_id'])
        item['reason_code'] = 'pressed_on'
        with self.assertRaisesRegex(ValueError, 'reason'):
            b.validate_manifests(pages)
        item['reason_code'] = item['subtype']
        item['pair_id'] = 'tb-50-p01'
        with self.assertRaisesRegex(ValueError, 'pair identity'):
            b.validate_manifests(pages)

    def test_few_lock_is_deterministic_balanced_and_content_bound(self):
        from hashlib import sha256

        b = builder()
        sources = self.sources()
        prompt = sha256(b'shared prompt').hexdigest()
        outputs, counts = b.build_outputs(sources, prompt)
        self.assertEqual(counts, {'train': 120, 'val': 20, 'test': 100})
        self.assertEqual((outputs, counts), b.build_outputs(dict(reversed(list(sources.items()))), prompt))
        lock = json.loads(outputs['few8-v2.json'])
        rows = {r['id']: r for p in self.inventory() for r in p['items']}
        selection = [rows[i] for i in lock['ids']]
        self.assertEqual(len({r['task'] for r in selection}), 8)
        self.assertEqual({r['split'] for r in selection}, {'train'})
        self.assertCountEqual([r['design_intent'] for r in selection], ['clear', 'unclear'] * 4)
        self.assertEqual(lock['source_sha256'], {name: sha256(raw).hexdigest() for name, raw in sources.items()})
        self.assertEqual(lock['prompt_sha256'], prompt)
        self.assertEqual(set(lock), {'ids', 'source_sha256', 'prompt_sha256'})
        drifted = dict(sources, **{'v2_test.txt': sources['v2_test.txt'] + b'# drift\n'})
        updated, _ = b.build_outputs(drifted, prompt)
        self.assertNotEqual(outputs['few8-v2.json'], updated['few8-v2.json'])
        self.assertEqual(json.loads(updated['few8-v2.json'])['ids'], lock['ids'])

    def test_malformed_sources_are_rejected(self):
        b = builder()
        cases = (
            ('@43|theme', 'out-of-range'),
            ('@31|theme\n@31|another', 'duplicate'),
            ('P|과제|동작|가|나', 'header'),
            ('@31|theme\nL|과제|동작|clipped|이름|clear', 'wording subtype'),
            ('@31|theme\nS|과제|동작|pressed_on|이름|override|clear', 'aria label'),
            ('@31|theme\nS|과제|동작|unnamed|★||clear', 'unnamed must be unclear'),
        )
        for text, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                b.parse_source('v2_train.txt', text)

    def test_generated_pages_and_read_only_cli(self):
        b = builder()
        if not (b.ROOT / 'few8-v2.json').is_file():
            self.skipTest('generate fixtures first for integration test')
        result = subprocess.run([sys.executable, '-B', str(b.ROOT / 'build_v2.py'), '--check'],
                                capture_output=True, text=True, check=True)
        self.assertIn('Verified 20 pages, 20 manifests', result.stdout)
        for path in sorted((b.ROOT / 'manifests-v2').glob('*.json')):
            with self.subTest(page=path.stem):
                manifest = json.loads(path.read_bytes())
                dom = DOM((b.ROOT / manifest['html']).read_text(encoding='utf-8'))
                buttons = [a for tag, a in dom.tags if tag == 'button']
                self.assertEqual(len(buttons), len(manifest['items']))
                self.assertEqual([attrs for tag, attrs in dom.tags if tag == 'h1'], [{}])
                self.assertEqual([a for tag, a in dom.tags if tag == 'html'], [{'lang': 'ko'}])
                spans = [a for tag, a in dom.tags if tag == 'span']
                self.assertEqual(spans, [{'aria-hidden': 'true'}] * sum(
                    row['subtype'] == 'unnamed' for row in manifest['items']))
                for button, row in zip(buttons, manifest['items']):
                    self.assertIn(row['visible_text'], dom.text)
                    expected = {'type': 'button', 'id': row['button_id']}
                    if row['subtype'] == 'disabled':
                        expected['disabled'] = None
                    elif row['subtype'] in ('pressed_on', 'pressed_off'):
                        expected['aria-pressed'] = 'true' if row['subtype'] == 'pressed_on' else 'false'
                    elif row['subtype'] == 'mismatch':
                        expected['aria-label'] = row['html_attrs']['aria-label']
                        self.assertNotEqual(expected['aria-label'], row['visible_text'])
                    self.assertEqual(button, expected)

    def test_cli_refuses_drift_without_replacing_lock(self):
        b = builder()
        if not (b.ROOT / 'few8-v2.json').is_file():
            self.skipTest('generate fixtures first for integration test')
        read = Path.read_bytes

        def drift(self):
            raw = read(self)
            return raw + b'# drift\n' if self == b.ROOT / 'v2_train.txt' else raw

        from contextlib import redirect_stderr
        from io import StringIO

        original_open = Path.open

        def read_only(path, mode='r', *args, **kwargs):
            self.assertEqual(mode, 'rb', f'unexpected open mode for {path}')
            return original_open(path, mode, *args, **kwargs)

        for flags in ([], ['--check']):
            with self.subTest(flags=flags), patch.object(Path, 'read_bytes', drift), \
                 patch.object(Path, 'open', read_only), redirect_stderr(StringIO()) as stderr, \
                 self.assertRaises(SystemExit) as exit_info:
                b.main(flags)
            self.assertEqual(exit_info.exception.code, 1)
            self.assertIn('few8-v2.json: output differs', stderr.getvalue())

    def test_native_states_and_escaped_names_without_metadata(self):
        b = builder()
        page, = b.parse_source('v2_train.txt', '''@31|PRIVATE_THEME
S|TASK_ONE|ACTION_ONE|pressed_on|재생 & <설정>||clear
S|TASK_TWO|ACTION_TWO|pressed_off|소리||unclear
S|TASK_THREE|ACTION_THREE|disabled|종료||clear
S|TASK_FOUR|ACTION_FOUR|unnamed|★||unclear
S|TASK_FIVE|ACTION_FIVE|mismatch|설정|알림 "닫기"|unclear
''')
        html = b.render(page)
        dom = DOM(html)
        attrs = [a for t, a in dom.tags if t == 'button']
        self.assertEqual([a['id'] for a in attrs], [f'btn-{i:02d}' for i in range(1, 6)])
        self.assertTrue(all(a['type'] == 'button' for a in attrs))
        self.assertCountEqual([a['aria-pressed'] for a in attrs if 'aria-pressed' in a], ['true', 'false'])
        self.assertEqual(sum('disabled' in a for a in attrs), 1)
        self.assertEqual([a['aria-label'] for a in attrs if 'aria-label' in a], ['알림 "닫기"'])
        self.assertIn(('span', {'aria-hidden': 'true'}), dom.tags)
        self.assertIn('재생 & <설정>', dom.text)
        for token in ('PRIVATE_THEME', 'TASK_', 'ACTION_', 'design_intent', 'pair_id', 'html_state', 'unclear', 'train', 'tb-31'):
            self.assertNotIn(token, html)
        for tag in ('script', 'a', 'input'):
            self.assertNotIn(tag, [t for t, _ in dom.tags])


if __name__ == '__main__':
    unittest.main()
