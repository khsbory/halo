import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from baseline_data import jsonl_bytes, sha
import test_v2

class FreezeV2Tests(unittest.TestCase):
    def test_freeze_is_read_back_and_never_replaces_drift(self):
        from freeze_v2 import CAPTURE, HUMAN, JUDGE, freeze
        import build_v2

        with TemporaryDirectory(prefix='freeze-v2-test-') as tmp:
            root = Path(tmp)
            prompt = b'synthetic prompt\n'
            sources = test_v2.V2Tests.sources()
            outputs, counts = build_v2.build_outputs(sources, sha(prompt))
            old_files = {'prompt.txt': prompt, 'train.jsonl': b'train', 'val.jsonl': b'val',
                         'test.jsonl': b'test', 'few-shot.jsonl': b'few'}
            old_files['seal.json'] = build_v2.json_bytes({'files': {n: sha(b) for n, b in old_files.items()}})
            for name, raw in dict(sources, **outputs, **{f'frozen-v1/{n}': b for n, b in old_files.items()}).items():
                path = root/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
            manifests = [json.loads(raw) for name, raw in outputs.items() if name.startswith('manifests-v2/')]
            items = [i for page in manifests for i in page['items']]
            captures, judges = [], []
            for i in items:
                speech = 'synthetic caption ' + i['id']
                captures.append(dict(page_id=i['page'], button_id=i['button_id'], utterance=speech,
                                     focus_ts='12-02 09:00:00.000', method='talkback_caption',
                                     talkback_version='16.2.00.12', capture_note=''))
                judges.append(dict(id=i['id'], split=i['split'], task=i['task'], utterance=speech,
                                   design=i['design_intent'], claude=i['design_intent']))
            src = root/'source.jsonl'
            src.write_bytes(b'\xef\xbb\xbf' + jsonl_bytes(captures).replace(b'\n', b'\r\n'))
            (root/JUDGE).write_bytes(jsonl_bytes(judges))
            (root/HUMAN).write_bytes(b'')
            local, out = root/CAPTURE, root/'frozen-v2'
            with self.assertRaises(ValueError):
                freeze(root, src, verify_only=True, approved={})
            self.assertFalse(local.exists())
            self.assertFalse(out.exists())
            local.parent.mkdir()
            local.write_bytes(b'other')
            with self.assertRaisesRegex(ValueError, 'local capture differs'):
                freeze(root, src, approved={})
            self.assertEqual(local.read_bytes(), b'other')
            self.assertFalse(out.exists())
            local.unlink()
            seal = freeze(root, src, approved={})
            self.assertEqual(seal['split_counts'], counts)
            self.assertEqual(local.read_bytes(), src.read_bytes())
            frozen = {p.name: p.read_bytes() for p in out.iterdir()}
            self.assertEqual(set(frozen), {'train.jsonl', 'val.jsonl', 'test.jsonl', 'seal-v2.json'})
            self.assertEqual(seal['files'], {n: sha(b) for n, b in frozen.items() if n != 'seal-v2.json'})
            self.assertEqual(freeze(root, verify_only=True, approved={}), seal)
            self.assertEqual(freeze(root, src, approved={}), seal)
            self.assertEqual({n: (root/'frozen-v1'/n).read_bytes() for n in old_files}, old_files)
            train = out/'train.jsonl'
            train.chmod(0o644)
            train.write_bytes(b'drift')
            with self.assertRaisesRegex(ValueError, 'existing freeze differs'):
                freeze(root, src, approved={})
            self.assertEqual(train.read_bytes(), b'drift')

    def test_exact_join_preserves_observation_and_human_override(self):
        from freeze_v2 import join_evidence

        item = dict(id='tb-31-01', page='tb-31', button_id='btn-01', split='train',
                    task='fixture task', design_intent='unclear', category='html_state',
                    subtype='disabled', reason_code='disabled')
        capture = dict(page_id='tb-31', button_id='btn-01', utterance='fixture caption',
                       focus_ts='12-02 09:00:00.000', method='talkback_caption',
                       talkback_version='16.2.00.12', capture_note='')
        judge = dict(id=item['id'], split='train', task=item['task'],
                     utterance=capture['utterance'], design='unclear', claude='clear')
        human = dict(judge, final='clear', note='fixture decision')
        result, stats = join_evidence([item], [capture], [judge], [human], {item['id']: 'clear'})
        self.assertEqual(result['train'], [dict(id=item['id'], page='tb-31', split='train',
            task='fixture task', utterance='fixture caption', label='명확', reason_code='disabled',
            category='html_state', subtype='disabled', source='talkback_caption', label_source='human')])
        self.assertEqual(stats['agreement'], {'agree': 0, 'disagree': 1})

    def test_join_rejects_duplicate_missing_or_mismatched_evidence(self):
        from freeze_v2 import join_evidence

        item = dict(id='tb-31-01', page='tb-31', button_id='btn-01', split='train',
                    task='fixture task', design_intent='clear', category='wording',
                    subtype='numeric', reason_code='numeric')
        capture = dict(page_id='tb-31', button_id='btn-01', utterance='fixture caption',
                       focus_ts='12-02 09:00:00.000', method='talkback_caption',
                       talkback_version='16.2.00.12', capture_note='')
        judge = dict(id=item['id'], split='train', task=item['task'],
                     utterance=capture['utterance'], design='clear', claude='clear')
        good, _ = join_evidence([item], [capture], [judge], [], {})
        self.assertEqual(good['train'][0]['label_source'], 'design+claude')
        conflict = dict(judge, claude='unclear')
        adjudication = dict(conflict, final='clear', note='fixture decision')
        cases = (
            ([capture, capture], [judge], [], {}, 'duplicate capture'),
            ([], [judge], [], {}, 'capture keys'),
            ([capture], [], [], {}, 'judge IDs'),
            ([dict(capture, focus_ts='12-02 25:00:00.000')], [judge], [], {}, 'focus timestamp'),
            ([capture], [dict(judge, utterance='other')], [], {}, 'judge mismatch'),
            ([capture], [dict(judge, task='other')], [], {}, 'judge mismatch'),
            ([capture], [conflict], [], {}, 'disagreement IDs'),
            ([capture], [conflict], [dict(adjudication, utterance='other')], {item['id']: 'clear'}, 'human mismatch'),
            ([capture], [conflict], [dict(adjudication, final='unclear')], {item['id']: 'clear'}, 'human final'),
        )
        for captures, judges, humans, approved, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                join_evidence([item], captures, judges, humans, approved)
