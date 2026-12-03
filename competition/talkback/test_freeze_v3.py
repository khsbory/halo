"""Offline v3 sealing tests; all writes target isolated scratch fixtures."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from baseline_data import jsonl_bytes, sha
import build_v3
import test_v3


class FreezeV3Tests(unittest.TestCase):
    def test_cli_freeze_and_readonly_check(self):
        import freeze_v3 as f
        with TemporaryDirectory(prefix='freeze-v3-test-') as tmp:
            root = Path(tmp).resolve()
            def put(name, raw):
                path = root/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
                return path
            artifacts = test_v3.V3Tests.artifacts()
            lock = json.loads(artifacts[build_v3.LOCK])
            for name in (build_v3.SOURCE, *lock['v2_overlap_reference_sha256']):
                put(name, (build_v3.ROOT/name).read_bytes())
            for name, raw in artifacts.items():
                put(name, raw)
            v1 = {}
            for folder, (seal_name, names) in f.PREDECESSORS.items():
                hashes = {n: sha(put(f'{folder}/{n}', b'scratch\n').read_bytes()) for n in names}
                seal = {'files': hashes}
                if v1:
                    seal['frozen_v1'] = v1
                raw = build_v3.json_bytes(seal)
                put(f'{folder}/{seal_name}', raw)
                if not v1:
                    v1 = {**hashes, seal_name: sha(raw)}
            captions, judges = [], []
            for name, raw in artifacts.items():
                if not name.startswith('manifests-v3/'):
                    continue
                for row in json.loads(raw)['items']:
                    speech = 'fixture caption ' + row['id']
                    captions.append(dict(page_id=row['page'], button_id=row['button_id'], utterance=speech,
                                         focus_ts='12-02 09:00:00.000', method='talkback_caption',
                                         talkback_version='16.2.00.12', capture_note=''))
                    judges.append(dict(id=row['id'], split=row['split'], task=row['task'], utterance=speech,
                                       design=row['design_intent'], claude=row['design_intent']))
            raw = b'\xef\xbb\xbf' + jsonl_bytes(captions).replace(b'\n', b'\r\n')
            src = put('source.jsonl', raw)
            judge = put(f.JUDGE, jsonl_bytes(judges))
            local, out = root/f.CAPTURE, root/'frozen-v3'
            with redirect_stdout(StringIO()) as evidence:
                f.main(['--source', str(src), '--dry-run'], root=root)
            self.assertFalse(local.exists())
            self.assertFalse(out.exists())
            self.assertEqual(json.loads(evidence.getvalue())['split_counts'], {'train': 40, 'test': 60})
            for label, args, capture, votes in (
                ('duplicate capture', [], captions+[captions[0]], judges),
                ('capture keys', [], captions[:-1], judges),
                ('judge IDs', [], captions, judges[:-1]),
                ('duplicate judge', [], captions, judges+[judges[0]]),
                ('judge mismatch', [], captions, [dict(judges[0], utterance=judges[0]['utterance']+' ')]+judges[1:]),
                ('judge mismatch', [], captions, [dict(judges[0], task=judges[0]['task']+' ')]+judges[1:]),
                ('disagreement', [], captions, [dict(judges[0], claude='clear' if judges[0]['design']=='unclear' else 'unclear')]+judges[1:]),
                ('unrecognized arguments', ['--wrong-option'], captions, judges),
            ):
                with self.subTest(label=label), redirect_stderr(StringIO()) as err:
                    src.write_bytes(jsonl_bytes(capture))
                    judge.write_bytes(jsonl_bytes(votes))
                    with self.assertRaises(SystemExit):
                        f.main(['--source', str(src), *args], root=root)
                    self.assertIn(label, err.getvalue())
                    self.assertFalse(local.exists())
                    self.assertFalse(out.exists())
            src.write_bytes(raw)
            judge.write_bytes(jsonl_bytes(judges))
            with redirect_stdout(StringIO()):
                f.main(['--source', str(src)], root=root)
                f.main(['--check'], root=root)
                f.main(['--source', str(src)], root=root)
            self.assertEqual(local.read_bytes(), raw)
            seal = json.loads((out/'seal-v3.json').read_bytes())
            self.assertEqual(seal['agreement'], {'agree': 100, 'disagree': 0})
            self.assertEqual(seal['split_label_sources'], {'train': {'design+claude': 40}, 'test': {'design+claude': 60}})
            self.assertEqual(seal['files'], {name: sha((out/name).read_bytes()) for name in ('train.jsonl', 'test.jsonl')})
            before = {p.name: p.stat().st_mtime_ns for p in out.iterdir()}
            (root/'frozen-v2/test.jsonl').write_bytes(b'drift')
            with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
                f.main(['--check'], root=root)
            self.assertIn('frozen-v2 hash mismatch', err.getvalue())
            self.assertEqual(before, {p.name: p.stat().st_mtime_ns for p in out.iterdir()})
