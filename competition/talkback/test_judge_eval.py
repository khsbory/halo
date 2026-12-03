"""Exercise the evaluator CLI with local-only Hub and inference doubles."""
import contextlib
import io
import json
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import judge_eval
from baseline_data import sha


class OutputTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.args = ['--dataset', 'example/synthetic@' + 'a' * 40]
        prompt = b'Synthetic task\n'
        rows = [dict(id=f'synthetic-{i}', task='task', utterance='caption', label=label)
                for i, label in enumerate(('명확', '불명확'), 1)]
        test = ''.join(json.dumps(row) + '\n' for row in rows).encode()
        (self.root / 'prompt.txt').write_bytes(prompt)
        (self.root / 'test.jsonl').write_bytes(test)
        hub = SimpleNamespace(
            hf_hub_download=lambda repo, path, **kwargs: str(self.root / Path(path).name),
            snapshot_download=lambda *args, **kwargs: str(self.root),
        )
        stack = self.enterContext(contextlib.ExitStack())
        for name in ('socket', 'getaddrinfo', 'create_connection'):
            stack.enter_context(patch.object(socket, name, side_effect=AssertionError('network forbidden')))
        stack.enter_context(patch.dict(sys.modules, {'huggingface_hub': hub}))
        self.verify = stack.enter_context(patch.object(judge_eval, 'verify_hub', return_value={}))
        stack.enter_context(patch.object(judge_eval, 'FROZEN', {'v1': (2, sha(test))}))
        stack.enter_context(patch.object(judge_eval, 'PROMPT_HASH', sha(prompt)))
        self.infer = stack.enter_context(patch.object(judge_eval, 'infer', return_value={'v1': ['명확', '불명확']}))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def test_outside_checkout_required_before_any_hub_verification(self):
        checkout = Path(judge_eval.__file__).resolve().parents[2]
        self.verify.side_effect = AssertionError('Hub consulted for in-checkout output')
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as err:
            judge_eval.main([*self.args, '--out', str(checkout / 'unused-eval-test.json')])
        self.assertEqual(err.exception.code, 2)
        self.assertIn('outside', stderr.getvalue())
        self.verify.assert_not_called()
        self.infer.assert_not_called()

    def test_rerun_replaces_json_without_append(self):
        out = self.root / 'eval.json'
        judge_eval.main([*self.args, '--out', str(out)])
        first = json.loads(out.read_bytes())
        self.assertEqual(first['v1']['predictions'][0]['raw_output'], '명확')
        self.infer.return_value = {'v1': ['불명확', '불명확']}
        judge_eval.main([*self.args, '--out', str(out)])
        second = json.loads(out.read_bytes())
        self.assertEqual(second['v1']['predictions'][0], {'id': 'synthetic-1', 'raw_output': '불명확'})
        self.assertEqual(len(second['v1']['predictions']), 2)
        self.assertEqual(second['v1']['metrics']['correct'], 1)
        self.assertEqual(self.infer.call_count, 2)

    def test_failed_replacement_keeps_previous_result(self):
        out = self.root / 'eval.json'
        judge_eval.main([*self.args, '--out', str(out)])
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        with (patch.object(Path, 'replace', side_effect=OSError('test replacement refused')),
              contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as err):
            judge_eval.main([*self.args, '--out', str(out)])
        self.assertEqual(err.exception.code, 1)
        self.assertIn('test replacement refused', stderr.getvalue())
        self.assertEqual({p.name: p.read_bytes() for p in self.root.iterdir()}, before)

    def test_preflight_needs_no_output_or_inference(self):
        before = set(self.root.iterdir())
        judge_eval.main([*self.args, '--preflight'])
        self.assertEqual(self.verify.call_count, 2)
        self.infer.assert_not_called()
        self.assertEqual(set(self.root.iterdir()), before)


if __name__ == '__main__':
    unittest.main()
