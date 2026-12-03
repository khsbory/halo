"""Read-only, anonymous-Hub evaluator for the Halo TalkBack entry."""
import argparse
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

from baseline_data import check, conversation, sha, summarize

BASE = 'google/gemma-4-26B-A4B-it'
BASE_REV = '4d7ae4984b7db7de8f8457170b3f1a419ee76d52'
FROZEN = {
    'v1': (100, '1456bfe1a6fd314beb38bdae188c967b952581ed91266fc894e5112011c97456'),
    'v2': (100, 'fe8fd3fe97ff89d3e23965b60252829c8e80a10be81a9cf455c5916a2c26942a'),
    'v3': (60, 'c4fdbedd9b60fc5b2942eb7d0cf30f9691e6478d1639ef8f53da74c313de631b'),
}
PROMPT_HASH = '1a4476a8f408bdafdbfaeecef1aac065e9970e979fafb7b944872db738e5a1ad'


def hub_path(ref):
    repo, sep, rev = ref.partition('@')
    check(sep and re.fullmatch(r'[\w.-]+/[\w.-]+', repo), 'Use OWNER/REPO@COMMIT')
    check(re.fullmatch(r'[0-9a-f]{40}', rev), 'Use the exact 40-character Hub commit')
    return repo, rev


def verify_hub(repo, rev, kind, files):
    # stdlib transport: no HF SDK implicit token, credentials, or private caches.
    url = f'https://huggingface.co/api/{kind}/{quote(repo, safe="/")}/revision/{rev}'
    try:
        with urlopen(url, timeout=30) as response:
            data = json.load(response)
    except HTTPError as exc:
        raise ValueError(f'anonymous {kind} {repo}@{rev} returned HTTP {exc.code}') from None
    check(data.get('id') == repo and data.get('sha') == rev and data.get('private') is False
          and data.get('gated') is False, f'{repo}: public ungated revision not confirmed')
    check(set(files) <= {x['rfilename'] for x in data['siblings']}, f'{repo}: missing required files')
    return {'repo': repo, 'revision': rev, 'status': 200, 'files': list(files)}


def load_frozen(prompt_raw, files):
    check(sha(prompt_raw) == PROMPT_HASH, 'frozen prompt hash mismatch')
    prompt = prompt_raw.decode('utf-8').rstrip('\n')
    rows, messages = {}, {}
    for v, (n, digest) in FROZEN.items():
        data = files[v]
        check(sha(data) == digest, f'{v}: frozen test hash mismatch')
        rows[v] = [json.loads(line) for line in data.splitlines()]
        check(len(rows[v]) == len({r['id'] for r in rows[v]}) == n, f'{v}: row count or duplicate ID')
        messages[v] = [conversation(prompt, r, ()) for r in rows[v]]
    return rows, messages


def infer(base, adapter, messages):
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    check(torch.cuda.device_count() == 1, 'Expose exactly one CUDA device')
    device = 'cuda:0'
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side='left', trust_remote_code=False)
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16,
        device_map={'': device}, attn_implementation='sdpa', local_files_only=True, trust_remote_code=False)
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
        check(bool(model.peft_config and model.active_adapter), 'LoRA adapter did not activate')
    model.eval()
    result = {}
    with torch.inference_mode():
        for split, qs in messages.items():
            out = []
            for i in range(0, len(qs), 4):
                encoded = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False) for m in qs[i:i+4]]
                inputs = tok(encoded, return_tensors='pt', add_special_tokens=False, padding=True).to(device)
                generated = model.generate(**inputs, max_new_tokens=16, do_sample=False, pad_token_id=tok.pad_token_id)
                out.extend(tok.batch_decode(generated[:, inputs['input_ids'].shape[-1]:], skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False))
            check(len(out) == len(qs), f'{split}: missing inference outputs')
            result[split] = out
    return result


def save_result(path, result):
    temp = None
    try:
        # Write beside the destination so replacement stays on the same filesystem.
        with NamedTemporaryFile(mode='w', encoding='utf-8', newline='\n', dir=path.parent,
                                prefix=f'.{path.name}.', delete=False) as stream:
            temp = Path(stream.name)
            json.dump(result, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', required=True, type=hub_path, metavar='OWNER/DATASET@COMMIT')
    ap.add_argument('--adapter', type=hub_path, metavar='OWNER/MODEL@COMMIT', help='omit for zero-shot Gemma')
    ap.add_argument('--adapter-subfolder', choices=['a/42','a/43','a/44','b/43','b/44'], default=None)
    ap.add_argument('--preflight', action='store_true', help='check public Hub metadata and required paths; no GPU')
    ap.add_argument('--out', type=Path, help='JSON output outside the checkout; replaces an existing file')
    args = ap.parse_args(argv)
    if not args.preflight and args.out is None:
        ap.error('--out is required for inference')
    output = None
    if args.out is not None:
        try:
            output = args.out.resolve()
            if output.is_relative_to(Path(__file__).resolve().parents[2]):
                ap.error('--out must be outside the checkout')
            if args.out.is_symlink() or (output.exists() and not output.is_file()):
                ap.error('--out must name a regular file (not a symlink)')
            if not output.parent.is_dir():
                ap.error('--out parent directory must exist')
        except (OSError, RuntimeError) as exc:
            ap.error(f'invalid --out: {exc}')
    if args.adapter_subfolder and args.adapter is None:
        ap.error('--adapter-subfolder requires --adapter')
    paths = ['frozen-v1/prompt.txt', *(f'frozen-{v}/test.jsonl' for v in FROZEN)]
    adapter_files = ['adapter_config.json','adapter_model.safetensors']
    prefix = (args.adapter_subfolder + '/') if args.adapter_subfolder else ''
    try:
        base = verify_hub(BASE, BASE_REV, 'models', ['config.json', 'model.safetensors.index.json',
            'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors', 'tokenizer.json'])
        print(json.dumps(base), flush=True)
        dataset = verify_hub(*args.dataset, 'datasets', paths)
        print(json.dumps(dataset), flush=True)
        if args.adapter:
            print(json.dumps(verify_hub(*args.adapter, 'models', [prefix+x for x in adapter_files])), flush=True)
        if args.preflight:
            return
        from huggingface_hub import hf_hub_download, snapshot_download
        ds, drev = args.dataset
        blobs = [Path(hf_hub_download(ds, file, repo_type='dataset', revision=drev, token=False)).read_bytes() for file in paths]
        rows, messages = load_frozen(blobs[0], dict(zip(FROZEN, blobs[1:], strict=True)))
        base_dir = snapshot_download(BASE, revision=BASE_REV, token=False, allow_patterns=['*.json','*.safetensors','*.jinja'])
        adapter_dir = None
        if args.adapter:
            model, mrev = args.adapter
            # Load the explicitly selected adapter from its local snapshot directory, never a base path in config.
            adapter_dir = str(Path(snapshot_download(model, revision=mrev, token=False,
                             allow_patterns=[prefix+x for x in adapter_files])) / prefix)
        out = infer(base_dir, adapter_dir, messages)
        result = {v:{'metrics':summarize(rows[v], out[v])[0],
                      'predictions':[{'id':row['id'], 'raw_output':raw} for row,raw in zip(rows[v],out[v],strict=True)]}
                  for v in FROZEN}
        save_result(output, result)
    except (OSError, ValueError) as exc:
        ap.exit(1, f'judge_eval: {exc}\n')


if __name__ == '__main__':
    main()
