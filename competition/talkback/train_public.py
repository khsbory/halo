"""Prepare the original B-2 training recipe with public materials; --train opts into SFT."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from baseline_data import check, conversation, sha
from judge_eval import BASE, BASE_REV, FROZEN, PROMPT_HASH, hub_path, verify_hub

TRAIN = {
 'frozen-v1/train.jsonl':(199,'42bb8c31b76f5088f836be3fc17e725110724d83f39e53fc064f974139fe6f8e'),
 'frozen-v2/train.jsonl':(120,'3d6442f1e1a5e404cfde3695b5a2659bb04f213979120793b1bff88488cd665c'),
 'frozen-v3/train.jsonl':(40,'3ef47331a5a99d1e55d3ab8a32a45ac95e5fee18c7b9e18f7a56cdb54f6ef1c9'),
}
VAL = {
 'frozen-v1/val.jsonl':(40,'686c3952eb4a9ac98990ce50548090b15bea507e90d577659746cf5de1880424'),
 'frozen-v2/val.jsonl':(20,'ccd31ee4b2502d04819bd4d0e2a369070e8eec3fc436bcb1da0a2463fe45c62d'),
}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True,type=hub_path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--seed',type=int,choices=[42,43,44],default=42)
    p.add_argument('--train',action='store_true')
    args=p.parse_args()
    from huggingface_hub import hf_hub_download,snapshot_download
    ds,rev=args.dataset
    prompt_file='frozen-v1/prompt.txt'
    verify_hub(ds,rev,'datasets',[prompt_file,*TRAIN,*VAL])
    def read(path,digest):
        raw=Path(hf_hub_download(ds,path,revision=rev,repo_type='dataset',token=False)).read_bytes()
        check(sha(raw)==digest,'seal mismatch: '+path)
        return raw
    prompt=read(prompt_file,PROMPT_HASH).decode().rstrip('\n')
    def build(split):
        rows=[]
        for f,(n,digest) in split.items():
            r=[json.loads(x) for x in read(f,digest).splitlines()]
            check(len(r)==n,'row count mismatch: '+f)
            rows.extend(conversation(prompt,x,())+[{'role':'assistant','content':x['label']}] for x in r)
        return rows
    train,validation=build(TRAIN),build(VAL)
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/'messages.json').write_text(json.dumps({'train':train,'validation':validation},ensure_ascii=False),encoding='utf-8')
    print(f'Pinned public inputs: {len(train)} training, {len(validation)} validation; no held-out rows loaded.',flush=True)
    if not args.train:
        return
    import torch
    from datasets import Dataset,DatasetDict
    check(torch.cuda.device_count()==1,'Use exactly one CUDA GPU')
    model=snapshot_download(BASE,revision=BASE_REV,token=False,allow_patterns=['*.json','*.safetensors','*.jinja'])
    data=out/'dataset'
    DatasetDict({'train':Dataset.from_list([{'messages':m} for m in train]),
                 'test':Dataset.from_list([{'messages':m} for m in validation])}).save_to_disk(str(data))
    cfg=json.loads(Path(__file__).with_name('sft-b42-recipe.json').read_bytes())
    cfg.update(model_name_or_path=model,dataset=str(data),output_dir=str(out/'ckpt'),seed=args.seed,data_seed=args.seed)
    # Halo selects positional YAML parsing by suffix. JSON is valid YAML 1.2.
    config=out/'sft.yaml'; config.write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    env=dict(os.environ,CUDA_DEVICE_MAX_CONNECTIONS='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
    subprocess.run([sys.executable,'-m','torch.distributed.run','--nnodes=1','--nproc_per_node=1',
                    '--master_addr=127.0.0.1','--master_port=29653','scripts/training/sft.py',str(config)],env=env,check=True)

if __name__=='__main__':
    main()
