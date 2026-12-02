"""Immutable caption dataset and blind prompt/scoring helpers."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPLITS = {'train': 199, 'val': 40, 'test': 100}
LABEL = {'clear': '명확', 'unclear': '불명확'}
HUMAN = {'tb-08-05': 'unclear', 'tb-16-05': None, 'tb-17-02': 'clear'}
PROMPT = '과제와 TalkBack 버튼 발화만 듣고, 누르기 전에 이 버튼이 과제에 필요한 동작을 한다는 것을 알 수 있습니까? 답은 명확 또는 불명확 한 단어만 쓰세요.'

def check(condition, message):
    if not condition:
        raise ValueError(message)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def jsonl_bytes(rows):
    return ''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows).encode('utf-8')

def index(rows, key):
    out = {key(x): x for x in rows}
    check(len(rows) == len(out), 'duplicate join key')
    return out

def assemble(root):
    all_rows = []
    hashes = {'manifests': {}, 'inputs': {}}
    for path in sorted((root/'manifests').glob('tb-*.json')):
        b = path.read_bytes()
        data = json.loads(b)
        check(data['page'] == path.stem and all(x['page']==path.stem and x['split']==data['split'] for x in data['items']), str(path))
        all_rows.extend(data['items'])
        hashes['manifests'][path.name] = sha(b)
    check(len(hashes['manifests']) == 30 and len(all_rows)==340, 'manifest inventory')
    def load(rel):
        b = (root/rel).read_bytes()
        hashes['inputs'][rel] = sha(b)
        return [json.loads(line) for line in b.decode('utf-8-sig').splitlines() if line.strip()]
    caps = index(load('captures/utterances.jsonl'),lambda x:(x['page_id'],x['button_id']))
    judge = index(load('second_judge_claude.jsonl'),lambda x:x['id'])
    ids = index(all_rows,lambda x:x['id'])
    check(set(judge)==set(ids) and set(caps)=={(x['page'],x['button_id']) for x in all_rows}, 'incomplete evidence join')
    adjudicated = {}
    for h in load('human_adjudication.jsonl'):
        match = [x for x in all_rows if (x['task'],x['accessible_name'])==(h['task'],h['name'])]
        check(len(match)==1, 'human adjudication is not unique')
        i = match[0]['id']
        check(i not in adjudicated and (i==h['id'] or h['id'].endswith('-?')), 'human ID conflict')
        check(h['design']==judge[i]['design'] and h['claude']==judge[i]['claude'], i)
        adjudicated[i] = h['human']
    check(adjudicated==HUMAN and {k for k,v in judge.items() if v['design']!=v['claude']}==set(HUMAN), 'unexpected adjudications')
    rows = {k: [] for k in SPLITS}
    for x in all_rows:
        i,p,s=x['id'],x['page'],x['split']
        c,j=caps[p,x['button_id']],judge[i]
        check(all(j[k]==x[k] for k in ('split','task','accessible_name')) and j['design']==x['design_intent'], i)
        check(c['method']=='talkback_caption' and c['talkback_version']=='16.2.00.12' and c['utterance']==x['accessible_name']+', 버튼' and c['focus_ts'] and not c['capture_note'], i)
        d = HUMAN.get(i, x['design_intent'])
        if d is None:
            continue
        reason = '기능명시' if i=='tb-17-02' else x['reason_code']
        rows[s].append(dict(id=i,task=x['task'],utterance=c['utterance'],label=LABEL[d],reason_code=reason,page=p,split=s,source='talkback_caption',label_source='human_adjudication' if i in HUMAN else 'design_and_independent_judge_agreement'))
    check({k:len(v) for k,v in rows.items()}==SPLITS,'split count mismatch')
    check(len({(x['task'],x['utterance']) for r in rows.values() for x in r})==sum(SPLITS.values()), 'duplicate item')
    return rows, hashes

def conversation(prompt, row, examples):
    def user(r):
        return dict(role='user',content=f'{prompt}\n과제: {r["task"]}\n발화: {r["utterance"]}')
    messages = []
    for ex in examples:
        messages += [user(ex),dict(role='assistant',content=ex['label'])]
    return messages+[user(row)]

def summarize(rows, raw):
    check(len(rows)==len(raw), 'missing predictions')
    counts = Counter(x['label'] for x in rows)
    correct=tp=fp=invalid=0
    errors=[]
    for row, text in zip(rows,raw):
        label = row['label']
        pred = text.strip()
        valid = pred in LABEL.values()
        invalid += not valid
        correct += pred==label
        tp += pred==label=='불명확'
        fp += pred=='불명확' and label=='명확'
        if pred!=label:
            errors.append(dict(row,raw_output=text,prediction=pred if valid else None,format_violation=not valid))
    return dict(n=len(rows),correct=correct,accuracy=correct/len(rows),unclear_correct=tp,unclear_count=counts['불명확'],unclear_recall=tp/counts['불명확'],clear_false_alarms=fp,clear_count=counts['명확'],clear_false_alarm_rate=fp/counts['명확'],format_violations=invalid), errors

def freeze(root=ROOT):
    rows, seal=assemble(root)
    files={f'{k}.jsonl':jsonl_bytes(v) for k,v in rows.items()}
    files['prompt.txt']=(PROMPT+'\n').encode('utf-8')
    # Predeclared selection: earliest item of the requested class on four separate train pages.
    wanted=['명확','불명확','명확','불명확']
    examples=[next(x for x in rows['train'] if x['label']==label and x['page']==f'tb-{i:02}') for i,label in enumerate(wanted,1)]
    files['few-shot.jsonl']=jsonl_bytes(examples)
    seal['files']={k:sha(v) for k,v in files.items()}
    seal['split_labels']={k:dict(Counter(x['label'] for x in v)) for k,v in rows.items()}
    seal['excluded']=['tb-16-05']
    seal['few_shot_ids']=[x['id'] for x in examples]
    seal['manifests_combined_sha256']=sha(json.dumps(seal['manifests'],sort_keys=True,separators=(',',':')).encode('ascii'))
    out=root/'frozen-v1'
    files['seal.json']=(json.dumps(seal,indent=2,ensure_ascii=False)+'\n').encode('utf-8')
    if out.exists():
        check(set(p.name for p in out.iterdir())==set(files) and all((out/k).read_bytes()==v for k,v in files.items()), 'existing freeze differs; never overwrite it')
    else:
        out.mkdir()
        for name,b in files.items():
            with (out/name).open('xb') as f:
                f.write(b)
        for name in files:
            (out/name).chmod(0o444)
    return seal

if __name__=='__main__':
    s=freeze()
    print(json.dumps({k:s[k] for k in ('files','split_labels','few_shot_ids','manifests_combined_sha256')}, ensure_ascii=False))
