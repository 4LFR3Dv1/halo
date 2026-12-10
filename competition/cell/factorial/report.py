"""Audit the five paired measurements and calculate the prespecified factorial contrasts."""
from collections import Counter
from pathlib import Path
import json
import hashlib
import re
import subprocess

D=Path(__file__).resolve().parent
OUT=D/'results'
ARMS=['skew_native','skew_mixed','even_native','even_mixed']
def metrics(rows):
    n=len(rows)
    return dict(n=n,faulty=sum(not x['cleanCandidate'] for x in rows),clean=sum(x['cleanCandidate'] for x in rows),
        witnesses=sum(x['witness'] for x in rows),preserved=sum(x['declaredClean'] and x['cleanCandidate'] for x in rows),
        calls=sum(x['call'] for x in rows),in_domain=sum(x['inDomain'] for x in rows),right_expectation=sum(x['expectedRight'] for x in rows),
        correct=sum(x['correct'] for x in rows),invalid=sum(x['invalid'] for x in rows),alarms=sum(x['alarm'] for x in rows))
def rates(m):
    return dict(witness=m['witnesses']/m['faulty'],preserve=m['preserved']/m['clean'],
        call_validity=m['in_domain']/m['calls'] if m['calls'] else None,accuracy=m['correct']/m['n'],invalid=m['invalid']/m['n'])
def read_supervision(arm):
    folder=OUT/arm
    counts=json.loads((folder/'tokens.json').read_text())
    receipt=folder/'training_receipt.json'
    if (folder/'train.log').is_file():
        raw=(folder/'train.log').read_bytes()
        log=raw.decode('utf8',errors='replace')
        total=re.findall(r"'num_unmasked_output_tokens_seen':\s*'?([0-9]+)'?",log)
        progress=re.findall(r'100%[^\n]*?([0-9]+)/([0-9]+)',log)
        duration=re.findall(r"'train_runtime':\s*'?([0-9.]+)",log)
        assert total and ('26','26') in progress and duration and 'SFT training completed successfully' in log
        measured=dict(total=int(total[-1]),updates=26,seconds=float(duration[-1]),log_sha256=hashlib.sha256(raw).hexdigest())
        if receipt.exists():assert json.loads(receipt.read_text())==measured
        receipt.write_text(json.dumps(measured,indent=2)+'\n')
    else:
        measured=json.loads(receipt.read_text())
        assert measured['updates']==26
    actual=measured['total']
    # A difference is reported explicitly; a reconstructed count must never be silently presented as measured.
    matches=sum(counts.values())==actual
    train_rows=[json.loads(l) for l in (D/'frozen'/(arm+'.jsonl')).read_text().splitlines()]
    targets=[json.loads(r['messages'][-1]['content']) for r in train_rows]
    return dict(rows=len(targets),clean_rows=sum('clean' in t for t in targets),arity=dict(Counter(len(t['args']) for t in targets if 'args'in t)),
                by_class=counts,trainer_total=actual,exact=matches)
def main():
    subprocess.run(['node',str(D/'matrix.cjs'),'score',str(OUT)],check=True)
    rows=json.loads((OUT/'scored.json').read_text())
    tbl={}
    supervision={a:read_supervision(a) for a in ARMS}
    for a in ['base',*ARMS]:
        subset=[x for x in rows if x['arm']==a]
        tbl[a]={'all':metrics(subset),'seed':{str(s):metrics([x for x in subset if x['seed']==s]) for s in (11,29,47)},
                'repo':{t:metrics([x for x in subset if x['repo']==t]) for t in sorted({x['repo'] for x in subset})}}
    rs={a:rates(d['all']) for a,d in tbl.items()}
    passed={}
    for a in ARMS:
        m,b=rs[a],rs['base']
        passed[a]=m['witness']>b['witness'] and m['preserve']>=b['preserve'] and m['invalid']<=b['invalid'] and m['call_validity'] is not None and m['call_validity']>=b['call_validity']
    pairs=[('balance_at_native','even_native','skew_native'),('balance_at_mixed','even_mixed','skew_mixed'),
           ('diversity_at_skew','skew_mixed','skew_native'),('diversity_at_even','even_mixed','even_native')]
    contrasts={name:{k:round(100*(rs[a][k]-rs[b][k]),3) if rs[a][k] is not None and rs[b][k] is not None else None for k in rs[a]} for name,a,b in pairs}
    interaction={k:round(contrasts['balance_at_mixed'][k]-contrasts['balance_at_native'][k],3)
                 if all(contrasts[c][k] is not None for c in ('balance_at_mixed','balance_at_native')) else None for k in rs['base']}
    index={(r['arm'],r['id'],r['seed']):r['correct'] for r in rows}
    switches={}
    for name,a,b in pairs+[(arm+'_vs_base',arm,'base') for arm in ARMS]:
        pairs_ab=[(index[a,r['id'],r['seed']],r['correct']) for r in rows if r['arm']==b]
        switches[name]=dict(gain=sum(x and not y for x,y in pairs_ab),loss=sum(y and not x for x,y in pairs_ab))
    result=dict(table=tbl,supervision=supervision,contrasts_pp=contrasts,interaction_pp=interaction,paired_switches=switches,passes=passed)
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    for a in tbl: print(a,tbl[a]['all'])
    print('supervision',supervision,'gate',passed)
if __name__=='__main__':main()
