"""Grade the three saved phases locally. Input directory holds base/active/removed.jsonl."""
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
def main():
    directory=Path(sys.argv[1]).resolve()
    phases=('base','active','removed')
    responses=[]
    for phase in phases:
        data=[json.loads(l) for l in (directory/(phase+'.jsonl')).read_text(encoding='utf8').splitlines()]
        assert all(r['phase']==phase for r in data)
        responses.extend(data)
    combined=directory/'responses.jsonl'
    combined.write_text(''.join(json.dumps(x)+'\n' for x in responses),encoding='utf8')
    subprocess.run(['node',str(HERE/'benchmark.cjs'),'score',str(combined),str(directory/'scored.json')],check=True)
    scores=json.loads((directory/'scored.json').read_text(encoding='utf8'))
    table={}
    for phase in phases:
        table[phase]={}
        for seed in (11,29,47,'all'):
            r=[x for x in scores if x['phase']==phase and (seed=='all' or x['seed']==seed)]
            table[phase][seed]=dict(witnesses=sum(x['witness'] for x in r),faulty=sum(not x['correctCandidate'] for x in r),
                                  alarms=sum(x['alarm'] for x in r),clean=sum(x['correctCandidate'] for x in r),
                                  invalid=sum(not x['valid'] for x in r),correct=sum(x['correct'] for x in r),n=len(r))
    def by_key(records,phase):
        return {(r['id'],r['seed']):r for r in records if r['phase']==phase}
    b,r=by_key(responses,'base'),by_key(responses,'removed')
    identical=sum(b[k]['token_ids']==r[k]['token_ids'] for k in b)
    sb,sr=by_key(scores,'base'),by_key(scores,'removed')
    fields=('valid','witness','declaredClean','alarm','correct')
    decision_changes=sum(any(sb[k][f]!=sr[k][f] for f in fields) for k in b)
    natural=[]
    for i,j in [(11,29),(11,47),(29,47)]:
        natural.append(sum(any(sb[k,i][f]!=sb[k,j][f] for f in fields) for k in {x[0] for x in sb}))
    base,active=table['base']['all'],table['active']['all']
    passes=(active['witnesses']>base['witnesses'] and active['alarms']<=base['alarms'] and active['invalid']<=base['invalid']
            and decision_changes<=3*max(natural))
    active_rows=by_key(scores,'active')
    gains=sum(not sb[k]['correct'] and active_rows[k]['correct'] for k in b)
    losses=sum(sb[k]['correct'] and not active_rows[k]['correct'] for k in b)
    result=dict(scores=table,paired_gains=gains,paired_losses=losses,restored_identical_tokens=identical,restored_decision_changes=decision_changes,
                paired_runs=len(b),base_seed_pair_decision_changes_out_of_12=natural,advance=passes)
    (directory/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result))
if __name__=='__main__':main()
