"""Additional unseen input distributions for the held-out contracts; no model or sampling dependency."""
import json
import random
from pathlib import Path
import quickjs
from suite import HERE,OFFSET_TASKS,SPAN_TASKS,MAP,MERGE


def make():
    out={}
    for k,(name,split,args,issue,ref) in enumerate(OFFSET_TASKS+SPAN_TASKS):
        if split not in ("eval","probe_eval"):
            continue
        rng=random.Random(701771+k)
        env=quickjs.Context()
        env.eval("function oracle("+args+"){"+(MAP if split=="eval" else MERGE)+ref+"}")
        cases=[]
        for j in range(48):
            p=rng.randrange(30);s=rng.choice([-1,1])
            es=[[rng.randrange(20),rng.randrange(6),rng.randrange(7)] for _ in range(j%7)]
            if es and j%2==0:
                a,d,_=rng.choice(es);p=a+d if j%4==0 else a
            positions=[p,rng.randrange(25),p] if j%6 else []
            marks=[[v,rng.choice([-1,1])] for v in positions]
            rg=sorted([p,rng.randrange(30)])
            batches=[]
            for b in range(1+j%4):
                at=rng.randrange(4);batch=[]
                for _ in range((j+b)%6):
                    d=rng.randrange(4);batch.append([at,d,rng.randrange(6)]);at+=d+rng.randrange(3)
                batches.append(batch)
            xs=[]
            for _ in range(j%10):
                a=rng.randrange(-12,15);xs.append([a,a+rng.randrange(8)])
            val={"bookmarks":[marks,es],"unwind":[p,es,s],
                 "text-edits":[p,[[a,d,rng.choice(["🍃🍃","abc","x","🌎xz",""])] for a,d,n in es],s],
                 "selection":[rg,es],"stationary":[positions,es,s],"changed-steps":[p,es,s],
                 "transactions":[p,batches,s],"undo-transaction":[p,batches[0],s]}.get(name)
            if val is None:
                val=[xs,bool(j%2),p-10] if name=="inside" else [xs,bool(j%2)]
            expected=json.loads(env.eval("JSON.stringify(oracle(..."+json.dumps(val)+"))"))
            cases.append([val,expected])
        out[name]=cases
    return out


if __name__=="__main__":
    (HERE/"stress-fixtures.json").write_text(json.dumps(make(),ensure_ascii=True)+"\n")
