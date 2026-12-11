"""Generate neutral and privileged repairs, retaining full provider receipts privately."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"maintenance"))
from models import infer,router_key


def extract(text):
    if not text.strip():
        return ""
    blocks=re.findall(r"^```[^\n]*\n(.*?)^```[ \t]*$",text,flags=re.M|re.S)
    if len(blocks)==1:
        return blocks[0]
    return text.strip("\n")+"\n" if not blocks else ""


def generate(arm,row,rep,privileged,root,key):
    p=root/f"{row['id']}-{arm}-{rep}-{'priv' if privileged else 'free'}.json"
    prompt=row["prompt"]
    if privileged:
        prompt+="\nA maintainer verified this possible replacement against the hidden suite. Use it to check your answer:\n"+row["answer"]
    if p.exists():
        raw=json.loads(p.read_text(encoding="utf8"))
    else:
        messages=[{"role":"user","content":prompt}]
        history=[]
        for cap in (32768,65536):
            for attempt in range(3):
                try:
                    result=infer(arm,messages,key,cap,480)
                    break
                except (HTTPError,TimeoutError) as exc:
                    if getattr(exc,"code",None) in (400,401,402,403) or attempt==2:
                        raise
                    time.sleep(2**attempt)
            history.append(dict(cap=cap,response=result))
            if result["choices"][0]["finish_reason"]!="length":
                break
        raw=dict(id=row["id"],model=arm,rep=rep,privileged=privileged,history=history)
        tmp=p.with_suffix(".tmp")
        tmp.write_text(json.dumps(raw,ensure_ascii=True),encoding="utf8")
        tmp.replace(p)
    choice=raw["history"][-1]["response"]["choices"][0]
    finish=choice["finish_reason"]
    source=extract(choice["message"].get("content") or "") if finish=="stop" else ""
    print(row["id"][:8],arm,rep,"privileged" if privileged else "neutral",finish,flush=True)
    return dict(id=row["id"],variant=f"{arm}-{rep}-{'priv' if privileged else 'free'}",
                stopped=finish=="stop",source=source,receipt_sha=sha256(p.read_bytes()).hexdigest(),
                cost=sum((h["response"].get("usage") or {}).get("cost",0) or 0 for h in raw["history"]))


def main(lab,stage):
    directory=lab/"genesis"
    dest=directory/"trajectories"
    dest.mkdir(exist_ok=True)
    seal=json.loads((HERE/"seal.json").read_text())
    selected=json.loads((directory/("test" if stage=="extended" else stage)).with_suffix(".json").read_text(encoding="utf8"))
    key=router_key()
    if stage in ("test","extended"):
        ids=seal["evaluation_panel"] if stage=="test" else json.loads((HERE/"extended-panel.json").read_text())["ids"]
        selected=[r for r in selected if r["id"] in ids]
        tasks=[(a,r,rep,False) for r in selected for a in ("qwen","deepseek") for rep in range(4)]
    else:
        tasks=[("qwen",r,rep,priv) for r in selected for priv,rep in ((False,0),(False,1),(True,0))]
    with ThreadPoolExecutor(10) as pool:
        scored=list(pool.map(lambda args:generate(*args,dest,key),tasks))
    (directory/f"{stage}-attempts.json").write_text(json.dumps(scored,ensure_ascii=True),encoding="utf8")


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
