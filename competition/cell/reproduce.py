"""Execute the frozen pilot on Modal or collect an existing run for local grading."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
VOLUME='cell-halo-qwen4-dev01'

async def collect(output):
    import modal
    vol=modal.Volume.from_name(VOLUME)
    run=json.loads((HERE/'frozen/protocol.json').read_text())['run_id']
    output.mkdir(exist_ok=True,parents=True)
    for name in ['base.jsonl','active.jsonl','removed.jsonl','trained.json','train.log','sft.yaml']:
        tmp=output/(name+'.partial')
        with tmp.open('wb') as stream:
            async for part in vol.read_file.aio('/'+run+'/'+name):
                stream.write(part)
        tmp.replace(output/name)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--collect-only',action='store_true')
    p.add_argument('--out',type=Path,default=HERE/'results')
    a=p.parse_args()
    subprocess.run(['node',str(HERE/'benchmark.cjs'),'build'],check=True)
    if not a.collect_only:
        for script in ('cache_model.py','cloud.py'):
            subprocess.run([sys.executable,'-m','modal','run',str(HERE/script)],check=True,env=dict(os.environ,PYTHONUTF8='1'))
    asyncio.run(collect(a.out))
    subprocess.run([sys.executable,str(HERE/'report.py'),str(a.out)],check=True)
