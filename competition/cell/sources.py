"""Vendor the specific MIT releases, retaining their licenses, registry integrity and git IDs."""
from pathlib import Path
import urllib.request, json, tarfile, io, hashlib, base64
ROOT=Path(__file__).resolve().parent
SPLITS={'train':{'array-move':'2.2.2','indent-string':'4.0.0','repeat-string':'1.6.1','decamelize':'1.2.0','array-union':'2.1.0'},'eval':{'arr-flatten':'1.1.0','strip-final-newline':'2.0.0','longest':'2.0.1'}}
if __name__=='__main__':
    records=[]
    for split,packages in SPLITS.items():
        for name,version in packages.items():
            meta=json.load(urllib.request.urlopen(f'https://registry.npmjs.org/{name}/{version}'))
            blob=urllib.request.urlopen(meta['dist']['tarball']).read()
            assert hashlib.sha1(blob).hexdigest()==meta['dist']['shasum'] and meta['license']=='MIT'
            out=ROOT/'fixtures'/name;out.mkdir(parents=True,exist_ok=True)
            with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as tar:
                for file,output in [('index.js','source.cjs'),('license','LICENSE')]:
                    member=next(m for m in tar if m.name.lower().split('/')[-1] in {file,file+'.md',file+'.txt'} and m.name.count('/')==1)
                    (out/output).write_bytes(tar.extractfile(member).read())
            records.append(dict(name=name,split=split,version=version,repo=meta['repository']['url'],commit=meta.get('gitHead'),tarball=meta['dist']['tarball'],sha256=hashlib.sha256(blob).hexdigest()))
    (ROOT/'sources.json').write_text(json.dumps(records,indent=2),encoding='utf8')
