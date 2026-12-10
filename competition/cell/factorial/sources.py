"""Freeze held-out MIT releases and preserve original source bytes and license."""
import base64
import hashlib
import io
import json
from pathlib import Path
import tarfile
import urllib.request

ROOT=Path(__file__).resolve().parent
RELEASES={'median':('0.0.2','median.js'),'array-uniq':('2.1.0','index.js'),'strip-bom':('3.0.0','index.js'),'arr-rotate':('1.0.0','index.js'),'arr-diff':('4.0.0','index.js')}
if __name__=='__main__':
    output=[]
    for name,(version,entry) in RELEASES.items():
        meta=json.load(urllib.request.urlopen(f'https://registry.npmjs.org/{name}/{version}'))
        data=urllib.request.urlopen(meta['dist']['tarball']).read()
        assert meta['license']=='MIT' and hashlib.sha1(data).hexdigest()==meta['dist']['shasum']
        with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as archive:
            folder=ROOT/'fixtures'/name
            folder.mkdir(exist_ok=True,parents=True)
            (folder/'source.cjs').write_bytes(archive.extractfile('package/'+entry).read())
            license_name=next(n for n in archive.getnames() if n.lower() in ['package/license','package/license.md','package/license.txt'])
            (folder/'LICENSE').write_bytes(archive.extractfile(license_name).read())
        output.append(dict(name=name,version=version,repo=meta['repository']['url'],tarball=meta['dist']['tarball'],sha256=hashlib.sha256(data).hexdigest()))
    (ROOT/'sources.json').write_text(json.dumps(output,indent=2),encoding='utf8')
