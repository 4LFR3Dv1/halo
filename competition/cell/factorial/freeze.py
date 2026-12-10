"""Build and seal the comparison, including sampling, training and decision criteria."""
import hashlib
import json
from pathlib import Path
import subprocess
D=Path(__file__).resolve().parent
ARMS=['skew_native','skew_mixed','even_native','even_mixed']
def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def main():
    subprocess.run(['node',str(D/'matrix.cjs'),'build'],check=True)
    frozen=D/'frozen'
    previous=json.loads((D.parent/'frozen/protocol.json').read_text())
    artifacts=[*sorted(frozen.glob('*.jsonl')),D/'holdout.cjs',D/'matrix.cjs',D/'sources.json',D.parent/'worker.py',D.parent/'tasks.cjs',D.parent/'benchmark.cjs',D.parent/'frozen/protocol.json',*sorted((D/'fixtures').glob('*/source.cjs'))]
    hashes={p.relative_to(D.parent).as_posix():digest(p) for p in artifacts}
    spec=dict(design='Paired 2x2: class balance by row count and frequency of packed-argument witnesses. Identical underlying candidates and dual-interface prompts; natural positional and packed forms return the same result. Each task has equal exposure across arms. The control retains the original target mixture; all arms get the new calling convention. One training seed, three paired evaluation seeds.',arms=ARMS,training_seed=37,seeds=previous['seeds'],evaluation='15 frozen candidates (5 correct, 10 faulty), shared model inputs; no target labels or source oracles are shown. 45 responses per condition. Intention-to-evaluate: invalid outputs retained.',criteria='Primary: maximize reference-confirmed witnesses on faulty candidates. Require strictly more than base, at least as many valid clean declarations on correct candidates, no greater invalid count, and in-domain fraction among submitted test objects at least as high as base. Passing is a replication candidate only. Also report unconditional in-domain counts, alarms, per-repo/seed metrics, and all four pair contrasts. Rates conditional on submitting a test must always show denominators.',replication='Conditional on the fixed corpus, training shuffle, seed and sample size. No statistical independence across the three seeds of one program.',hashes=hashes)
    target=frozen/'design.json'
    if target.exists() and json.loads(target.read_text())!=spec:raise RuntimeError('Seal mismatch')
    target.write_text(json.dumps(spec,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
