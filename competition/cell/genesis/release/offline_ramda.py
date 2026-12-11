"""Convert sealed Ramda proposals in a private CPU sandbox. Raw texts stay in the private dataset."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile


def pack(inputs, destination):
    with ZipFile(inputs) as files:
        read = lambda name: json.loads(files.read(name))
        groups = [json.loads(line) for line in files.read('groups.jsonl').splitlines()]
        assert sha256(files.read('groups.jsonl')).hexdigest() == read('seal.json')['sha256']
        scores = read('scores.json')
        originals = {}
        for shard in read('shards.json'):
            content = files.read(shard['id'])
            assert sha256(content).hexdigest() == shard['sha256']
            for row in json.loads(content):
                key = (row['id'], shard['arm'], row['rep'])
                assert key not in originals
                originals[key] = row, shard
    archive, dataset, candidates = [], [], []
    counts = Counter()
    seen = set()
    for g in groups:
        task, arm = g['id'], g['arm']
        assert g['repo'] == 'ramda/ramda' and arm in ('ancestor', 'hereditary')
        assert (task, arm) not in seen
        seen.add((task, arm))
        reference = scores[task + '_reference']
        previous = scores[task + '_previous']
        assert reference[0] == reference[1] == previous[0] and reference[0] > 0 and previous[3] > 0
        provenance, completions, rewards, tokens = [], [], [], []
        assert [a['rep'] for a in g['attempts']] == [0, 1, 2, 3]
        for a in g['attempts']:
            raw, shard = originals.pop((task, arm, a['rep']))
            assert raw['variant'] == f"{arm}-bounded-{a['rep']}" and raw['cap'] == 3072
            assert raw['stopped'] == a['stop']
            result = scores[task + '_' + raw['variant']]
            reward = result[1] / reference[0] if result and result[0] == reference[0] else 0.
            assert reward == a['reward'] and a['outcomes'] == (result[4] if result and len(result)>4 else None)
            provenance.append(dict(rep=a['rep'], job=shard['id'], revision=shard['revision'],
                                   path=shard['path'], shard_sha256=shard['sha256'], tokens=raw['tokens'],
                                   stopped=raw['stopped'], reward=reward, visible_sha256=sha256(raw['visible'].encode()).hexdigest(),
                                   reasoning_sha256=sha256(raw['reasoning'].encode()).hexdigest()))
            if raw['stopped']:
                assert raw['reasoning'] and raw['visible'].strip()
                completions.append([dict(role='assistant', reasoning_content=raw['reasoning'], content=raw['visible'])])
                rewards.append(reward)
                tokens.append(raw['tokens'])
        status = 'incomplete' if len(completions) != 4 else 'constant' if len(set(rewards)) == 1 else 'informative'
        counts[status] += 1
        index = None
        if status != 'incomplete':
            index = len(dataset)
            dataset.append(dict(prompt=[dict(role='user',content=g['prompt'])], completions=completions, rewards=rewards))
            if status == 'informative' and all(a['outcomes'] and len(a['outcomes']) == reference[0] for a in g['attempts']):
                candidates.append((sum(tokens), task, arm, index))
        archive.append(dict(task=task, arm=arm, checkpoint=g['checkpoint'], status=status, row=index, attempts=provenance))
    assert not originals and len(seen) == 38 and len({task for task, _ in seen}) == 19
    total_tokens, task, arm, index = min(candidates)
    data = ''.join(json.dumps(row, ensure_ascii=True)+'\n' for row in dataset).encode()
    manifest = dict(groups=dict(counts), source_groups=38, source_attempts=152, rows=len(dataset),
                    completions=len(dataset)*4, training_repo='ramda/ramda', dataset_sha256=sha256(data).hexdigest(),
                    selection='smallest total archived token count among complete, mixed groups with four complete suites',
                    probe=dict(task=task, arm=arm, row=index, generated_tokens=total_tokens, rewards=dataset[index]['rewards']))
    with ZipFile(destination,'w',ZIP_DEFLATED) as out:
        out.writestr('train.jsonl',data)
        out.writestr('provenance.json',json.dumps(archive,indent=2))
        out.writestr('manifest.json',json.dumps(manifest,indent=2))
    return manifest


def prepare(lab, destination):
    import tempfile
    from huggingface_hub import hf_hub_download
    from daytona.v0 import CreateSandboxFromImageParams, Image
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent))
    from daytona_judge import client
    shards = here.parent / 'bounded-all-rollout-receipt.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        input_zip = Path(tmp) / 'raw.zip'
        with ZipFile(input_zip,'w',ZIP_DEFLATED) as files:
            files.write(shards,'shards.json')
            files.write(here.parent/'bounded-all-experience-receipt.json','seal.json')
            files.write(lab/'genesis/bounded-all-experiences.jsonl','groups.jsonl')
            files.write(lab/'genesis/bounded-all-scores.json','scores.json')
            for s in json.loads(shards.read_text()):
                source = hf_hub_download('4lFREDv3/cell-structural-probe-dev01',s['path'],revision=s['revision'],repo_type='dataset')
                files.write(source,s['id'])
        service = client()
        box = service.create(CreateSandboxFromImageParams(image=Image.base('python:3.12-slim-bookworm'),
                             public=False,ephemeral=True,auto_stop_interval=5,ttl_minutes=10),timeout=120)
        try:
            box.fs.upload_file(input_zip.read_bytes(),'/tmp/raw.zip')
            box.fs.upload_file(Path(__file__).read_bytes(),'/tmp/convert.py')
            result = box.process.exec('python /tmp/convert.py worker /tmp/raw.zip /tmp/ramda.zip',timeout=60)
            if result.exit_code:
                raise RuntimeError(result.result)
            destination.write_bytes(box.fs.download_file('/tmp/ramda.zip'))
            with ZipFile(destination) as packed:
                manifest=json.loads(packed.read('manifest.json'))
                assert sha256(packed.read('train.jsonl')).hexdigest()==manifest['dataset_sha256']
            print(json.dumps(dict(manifest, daytona_sandbox=box.id)))
        finally:
            service.delete(box)


if __name__ == '__main__':
    if sys.argv[1] == 'worker':
        pack(*map(Path,sys.argv[2:]))
    elif sys.argv[1] == 'prepare':
        prepare(*map(Path,sys.argv[2:]))
    else:
        raise SystemExit('Use prepare LAB DESTINATION or worker INPUT.zip OUTPUT.zip')
