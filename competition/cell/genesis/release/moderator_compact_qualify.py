"""Qualify the compact grammar on Daytona with Qwen's pinned tokenizer and Transformers."""
import argparse
from hashlib import sha256 as hash_bytes
from itertools import combinations
import json
from pathlib import Path
import re
import shutil
import sys

from bundle import read_json,sha256
from evaluate import write
from moderator_compact import CAP,LABELS,VERSION,TokenGrammar,compact_answer,document,evidence_ids,messages
from moderator_cpu import ARMS,E01_REV,POLICY,QWEN_REV,git,score_matrix

HERE=Path(__file__).resolve().parent


def run_cpu(root):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer
    import torch
    from transformers import GPT2Config,GPT2LMHeadModel

    tok=Tokenizer.from_file(str(root/"tokenizer.json"))
    eos=tok.token_to_id("<|im_end|>")
    encode=lambda value:tok.encode(value,add_special_tokens=False).ids
    env=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True)
    raw=(root/"chat_template.jinja").read_text(encoding="utf8")
    raw=re.sub(r"{%(-?)\s*generation\s*(-?)%}",r"{%\1 if true \2%}",raw)
    raw=re.sub(r"{%(-?)\s*endgeneration\s*(-?)%}",r"{%\1 endif \2%}",raw)
    template=env.from_string(raw)
    rows=[]
    for case in map(json.loads,(root/"train.jsonl").read_bytes().splitlines()):
        prompt=encode(template.render(messages=messages(case),reasoning_effort="off",add_generation_prompt=True,tools=None))
        target=[*encode(compact_answer(case["gold"])),eos]
        if not TokenGrammar(case["input"],encode,eos).accepts(target):
            raise ValueError("The compact training target is outside the grammar")
        rows.append(dict(id=case["id"],input_ids=prompt+target,attention_mask=[1]*(len(prompt)+len(target)),
                         labels=[-100]*len(prompt)+target))
    if len(rows)!=64:
        raise ValueError("Expected 64 qualified examples")
    dev=list(map(json.loads,(root/"dev.jsonl").read_bytes().splitlines()))
    # Reserved cases are represented only by their allowed-ID schema. Their prompts and gold are absent here.
    schemas=[c["input"] for c in dev]+[dict(evidencias=[dict(id=i) for i in ids]) for ids in read_json(root/"schemas.json")]
    worst=paths=0
    for schema in schemas:
        grammar=TokenGrammar(schema,encode,eos)
        ids=evidence_ids(schema)
        for label in LABELS:
            for size in range(1,len(ids)+1):
                for choice in combinations(ids,size):
                    text=document(label,choice)
                    expected=encode(text)
                    assert tok.decode(expected,skip_special_tokens=False)==text
                    assert grammar.accepts(expected+[eos])
        assert grammar.accepts(encode(document("evidencia_insuficiente",[]))+[eos])
        worst=max(worst,grammar.max_tokens)
        paths+=grammar.documents

    # Exercise the actual Transformers prefix hook with a tiny synthetic causal LM and the real tokenizer IDs.
    torch.set_num_threads(1)
    torch.manual_seed(11)
    vocab=tok.get_vocab_size()
    model=GPT2LMHeadModel(GPT2Config(vocab_size=vocab,n_embd=8,n_layer=1,n_head=1,n_positions=128,
                                    eos_token_id=eos,pad_token_id=eos,bos_token_id=eos)).eval()
    trials=0
    for case in dev[:3]:
        grammar=TokenGrammar(case["input"],encode,eos)
        prompt=torch.tensor([[eos,42]])
        for seed in (11,29,47):
            torch.manual_seed(seed)
            result=model.generate(input_ids=prompt,attention_mask=torch.ones_like(prompt),do_sample=True,
                temperature=.3,top_p=.95,top_k=0,max_new_tokens=CAP,eos_token_id=eos,pad_token_id=eos,
                prefix_allowed_tokens_fn=grammar.callback(prompt.shape[1]))
            generated=result[0,prompt.shape[1]:].tolist()
            assert generated[-1]==eos and grammar.accepts(generated) and len(generated)<=grammar.max_tokens
            obj=json.loads(tok.decode(generated[:-1],skip_special_tokens=False))
            assert set(obj)=={"veredito","evidencias"} and obj["veredito"] in LABELS
            assert set(obj["evidencias"])<=set(evidence_ids(case["input"]))
            trials+=1
    write(root/"train-tokenized.json",rows)
    write(root/"cpu-compact.json",dict(format=VERSION,qwen_revision=QWEN_REV,masked_training_examples=len(rows),
        training_supervised_tokens=sum(sum(token!=-100 for token in r["labels"]) for r in rows),
        grammar_choices_verified=paths,schemas=len(schemas),maximum_completion_tokens_including_eos=worst,
        cap=CAP,transformers_prefix_trials=trials,torch_version=torch.__version__))


def qualify(sne, previous, out):
    from daytona.v0 import CreateSandboxFromImageParams, Image
    from huggingface_hub import hf_hub_download

    sys.path.insert(0,str(HERE.parent))
    from daytona_judge import client

    sealed=read_json(previous/"qualification.json")
    if sha256(previous/"panel.json")!=sealed["panel_sha256"]:
        raise ValueError("Original panel changed")
    panel=read_json(previous/"panel.json")
    training=git(sne,"data/e01/release/train.jsonl")
    development=git(sne,"data/e01/release/dev.jsonl")
    for name, body in (("train.jsonl",training),("dev.jsonl",development)):
        if hash_bytes(body).hexdigest()!=sealed["input_sha256"][name]:
            raise ValueError(f"Archive digest mismatch for {name}")
    assets={"train.jsonl":training,"dev.jsonl":development,
            "schemas.json":json.dumps([evidence_ids(c["input"]) for c in panel]).encode()}
    for name in ("tokenizer.json","chat_template.jinja"):
        token=Path(hf_hub_download("Qwen/Qwen4-35B-A3B","tokenizer-compat/"+name,revision=QWEN_REV))
        assets[name]=token.read_bytes()
    for name in ("moderator_compact.py","moderator_compact_qualify.py","moderator_cpu.py","bundle.py","evaluate.py","policy.py"):
        assets[name]=(HERE/name).read_bytes()
    service=client()
    box=service.create(CreateSandboxFromImageParams(image=Image.base("python:3.12-slim-bookworm"),
        public=False,ephemeral=True,auto_stop_interval=8,ttl_minutes=25),timeout=160)
    try:
        result=box.process.exec("mkdir -p /tmp/compact && pip -q install --index-url https://download.pytorch.org/whl/cpu torch && pip -q install transformers==5.26.0",timeout=420)
        if result.exit_code:
            raise RuntimeError(result.result)
        for name,body in assets.items():
            box.fs.upload_file(body,"/tmp/compact/"+name)
        result=box.process.exec("cd /tmp/compact && python moderator_compact_qualify.py cpu .",timeout=120)
        if result.exit_code:
            raise RuntimeError(result.result)
        out.mkdir(parents=True,exist_ok=False)
        for name in ("train-tokenized.json","cpu-compact.json"):
            (out/name).write_bytes(box.fs.download_file("/tmp/compact/"+name))
        shutil.copyfile(previous/"panel.json",out/"panel.json")
        report=read_json(out/"cpu-compact.json")
        write(out/"qualification.json",dict(sealed,response_contract=VERSION,daytona_sandbox=box.id,
            policy={**POLICY,"max_new_tokens":CAP},train_sha256=sha256(out/"train-tokenized.json"),
            grammar_sha256=hash_bytes(assets["moderator_compact.py"]).hexdigest(),
            development_sha256=hash_bytes(development).hexdigest(),cpu=report))
        # CPU evaluator controls retain exact grounding. The invalid arm includes a deliberately truncated result.
        fixture=[]
        for arm in ARMS:
            for seed in POLICY["seeds"]:
                for case in panel:
                    compact=compact_answer(case["gold"])
                    if arm==ARMS[0]:
                        compact=document(case["gold"]["veredito"],["ID-inexistente"])
                    fixture.append(dict(arm=arm,seed=seed,id=case["id"],response=compact,finished=arm!=ARMS[1]))
        write(out/"dry-run.json",fixture)
        score_matrix(sne,out,out/"dry-run.json",out/"dry-run-scores.json")
        scored=read_json(out/"dry-run-scores.json")["results"]
        assert all(s["grounded_accuracy"]==1 and s["both_grounded_per_pair"]==4 for s in scored[ARMS[2]].values())
        assert all(s["invalid_count"]==len(panel) for arm in ARMS[:2] for s in scored[arm].values())
        print(json.dumps(report),flush=True)
    finally:
        service.delete(box)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("qualify","cpu"))
    p.add_argument("paths",nargs="+",type=Path)
    a=p.parse_args()
    (qualify if a.action=="qualify" else run_cpu)(*a.paths)
