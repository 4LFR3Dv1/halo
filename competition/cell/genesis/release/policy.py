"""Comparable generation controls for the frozen independent benchmark."""
import hashlib
import json

NATIVE_BASE="Qwen4-Ancestral"
HOSTED={
    "Qwen4-Hosted":{"model":"qwen/qwen4-35b-a3b","endpoint":"primeintellect/fast","effort":"xhigh"},
    "DeepSeek-1017":{"model":"deepseek/deepseek-v4.1-flash-1017","endpoint":"fireworks","effort":"max"}
}
DEFAULT_SEED=10673
GENERATION={
    "format":1,"temperature":.7,"top_p":1.0,"top_k":0,"budgets":[32768,65536],"attempts_per_task":4,
    "retry":"only when the first attempt exhausts output length; retry is a fresh generation",
    "native":{"effort":"xhigh","seed_rule":"root_seed + first 6 hex digits of task id + 1000003 * repetition + retry"},
    "hosted":{"routes":HOSTED,"seed_rule":"independent requests without a provider seed"},
}
HALO_LOW_SEEDS=(11,29,47)
HALO_LOW_GENERATION={
    "format":1,"temperature":.7,"top_p":1.0,"top_k":0,"budgets":[3072],"attempts_per_task":1,
    "retry":"none","native":{"effort":"low","seed_rule":"root_seed + first 6 hex digits of task id"},
}
ARCHIVE="archive-provider-defaults"


def digest(obj):
    canonical=json.dumps(obj,ensure_ascii=True,sort_keys=True,separators=(",",":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def checkpoint(root,name,profile):
    from bundle import read_json,in_bundle
    lineage=read_json(root/"lineage.json")
    if name==NATIVE_BASE:
        return "base",lineage["base"]["revision"]
    if name in HOSTED:
        return "hosted",digest(HOSTED[name])
    manifest=read_json(in_bundle(root,f"models/{name}/manifest.json"))
    entry=manifest["profiles"][profile]
    weights={k:lineage["artifacts"][k]["sha256"] for k in entry["active_artifacts"]}
    return profile,digest(dict(base=lineage["base"]["revision"],weights=weights))
