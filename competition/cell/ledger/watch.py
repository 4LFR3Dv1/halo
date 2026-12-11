"""Read Cell job telemetry from the authenticated HF namespace. Emits sanitized JSONL."""
import ast
import hashlib
import json
import re
import time

from huggingface_hub import HfApi

ARCHIVED = {"6b1ab81ba2c5a64bfd8c6139", "6b1abe6386bd7fc235429154", "6b1ac8e086bd7fc23542c7cb"}
TERMINAL = {"COMPLETED", "ERROR", "FAILED", "CANCELED", "CANCELLED", "SCHEDULING_FAILURE", "DELETED"}
api = HfApi()
seen = set()


def emit(value):
    print(json.dumps(value, ensure_ascii=True), flush=True)


def event(job, kind, key, data, when=None):
    key = job.id + "/" + key
    if key in seen:
        return
    emit(dict(key=key, run=job.id, type=kind, time=when.isoformat() if when else None, data=data))
    seen.add(key)


def parse(line):
    line = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", line).strip()
    if line.startswith("CELL_EVENT "):
        raw = json.loads(line[11:])
        kind = raw.get("type")
        if kind == "generation":
            data = {"title": "Geração"}
            if raw.get("phase") in ("calibration", "evaluation"):
                data["phase"] = raw["phase"]
            source = raw.get("source")
            checksum = raw.get("reasoning_sha256")
            if (isinstance(source, str) and isinstance(checksum, str)
                    and re.fullmatch(r"https://huggingface\.co/datasets/[\w.-]+/[\w.-]+/blob/[a-f0-9]{40}/outputs/reasoning/(?:evaluation|calibration)/[\w-]+/\d+-\d+\.txt", source)
                    and re.fullmatch(r"[a-f0-9]{64}", checksum)):
                data.update(source=source, reasoning_sha256=checksum)
            for key in ("id", "arm"):
                if isinstance(raw.get(key), str):
                    data[key] = raw[key]
            for key in ("seed", "reasoning_tokens", "final_tokens", "generated_tokens", "cap"):
                if type(raw.get(key)) is int and raw[key] >= 0:
                    data[key] = raw[key]
            for key in ("closed", "truncated"):
                if isinstance(raw.get(key), bool):
                    data[key] = raw[key]
            return kind, data
        if kind in {"checkpoint", "progress", "training", "artifact", "phase", "failure"}:
            keys = ("title", "progress", "total", "step", "loss", "epoch", "parent", "id", "source", "arm")
            return kind, {k:raw[k] for k in keys if isinstance(raw.get(k), (str,int,float))}
    if line.startswith("HALO_LOW_ATTEMPT "):
        result = json.loads(line.removeprefix("HALO_LOW_ATTEMPT "))
        return "generation", dict(title=f"Geração Low · {result['finish']}", arm=result["model"],
                                  id=result["task"], seed=result["root_seed"], cap=result["cap"],
                                  generated_tokens=result["tokens"], truncated=result["finish"] == "length")
    if line.startswith("HALO_LOW_LOAD "):
        _, model, profile, pending = line.split()
        return "phase", dict(title=f"Carregando {model} ({profile}) · {pending} respostas previstas")
    if "'loss':" in line and "{" in line:
        metric = ast.literal_eval(line[line.index("{"):])
        return "training", dict(title="Atualização do treino", loss=float(metric["loss"]), epoch=float(metric["epoch"]))
    found = re.fullmatch(r"SAVED (\d+)", line)
    if found:
        return "progress", dict(title="Respostas salvas", progress=int(found[1]))
    if line.startswith(("MATRIX SAVED ", "MATRIX START ", "START STAGE ", "SAVED STAGE ", "CALIBRATED ")):
        return "phase", dict(title=line[:160])
    found = re.fullmatch(r"(active|base|removed) ([0-9a-f]{16,24})", line)
    if found:
        return "progress", dict(title="Candidato avaliado", arm=found[1], id=found[2])


def follow(job, name):
    stage = job.status.stage
    event(job, "registered", "registered", dict(title=name, gpu=job.flavor, job=job.id), job.created_at)
    if job.started_at:
        event(job, "started", "started", dict(title="Execução iniciada", gpu=job.flavor), job.started_at)
    if job.id+"/terminal" in seen:
        return
    for i, line in enumerate(api.fetch_job_logs(job_id=job.id, follow=False)):
        try:
            value = parse(line)
        except (ValueError, SyntaxError, KeyError, TypeError, AttributeError):
            continue
        if value:
            fingerprint = hashlib.sha256(line.encode()).hexdigest()[:12]
            event(job, value[0], f"log/{i}/{fingerprint}", value[1])
    if stage in TERMINAL:
        data = dict(title=stage, stage=stage, gpu=job.flavor)
        if job.finished_at and job.started_at and job.flavor == "h200":
            data["cost"] = (job.finished_at-job.started_at).total_seconds()*5/3600
        event(job, "finished" if stage == "COMPLETED" else "failure", "terminal", data, job.finished_at)


def refresh():
    partial = False
    for job in api.list_jobs():
        name = (job.labels or {}).get("name", "")
        if job.id in ARCHIVED or not name.startswith("cell-"):
            continue
        try:
            follow(job, name)
        except Exception:
            # A temporarily inaccessible job must not hide telemetry from its peers.
            partial = True
    return "leitura parcial dos jobs" if partial else "conectado"


if __name__ == "__main__":
    while True:
        try:
            emit({"monitor": refresh()})
        except Exception as exc:
            emit({"monitor":"indisponível ("+type(exc).__name__+")"})
        time.sleep(30)
