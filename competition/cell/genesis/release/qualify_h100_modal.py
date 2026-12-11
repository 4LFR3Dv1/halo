"""Run CG-01 with one ephemeral Modal H100 and the existing read-only base cache."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import modal
from huggingface_hub import get_token

from qualify_h100 import IMAGE, archive


HALO_REVISION = "f46dfdbb0bd1217101ed308fd449485d0602d01e"
VOLUME = "cell-halo-qwen4-dev01"
GPU = "H100"
TIMEOUT = 1080


def remote_probe(probe_archive):
    import json
    import os
    import subprocess
    import time
    from pathlib import Path
    from zipfile import ZipFile

    start = time.monotonic()
    device = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True,
        timeout=10,
    ).strip()
    if "H100" not in device or "\n" in device:
        raise RuntimeError(f"Expected exactly one H100, received {device!r}")
    print(device, flush=True)

    root = Path("/tmp/cell-cg01")
    root.mkdir(mode=0o700)
    incoming = root / "bundle.zip"
    incoming.write_bytes(probe_archive)
    with ZipFile(incoming) as bundle:
        bundle.extract("run.sh", root)
    env = dict(os.environ, CELL_BASE_VOLUME="/vol/model", CELL_HALO_SOURCE="/halo")
    try:
        process = subprocess.run(
            ["bash", str(root / "run.sh")], env=env, cwd=root, timeout=TIMEOUT - 60
        )
        exit_code = process.returncode
    except subprocess.TimeoutExpired:
        exit_code = 124
    result = dict(device=device, exit_code=exit_code, wall_seconds=round(time.monotonic() - start, 3))
    for filename in ("result.json", "downloads.json"):
        path = root / filename
        if path.is_file():
            result[filename] = json.loads(path.read_text(encoding="utf8"))
    return result


def main(bundle, output):
    token = get_token()
    if not token:
        raise RuntimeError("Hugging Face authentication is required to read the existing private Cell deltas")
    output.mkdir(parents=True, exist_ok=False)
    receipt = output / "modal-receipt.json"
    state = dict(
        stage="CG-01", provider="Modal", gpu=GPU, image=IMAGE, halo_revision=HALO_REVISION,
        ancestor_volume=VOLUME, compute_timeout_seconds=TIMEOUT, max_containers=1, retries=0,
        started=datetime.now(timezone.utc).isoformat(),
    )

    def save():
        receipt.write_text(json.dumps(state, indent=2) + "\n", encoding="utf8")

    save()
    image = (
        modal.Image.from_registry(IMAGE)
        .entrypoint([])
        .run_commands(
            "mkdir -p /halo && curl -fsSL --retry 2 "
            f"https://codeload.github.com/whitecircle/halo/tar.gz/{HALO_REVISION} "
            "-o /tmp/halo.tgz && tar -xzf /tmp/halo.tgz -C /halo --strip-components=1 && rm /tmp/halo.tgz"
        )
    )
    app = modal.App("cell-cg01-h100-qualification")
    run = app.function(
        image=image, gpu=GPU, cpu=8, memory=98304, timeout=TIMEOUT, startup_timeout=240,
        max_containers=1, single_use_containers=True, retries=0, scaledown_window=2, serialized=True,
        volumes={"/vol": modal.Volume.from_name(VOLUME).read_only()},
        secrets=[modal.Secret.from_dict({"HF_TOKEN": token})],
    )(remote_probe)
    try:
        with modal.enable_output(), app.run():
            state["app_id"] = app.app_id
            save()
            outcome = run.remote(archive(bundle))
        for filename in ("result.json", "downloads.json"):
            if filename in outcome:
                data = outcome.pop(filename)
                (output / filename).write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
        state.update(outcome)
    except Exception as error:
        state["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        state["finished"] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.bundle, args.out)
