"""Provision a fresh public checkout in a Daytona sandbox, without model or Hub credentials."""
import json
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = json.loads((ROOT / "tasks.json").read_text(encoding="utf8"))
SNAPSHOT = "daytonaio/sandbox:0.11.0"


def prepare(sandbox, task, directory):
    """The editable install uses a dedicated environment outside the checkout."""
    root = shlex.quote(directory)
    q = shlex.quote
    commands = [
        f"mkdir -p {root} && cd {root}",
        "git init -q repo && cd repo",
        f"git fetch -q --depth=1 https://github.com/{task['repo']}.git {q(task['sha'])}",
        "git -c advice.detachedHead=false checkout -q FETCH_HEAD",
        f'test "$(git rev-parse HEAD)" = {q(task["sha"])}',
        "python -m venv ../env",
        "../env/bin/python -m pip -q --disable-pip-version-check install pytest==8.4.2 pytest-mock==3.15.1 text-unidecode==1.3",
        "../env/bin/python -m pip -q --disable-pip-version-check install -e .",
    ]
    result = sandbox.process.exec(" && ".join(commands), timeout=240)
    if result.exit_code:
        raise RuntimeError("checkout/setup failed: " + result.result[-2000:])


def public_suite(task):
    return "../env/bin/python -m pytest -c /dev/null --disable-warnings -q " + task["suite"]
