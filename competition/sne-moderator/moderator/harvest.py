"""Read bounded Factory snapshots. Keep the result in data/private/."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3


def collect(root, pulls):
    captured = datetime.now(timezone.utc).isoformat()
    records = dict(tracked=[], nominal=[], ci=[])
    placeholders = ",".join("?" for _ in pulls)
    with closing(sqlite3.connect((root / "atlas.sqlite").as_uri()+"?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("begin")
        records["tracked"] = [dict(row) for row in db.execute(
            f"select n,base,head,opened from tracked where n in ({placeholders}) order by n", pulls)]
        for row in db.execute(
                f"select n,head,base,root,digest,packet,closed from finding_receipts "
                f"where n in ({placeholders}) order by n,root,digest", pulls):
            if sha256(row["packet"].encode()).hexdigest() != row["digest"]:
                raise ValueError("Recibo nominal diverge do hash.")
            packet = json.loads(row["packet"])
            if (packet["pr"], packet["base"], packet["sha"], packet["root"]) != (
                    row["n"], row["base"], row["head"], row["root"]):
                raise ValueError("Índice e recibo nominal divergem.")
            evidence = {key:row[key] for key in ("n", "head", "base", "root", "digest", "closed")}
            evidence.update({key:packet[key] for key in ("criterion", "verification", "result")})
            records["nominal"].append(evidence)
    refs = [f"refs/pull/{n}/head" for n in pulls]
    with closing(sqlite3.connect((root / "queue.sqlite").as_uri()+"?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        for row in db.execute(
                f"select ref,sha,invocation,started,steps from receipts "
                f"where ref in ({placeholders}) order by ref,started,sha", refs):
            run = {key:row[key] for key in ("ref", "sha", "invocation", "started")}
            run["stages"] = [{key:stage.get(key) for key in (
                "name", "code", "end", "tested_commit", "integration_base")}
                for stage in json.loads(row["steps"])]
            records["ci"].append(run)
    return dict(schema_version=1, captured_at=captured, sources={
        "tracked": "atlas.sqlite/tracked", "nominal": "atlas.sqlite/finding_receipts",
        "ci": "queue.sqlite/receipts"}, **records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-root", type=Path, required=True)
    parser.add_argument("pulls", nargs="+", type=int)
    args = parser.parse_args()
    print(json.dumps(collect(args.db_root.resolve(), args.pulls), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
