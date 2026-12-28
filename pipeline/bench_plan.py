"""Matched training + validation benchmark on fit and validation data only."""

import argparse
import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import local
from .local_data import LOCAL, write


def subset(rows, pilot):
    result = []
    for role, n in [("fit", 8), ("validation", 1)]:
        group = []
        for cat in sorted({r["category"] for r in rows}):
            group.extend(
                [r for r in rows if r["role"] == role and r["category"] == cat][:n]
            )
        result.append(group)
    return result


def compare(job, mode):
    output = LOCAL / ("timing-" + job + "-" + mode + ".json")
    results = []
    for compact in (
        [False, True, True, False] if mode == "pair" else [mode == "compact"]
    ):
        with (
            tempfile.TemporaryDirectory(dir=LOCAL) as d,
            patch.object(local, "LOCAL", Path(d)),
            patch.object(local, "select", subset),
        ):
            args = SimpleNamespace(
                job=job,
                pilot=False,
                steps=None,
                epochs=1,
                batch=None,
                threads=6,
                compact=compact,
                device="auto" if job == "vae" else "gpu",
                resume=False,
            )
            start = time.perf_counter()
            local.run(args)
            wall = time.perf_counter() - start
            state = json.loads(next(Path(d).glob("*/status.json")).read_text())
            res = dict(
                compact=compact,
                wall=wall,
                loop=state["seconds"],
                validation=state["history"][-1]["validation"],
                fit=state["config"]["fit"],
                val=state["config"]["validation"],
                steps=state["step"],
            )
            print(res, flush=True)
            results.append(res)
            write(output, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=["vae", "dino252"])
    p.add_argument(
        "mode", choices=["pair", "compact", "reference"], default="pair", nargs="?"
    )
    a = p.parse_args()
    with local.exclusive():
        compare(a.job, a.mode)
