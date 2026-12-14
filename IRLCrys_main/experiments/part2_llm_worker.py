"""Run a correction LLM in its compatible environment on the assigned GPU."""
from contextlib import redirect_stdout
import json
import os
import subprocess
import sys
from types import SimpleNamespace


def load_worker(args):
    child = subprocess.Popen(
        [os.environ["IRLCRYS_LLM_WORKER_PY"], "-u", "-m", "experiments.part2_llm_worker"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        env={key: value for key, value in os.environ.items() if key != "IRLCRYS_LLM_WORKER_PY"},
    )

    def call(data):
        child.stdin.write(json.dumps(data, allow_nan=False) + "\n")
        child.stdin.flush()
        reply = child.stdout.readline()
        if not reply:
            raise RuntimeError("Correction LLM subprocess stopped")
        return json.loads(reply)

    if call(vars(args)) != "ready":
        raise RuntimeError("Correction LLM subprocess did not initialize")
    return call


if __name__ == "__main__":
    from correction import propose_with_llm

    with redirect_stdout(sys.stderr):
        propose = propose_with_llm(SimpleNamespace(**json.loads(sys.stdin.readline())))
    print(json.dumps("ready"), flush=True)
    for line in sys.stdin:
        with redirect_stdout(sys.stderr):
            result = propose(json.loads(line))
        print(json.dumps(result, allow_nan=False), flush=True)
