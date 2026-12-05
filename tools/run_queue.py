r"""Run training jobs one after another from a queue file; skip jobs that already finished (summary.json exists).

  .venv\Scripts\python.exe tools\run_queue.py queues\ppo.txt
Each non-empty, non-# line of the queue file is the argument list for tools/train.py, e.g.
  --task push --ee paddle --algo ppo --steps 5000000 --seed 0
The file is re-read after every job, so lines can be appended while the queue runs.
Logs go to logs/<run name>.log.
"""
import pathlib
import shlex
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PY = sys.executable


def run_name(argv):
    a = dict(zip(argv[::2], argv[1::2]))
    if "--name" in a:
        return a["--name"]
    return f"{a.get('--task', 'reach')}_{a.get('--ee', 'paddle')}_{a.get('--algo', 'sac')}_s{a.get('--seed', '0')}"


def main():
    qfile = pathlib.Path(sys.argv[1])
    failed = set()
    while True:
        todo = None
        for line in qfile.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            argv = shlex.split(line)
            name = run_name(argv)
            if (ROOT / "runs" / name / "summary.json").exists() or name in failed:
                continue
            todo = (argv, name)
            break
        if todo is None:
            print("queue done")
            return
        argv, name = todo
        (ROOT / "logs").mkdir(exist_ok=True)
        print("start", name, flush=True)
        with open(ROOT / "logs" / f"{name}.log", "w") as log:
            rc = subprocess.call([PY, str(ROOT / "tools" / "train.py"), *argv], stdout=log, stderr=subprocess.STDOUT,
                                 cwd=ROOT)
        print("end", name, "rc", rc, flush=True)
        if rc != 0:
            failed.add(name)


if __name__ == "__main__":
    main()
