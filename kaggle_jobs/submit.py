"""Run commands on a Kaggle T4 with the CURRENT local code (no git push needed).

    python kaggle_jobs/submit.py phase3-6 "-m pytest tests" "-m reference.compare"
    python kaggle_jobs/submit.py --hours 6 train "-m draft_head.train"      # time limit, default 2
    python kaggle_jobs/submit.py --attach train-head eval "-m draft_head.eval --head attached/last.pt"

--attach NAME makes the trained head of an earlier job available as attached/last.pt, or, if that job
saved checkpoints/eagle8b, that folder as attached/eagle8b. --cpu uses no GPU and no GPU quota.

Each command is passed to the pinned Python 3.11 environment. The source is packed inside
the private job. Results land in /kaggle/working/out; fetch them with:
    kaggle kernels output <user>/specdec-<name> -p kaggle_out/<name>
"""
import base64
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = "niviivin"
SECRET = (".env*", "*.pem", "*.key", "kaggle.json", "*token*")  # never upload, even if tracked


def source_files() -> list[Path]:
    """Files git tracks or would track. Ignored files are never packed."""
    out = subprocess.run(["git", "ls-files", "-coz", "--exclude-standard"], cwd=ROOT, check=True, capture_output=True).stdout
    files = sorted(Path(n) for n in set(out.decode("utf-8").split("\0")) if n and (ROOT / n).is_file())
    bad = [f.as_posix() for f in files if any(fnmatch(f.name.lower(), p) for p in SECRET)]
    if bad:
        sys.exit(f"refusing to upload possible secrets: {bad}")
    return files


JOB = '''
import base64, io, os, shutil, subprocess, sys, tarfile
SRC, OUT, PY = "/tmp/specdec", "/kaggle/working/out", "/tmp/venv/bin/python"
os.makedirs(SRC); os.makedirs(OUT, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode("""@DATA@"""))).extractall(SRC)
def sh(cmd):
    print("\\n$ " + cmd, flush=True)
    rc = subprocess.run(cmd, shell=True, cwd=SRC).returncode
    print(f"[exit {rc}]", flush=True)
    return rc
failed = []
try:
    for c in ["@FIRST@", f"{sys.executable} -m pip install -q uv", "uv venv --seed --python 3.11 /tmp/venv",
              f"uv pip install -q --python {PY} -r requirements-gpu.lock.txt",
              f"uv pip uninstall --python {PY} hf-xet"]:  # its downloads broke on Kaggle, see common/fetch.py
        if sh(c): raise SystemExit("setup failed: " + c)
    if @ATTACH@:
        found = [os.path.join(d, "last.pt") for d, _, f in os.walk("/kaggle/input") if "last.pt" in f]
        print("attached:", found, flush=True)
        found = found or [os.path.join(d, "eagle8b") for d, s, _ in os.walk("/kaggle/input") if "eagle8b" in s]
        if len(found) != 1: raise SystemExit("expected exactly one attached last.pt or eagle8b")
        os.makedirs(f"{SRC}/attached"); os.symlink(found[0], f"{SRC}/attached/" + os.path.basename(found[0]))
    for c in @CMDS@:
        if sh(f"{PY} {c}"): failed.append(c)
finally:
    for d in ("bench/results", "logs", "checkpoints"):
        if os.path.isdir(f"{SRC}/{d}"): shutil.copytree(f"{SRC}/{d}", f"{OUT}/{d}", dirs_exist_ok=True)
print("FAILED COMMANDS:", failed or "none")
sys.exit(1 if failed else 0)
'''


def main():
    args, hours, attach = sys.argv[1:], 2.0, None
    cpu = "--cpu" in args
    args = [a for a in args if a != "--cpu"]
    while len(args) > 1 and args[0] in ("--hours", "--attach"):
        if args[0] == "--hours":
            hours = float(args[1])
        else:
            attach = args[1]
        args = args[2:]
    if len(args) < 2 or not 0 < hours <= 9:
        sys.exit(__doc__)
    name, cmds = args[0], args[1:]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in source_files():
            if rel.match("bench/results/*.jsonl") or rel.match("bench/results/*/*.jsonl"):
                continue  # saved answer texts: large, and no job reads them
            tar.add(ROOT / rel, rel.as_posix())
    data = base64.b64encode(buf.getvalue()).decode()
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "run.py").write_text(JOB.replace("@DATA@", data).replace("@CMDS@", repr(cmds)).replace("@ATTACH@", repr(bool(attach))).replace("@FIRST@", "nproc" if cpu else "nvidia-smi"), encoding="utf-8")
        (Path(d) / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{USER}/specdec-{name}", "title": f"specdec {name}", "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": not cpu, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [f"{USER}/specdec-{attach}"] if attach else []}))
        print(f"packed {len(data) // 1024} KB")
        sys.exit(subprocess.run(["kaggle", "kernels", "push", "-p", d, *([] if cpu else ["--accelerator", "NvidiaTeslaT4"]), "-t", str(int(hours * 3600))]).returncode)


if __name__ == "__main__":
    main()
