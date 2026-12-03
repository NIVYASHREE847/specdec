"""Save / restore results and checkpoints on the Hugging Face Hub.

Kaggle/Colab sessions are temporary. Everything worth keeping is mirrored to a
private Hub *dataset* repo, using the same relative paths as in this git repo
(bench/results/..., checkpoints/...). A new session pulls it back and resumes.

Setup once per session:
    export HF_TOKEN=hf_...                      (token with write access)
    export SPECDEC_HUB_REPO=<hf-user>/specdec-artifacts

CLI:
    python -m common.hub push bench/results
    python -m common.hub pull --pattern "bench/results/*"
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_TYPE = "dataset"


def resolve_repo(repo: str | None) -> str:
    repo = repo or os.environ.get("SPECDEC_HUB_REPO")
    if not repo:
        raise RuntimeError("No Hub repo: pass --repo or set SPECDEC_HUB_REPO=<user>/<name>")
    return repo


def repo_path(local: Path) -> str:
    """Path inside the Hub repo = path relative to the git repo root."""
    local = Path(local).resolve()
    try:
        return local.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return local.name


def push(local: str | Path, repo: str | None = None, message: str | None = None) -> str:
    from huggingface_hub import HfApi

    repo = resolve_repo(repo)
    local = Path(local)
    if not local.exists():
        raise FileNotFoundError(local)
    api = HfApi()
    api.create_repo(repo, repo_type=REPO_TYPE, private=True, exist_ok=True)
    dest = repo_path(local)
    message = message or f"upload {dest}"
    if local.is_dir():
        api.upload_folder(
            folder_path=str(local), path_in_repo=dest, repo_id=repo, repo_type=REPO_TYPE,
            commit_message=message,
        )
    else:
        api.upload_file(
            path_or_fileobj=str(local), path_in_repo=dest, repo_id=repo, repo_type=REPO_TYPE,
            commit_message=message,
        )
    print(f"pushed {dest} -> hf.co/datasets/{repo}")
    return dest


def pull(pattern: str | list[str] | None = None, repo: str | None = None) -> Path:
    from huggingface_hub import snapshot_download

    repo = resolve_repo(repo)
    path = snapshot_download(
        repo_id=repo, repo_type=REPO_TYPE, local_dir=str(REPO_ROOT), allow_patterns=pattern
    )
    print(f"pulled {pattern or 'everything'} from hf.co/datasets/{repo}")
    return Path(path)


def try_push(local: str | Path, repo: str | None = None, message: str | None = None) -> bool:
    """Push, but never crash a finished benchmark because of a Hub problem."""
    try:
        push(local, repo, message)
        return True
    except Exception as e:
        print(f"WARNING: Hub push of {local} failed ({type(e).__name__}: {e}). Results are still saved locally.")
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("push")
    p.add_argument("path")
    p.add_argument("--repo")
    p.add_argument("-m", "--message")
    q = sub.add_parser("pull")
    q.add_argument("--pattern", action="append", help="glob, e.g. 'bench/results/*' (repeatable)")
    q.add_argument("--repo")
    args = ap.parse_args(argv)
    if args.cmd == "push":
        push(args.path, args.repo, args.message)
    else:
        pull(args.pattern, args.repo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
