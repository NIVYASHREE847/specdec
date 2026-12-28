import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("submit", Path(__file__).resolve().parents[1] / "kaggle_jobs" / "submit.py")
submit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(submit)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    if not shutil.which("git"):
        pytest.skip("needs git")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text("notes.txt\n.env\n")
    for name in ("a.py", "notes.txt", ".env"):
        (tmp_path / name).write_text("x")
    monkeypatch.setattr(submit, "ROOT", tmp_path)
    return tmp_path


def test_ignored_files_are_not_uploaded(repo):
    assert [f.as_posix() for f in submit.source_files()] == [".gitignore", "a.py"]


@pytest.mark.parametrize("name", [".env.local", "server.pem", "kaggle.json", "hf_token.txt"])
def test_possible_secrets_stop_the_upload(repo, name):
    (repo / name).write_text("x")
    with pytest.raises(SystemExit, match="refusing"):
        submit.source_files()
