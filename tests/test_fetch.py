import pytest

huggingface_hub = pytest.importorskip("huggingface_hub")
from common.fetch import fetch  # noqa: E402


@pytest.mark.parametrize("failures,ok", [(0, True), (2, True), (3, False)])
def test_fetch_retries_then_raises(monkeypatch, failures, ok):
    calls = []

    def download(repo, **kw):
        calls.append(repo)
        if len(calls) <= failures:
            raise RuntimeError("IncompleteBody")
        return "path"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    if ok:
        assert fetch("m", attempts=3, wait=0) == "path" and len(calls) == failures + 1
    else:
        with pytest.raises(RuntimeError, match="IncompleteBody"):
            fetch("m", attempts=3, wait=0)
        assert len(calls) == 3
