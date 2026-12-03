import json

from common import env_check, gpu


def test_parse_pins_ignores_comments_options_and_extras(tmp_path):
    req = tmp_path / "r.txt"
    req.write_text(
        "# comment\n--extra-index-url https://x\nTorch==2.6.0  # inline\n"
        "huggingface_hub[cli]==0.30.2\nloose-package>=1.0\n"
    )
    assert env_check.parse_pins(req) == {"torch": "2.6.0", "huggingface-hub": "0.30.2"}


def test_check_pins_ignores_local_version_label(tmp_path, monkeypatch):
    req = tmp_path / "r.txt"
    req.write_text("torch==2.6.0\nmissing-pkg==1.0\n")
    monkeypatch.setattr(env_check, "pkg_version", {"torch": "2.6.0+cu124"}.get)
    probs = env_check.check_pins(req)
    assert probs == [{"package": "missing-pkg", "pinned": "1.0", "installed": None}]


def test_gpu_slug():
    assert env_check.gpu_slug({"gpus": []}) == "cpu"
    assert env_check.gpu_slug({"gpus": [{"name": "Tesla T4"}]}) == "t4"
    assert env_check.gpu_slug({"gpus": [{"name": "NVIDIA A100-SXM4-80GB"}]}) == "a100-sxm4-80gb"


def test_main_runs_on_any_machine(tmp_path, capsys):
    rc = env_check.main(["--out-dir", str(tmp_path)])
    assert rc == 0
    files = list(tmp_path.glob("env_*.json"))
    assert len(files) == 1
    info = json.loads(files[0].read_text())
    assert {"python", "packages", "gpus", "cuda_available"} <= info.keys()
    assert "specdec environment check" in capsys.readouterr().out


def test_peak_sampler_is_safe_without_gpu():
    with gpu.PeakMemorySampler(0, interval_s=0.01) as s:
        pass
    assert s.peak_mb is None or s.peak_mb > 0
