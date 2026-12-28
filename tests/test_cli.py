import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA = ROOT / "examples" / "sample.jsonl"


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "sft_forge", *args],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def test_cli_templates() -> None:
    result = _run(["templates"])
    assert result.returncode == 0, result.stderr
    assert "chatml" in result.stdout
    assert "llama3" in result.stdout


def test_cli_pack_train_eval_smoke(tmp_path: Path) -> None:
    pack = _run(["pack", "--data", str(SAMPLE_DATA), "--max-seq-len", "192"])
    assert pack.returncode == 0, pack.stderr
    assert "token utilization:" in pack.stdout
    assert "packed sequences:" in pack.stdout

    checkpoint = tmp_path / "ckpt"
    train = _run(
        [
            "train",
            "--data",
            str(SAMPLE_DATA),
            "--max-seq-len",
            "192",
            "--epochs",
            "1",
            "--output",
            str(checkpoint),
        ]
    )
    assert train.returncode == 0, train.stderr
    assert "final loss:" in train.stdout
    assert (checkpoint / "model.pt").is_file()

    evaluate = _run(
        [
            "eval",
            "--data",
            str(SAMPLE_DATA),
            "--checkpoint",
            str(checkpoint),
            "--max-seq-len",
            "192",
            "--json",
        ]
    )
    assert evaluate.returncode == 0, evaluate.stderr
    payload = json.loads(evaluate.stdout)
    domains = {item["domain"] for item in payload["domains"]}
    assert domains == {"code", "math", "reasoning", "general"}
    assert payload["overall"]["tokens"] > 0


def test_cli_inspect() -> None:
    result = _run(["inspect", "--data", str(SAMPLE_DATA), "--index", "0"])
    assert result.returncode == 0, result.stderr
    assert "supervised=" in result.stdout
    assert "<|im_start|>" in result.stdout
