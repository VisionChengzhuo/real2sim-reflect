"""Exercise the public ms-swift argument template without starting a training process."""

import os
import shlex
import subprocess
from pathlib import Path

import pytest


def preview(root, **overrides):
    model = root / "model"
    model.mkdir()
    for file in ("model.safetensors.index.json", "config.json"):
        (model / file).write_text("{}\n")
    data = root / "training.jsonl"
    data.write_text("{}\n")
    output = root / "new weights"
    env = dict(
        PATH=os.environ["PATH"],
        MODEL=str(model),
        OUTPUT_DIR=str(output),
        NPROC_PER_NODE="8",
        TRAIN_FILE=str(data),
    )
    script = Path(__file__).resolve().parents[1] / "scripts" / "sft.sh"
    result = subprocess.run(
        ["bash", str(script), "--print-command"],
        env={**env, **overrides},
        text=True,
        capture_output=True,
        check=False,
    )
    assert not output.exists()
    return result


@pytest.mark.parametrize(
    ("options", "epochs", "limit", "strategy"),
    [
        ({}, "2", "2", "epoch"),
        (dict(STAGE="2"), "1.5", "2", "epoch"),
        (dict(EPOCHS="3", SAVE_TOTAL_LIMIT="3"), "3", "3", "epoch"),
        (dict(SAVE_STEPS="19", SAVE_TOTAL_LIMIT="4"), "2", "4", "steps"),
    ],
)
def test_save_strategy_and_retention(tmp_path, options, epochs, limit, strategy):
    result = preview(tmp_path, **options)
    assert result.returncode == 0
    cmd = shlex.split(result.stdout)
    assert cmd[:2] == ["swift", "sft"]
    for flag, val in [
        ("--num_train_epochs", epochs),
        ("--save_total_limit", limit),
        ("--save_strategy", strategy),
        ("--save_only_model", "false"),
    ]:
        assert cmd.count(flag) == 1 and cmd[cmd.index(flag) + 1] == val
    assert ("--save_steps" in cmd) == ("SAVE_STEPS" in options)
    assert not any(x in cmd for x in ["--resume_from_checkpoint", "--max_steps"])


@pytest.mark.parametrize("limit", ["0", "-1", "3.0", "only", "3 --max_steps 2"])
def test_invalid_save_limit(tmp_path, limit):
    result = preview(tmp_path, SAVE_TOTAL_LIMIT=limit)
    assert result.returncode == 2 and "SAVE_TOTAL_LIMIT" in result.stderr and not result.stdout
