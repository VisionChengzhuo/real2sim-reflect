import json
import struct

import pytest

from real2sim_reflect.checkpoint import INDEX, compare, scan, trainer_state

NAME = "model-00001-of-00001.safetensors"
V = "model.visual.blocks.0.weight"
M = "model.visual.merger.linear.weight"
T = "model.language_model.layers.0.weight"


def build(root, values):
    root.mkdir()
    header, raw = {}, bytearray()
    for key, value in values.items():
        header[key] = {"shape": [1], "data_offsets": [len(raw), len(raw) + 2], "dtype": "BF16"}
        raw.extend(struct.pack("<H", value))
    data = json.dumps(header).encode()
    (root / NAME).write_bytes(struct.pack("<Q", len(data)) + data + raw)
    meta = {"weight_map": dict.fromkeys(values, NAME), "metadata": {"total_size": len(raw)}}
    (root / INDEX).write_text(json.dumps(meta))
    return root


def test_sft_audit(tmp_path):
    base = scan(build(tmp_path / "base", {V: 0x3F80, M: 2, T: 3, "mtp.fc": 0}))
    new = scan(build(tmp_path / "ck", {T: 4, V: 0x3F80, M: 0}))
    assert compare(base, new) == {
        "keys": 3,
        "frozen_vision": 1,
        "excluded_mtp": 1,
        "updated_merger": 1,
        "updated_text": 1,
    }
    for i, keys in enumerate(({V: 2, M: 6, T: 7}, {V: 0x3F80, M: 2, T: 3}, {V: 0x3F80, T: 6})):
        with pytest.raises(ValueError):
            compare(base, scan(build(tmp_path / str(i), keys)))


@pytest.mark.parametrize("code", [0x7F80, 0xFF80, 0x7F81, 0xFFFF])
def test_bad_float(tmp_path, code):
    with pytest.raises(ValueError, match="non-finite"):
        scan(build(tmp_path / "ck", {V: code}))


def test_shard_integrity(tmp_path):
    path = build(tmp_path / "ck", {V: 0, T: 2})
    f = path / NAME
    data = f.read_bytes()
    for invalid in [data[:-1], data + b" ", data.replace(b"[2, 4]", b"[0, 4]")]:
        f.write_bytes(invalid)
        with pytest.raises(ValueError):
            scan(path)
    m = path / INDEX
    m.write_text(m.read_text().replace(NAME, "../" + NAME))
    with pytest.raises(ValueError, match="invalid shard name"):
        scan(path)


def test_swift_state(tmp_path):
    path = tmp_path / "trainer_state.json"
    value = {
        "epoch": 1,
        "global_step": 5,
        "log_history": [{"step": 1, "loss": 0.9}, {"step": 5, "loss": "0.4"}],
    }
    path.write_text(json.dumps(value))
    assert trainer_state(tmp_path, 1, 5)["last_loss"] == 0.4
    with pytest.raises(ValueError, match="wrong checkpoint"):
        trainer_state(tmp_path, 2, 5)
    value["log_history"][0]["grad_norm"] = "inf"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="invalid training metric"):
        trainer_state(tmp_path, 1, 5)
