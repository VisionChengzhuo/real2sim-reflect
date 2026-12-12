import copy
from hashlib import sha256

import pytest

from real2sim_reflect.io import digest, encoded, write
from real2sim_reflect.protocol import ARM, PROMPT, canonical
from real2sim_reflect.replay_bench import compare, inputs, measurements, summarize


def payload(i):
    pic = dict(type="image_url", image_url=dict(url="data:image/png;base64,AA=="))
    return dict(
        model="test",
        messages=[
            dict(role="system", content=PROMPT),
            dict(role="user", content=[dict(type="text", text=str(i)), pic, pic]),
        ],
        temperature=0.0,
        top_p=1.0,
        seed=0,
        stream=False,
        max_tokens=256,
        chat_template_kwargs=dict(enable_thinking=False),
    )


def test_fixed_inputs_and_token_evidence(tmp_path):
    rows = []
    for i in range(32):
        f = tmp_path / f"case-{i}.json"
        data = encoded(payload(i)).encode()
        f.write_bytes(data)
        rows.append(dict(id=i, path=str(f), frames=2, sha256=sha256(data).hexdigest()))
    path = tmp_path / "replay.json"
    write(path, dict(requests=rows, name="train-only", model="test"))
    model, bodies = inputs(path, digest(path))
    assert model == "test" and bodies == [
        encoded(dict(payload(i), return_token_ids=True)).encode() for i in range(32)
    ]
    f.write_bytes(b"{}")
    with pytest.raises(ValueError, match="changed request"):
        inputs(path, digest(path))


def valid():
    raw = canonical(dict(arm=dict.fromkeys(ARM, 0.0), gripper=dict(width=0.0)))
    choice = dict(
        message=dict(content=raw),
        prompt_token_ids=[3, 4, 5],
        response_token_ids=[10, 12],
        finish_reason="stop",
    )
    return dict(choices=[choice], usage=dict(prompt_tokens=3, completion_tokens=2), model="test")


def ledger(sec):
    q = summarize(valid(), "test")
    return dict(
        model="test",
        manifest="fixture",
        records=[
            dict(
                id=i,
                request_begin=10 * (1 + i // 8),
                request_end=10 * (1 + i // 8) + sec,
                body_sha=str(i),
                **q,
            )
            for i in range(32)
        ],
    )


def test_replay_excludes_warmup_but_checks_all_outputs():
    slow, fast = ledger(4), ledger(2)
    fast["records"][0]["request_end"] = 19
    result = compare(slow, fast)
    assert (
        result["speedup"] == 2 and result["replay_pass"] and result["candidate"]["requests_per_second"] == 4
    )
    bad = copy.deepcopy(fast)
    bad["records"][0]["output_sha"] = "other"
    assert not compare(slow, bad)["replay_pass"]
    bad["records"][1]["body_sha"] = "wrong input"
    with pytest.raises(ValueError, match="different request"):
        compare(fast, bad)
    fast["records"][-1]["request_end"] = 45
    assert not compare(slow, fast)["replay_pass"]


def test_no_credit_for_truncated_outputs_missing_tokens_or_overlapping_rounds():
    q = valid()
    q["choices"][0]["finish_reason"] = "length"
    assert not summarize(q, "test")["valid"]
    q["choices"][0]["response_token_ids"].pop()
    with pytest.raises(ValueError, match="tokens"):
        summarize(q, "test")
    trial = ledger(2)
    trial["records"][8]["request_begin"] = 11
    with pytest.raises(ValueError, match="window"):
        measurements(trial)
