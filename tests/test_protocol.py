import copy

import pytest

from real2sim_reflect.io import digest, encoded
from real2sim_reflect.labels import EMPTY_THINK, EOS, apply_mask, span_weights
from real2sim_reflect.protocol import ARM, PROMPT, canonical, packet, parse, public, reflection
from real2sim_reflect.recovery import directions, project


def action(**kwargs):
    return dict(arm={k: kwargs.get(k, 0.0) for k in ARM}, gripper={"width": kwargs.get("width", 0.0)})


def test_strict_schema():
    raw = canonical(action(y=-2.0, width=1.2))
    assert parse(raw)["action"] == action(y=-2.0, width=1.2)
    for bad in (
        "null",
        "{}",
        "markdown" + raw,
        raw[:-1],
        raw.replace("0.0", "1", 1),
        raw.replace("0.0", "1.00", 1),
        raw.replace("0.0", "NaN", 1),
        raw.replace("0.0", "true", 1),
        raw.replace('"x":', '"x":1.0,"x":'),
        raw.replace('"roll":', '"theta":'),
        raw.replace('"x":0.0,"y":-2.0', '"y":-2.0,"x":0.0'),
    ):
        with pytest.raises(ValueError):
            parse(bad)


@pytest.mark.parametrize(
    "value",
    [
        "move 0.8 cm",
        "lower 4mm",
        "１０毫米",
        "６㎝",
        "two centimetres",
        "up 3 c. m",
        "0.5",
        "x 2\u200bmM",
        "one millimeter",
        "raise two Milli-Meters",
        " ",
    ],
)
def test_qualitative_only(value):
    with pytest.raises(ValueError):
        reflection(value)


@pytest.mark.parametrize(
    "value",
    [
        "Measured scene evidence",
        "MEASURED_SCENE-evidence",
        "Ｍeasured scene evidence",
        "Measured\u200b scene evidence",
        "teacher hint",
        "qpos",
        "offset_cm",
        "native_sha",
        "grounding",
        "<image>",
        "<|im_start|>",
        "<think>",
    ],
)
def test_projection_rejects_private_text(value):
    with pytest.raises(ValueError):
        public(value)


@pytest.mark.parametrize(
    ("text", "move", "ok"),
    [
        ("Move left.", action(y=2.0, z=0.5), True),
        ("Move left.", action(y=-2.0), False),
        ("Move left.", action(y=2.0, z=0.6), False),
        ("Lift up and re-open.", action(z=1.0, width=2.0), True),
        ("Move right and down.", action(y=-2.0, z=-1.0), True),
        ("The close-up shows an empty pinch. Move forward.", action(x=1.0), True),
        ("Try again.", action(), False),
    ],
)
def test_bidirectional_alignment(text, move, ok):
    assert directions(text, move) is ok


@pytest.fixture
def fixture(tmp_path):
    def step(n):
        paths = [tmp_path / f"{n}-{label}" for label in ("front", "wrist")]
        for i, p in enumerate(paths):
            p.write_text(f"camera {n} {i}")
        return dict(
            state=action(x=n, roll=0.4),
            action=action(x=1.2, yaw=0.3),
            outcome="reached",
            native_steps=1,
            images=list(map(str, paths)),
            frame_hashes=list(map(digest, paths)),
            reflection="",
            anomaly=None,
            grounding={"offset_cm": 1.0},
            teacher_hint="Measured scene evidence",
        )

    history = [step(i) for i in range(5)]
    steps = [step(i) for i in range(5, 16)]
    for i in (0, 4, 8):
        steps[i].update(reflection="The rim looks too far away. Move forward.", anomaly="backtrack")
    steps[-1].update(outcome="done")
    return history, steps


def project_fixture(fixture, **kwargs):
    options = dict(success=True, released=True, count_tokens=lambda s: 45)
    return project("lift the cup", *fixture, **(options | kwargs))


def test_takeover_history_is_context_not_target(fixture):
    prefix, suffix = fixture
    rows, stats = project_fixture(fixture)
    assert stats == dict(prefix=4, examples=11, reflections=3, aligned=3)
    assert len(rows) == len(suffix)
    assert rows[0]["images"] == [x for s in prefix[-4:] + suffix[:1] for x in s["images"]]
    assert all(len(r["images"]) == 4 for r in rows[1:])
    text = rows[0]["messages"][1]["content"]
    assert text.count("<image>") == 10 and text.count("outcome(reached)") == 4
    for step in prefix[-4:]:
        assert encoded(step["state"]) in text and encoded(step["action"]) in text
    assert all(r["messages"][0] == dict(role="system", content=PROMPT) for r in rows)
    assert all([m["role"] for m in r["messages"]] == ["system", "user", "assistant"] for r in rows)
    assert not any(x in encoded(rows).lower() for x in ("evidence", "grounding", "teacher", "offset_cm"))
    assert (
        rows[0]["messages"][:-1]
        == packet("lift the cup", prefix[-4:], suffix[0], takeover=True)["messages"]
    )


@pytest.mark.parametrize(
    "error",
    [
        "failure",
        "release",
        "short",
        "direction",
        "private",
        "trigger",
        "density",
        "frame",
        "early",
        "tokens",
        "unexecuted",
    ],
)
def test_reject_bad_recovery(fixture, error):
    history, steps = fixture
    if error == "short":
        history[:] = history[:1]
    if error == "direction":
        steps[0]["action"] = action(x=-1.0)
    if error == "private":
        steps[0]["reflection"] = "Measured scene evidence. Move forward."
    if error == "trigger":
        steps[0]["anomaly"] = "normal"
    if error == "density":
        steps[4].update(anomaly=None, reflection="")
    if error == "frame":
        history[-2]["frame_hashes"][1] = "wrong"
    if error == "early":
        steps[2]["outcome"] = "done"
    if error == "unexecuted":
        steps[1]["native_steps"] = 0
    with pytest.raises(ValueError):
        project_fixture(
            fixture,
            success=error != "failure",
            released=error != "release",
            count_tokens=lambda _: 61 if error == "tokens" else 45,
        )


class Tokenizer:
    """Reversible text tokenizer with one end marker for testing span boundaries."""

    def __call__(self, text, **kw):
        ids = [ord(x) for x in text.replace(EOS, "\x00")]
        return dict(input_ids=ids, offset_mapping=[(i, i + 1) for i in range(len(ids))])

    def decode(self, ids, **kw):
        return "".join(map(chr, ids)).replace("\x00", EOS)

    def convert_tokens_to_ids(self, text):
        assert text == EOS
        return 0


def test_label_span_and_weights():
    tok = Tokenizer()
    target = canonical(action(x=1.0), "Move forward.") + EOS
    prompt = tok("older failure")["input_ids"]
    body = tok(EMPTY_THINK + target + "\n")["input_ids"]
    raw = dict(input_ids=prompt + body, labels=[-100] * len(prompt) + body)
    row = apply_mask(copy.deepcopy(raw), tok, True)
    supervised = [x for x in row["labels"] if x != -100]
    assert tok.decode(supervised) == target
    assert row["input_ids"] == raw["input_ids"]
    assert all(
        (label != -100) == (w > 0) for label, w in zip(row["labels"], row["loss_scale"], strict=True)
    )
    a, b = sorted(set(row["loss_scale"]) - {0.0})
    for value in (a, b):
        assert sum(w for w in row["loss_scale"] if w == value) == pytest.approx(len(supervised) * 0.5)
    raw["labels"][len(prompt) + 1] = -100
    with pytest.raises(ValueError):
        apply_mask(raw, tok)
    assert span_weights(canonical(action()), [(0, 1)]) == [1.0]
    assert span_weights("blue", [(0, 4)]) == [1.0]
