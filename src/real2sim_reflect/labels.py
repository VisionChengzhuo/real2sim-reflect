"""Token masks and relative weights consumed by the native ms-swift trainer."""

from .io import check, encoded
from .protocol import parse

EOS = "<|im_end|>"
EMPTY_THINK = "<think>\n\n</think>\n\n"


def span_weights(target, offsets):
    """Split the example's token mass evenly across reflection text and other output."""
    weights = [1.0] * len(offsets)
    if not target.startswith("{"):
        return weights
    obj = parse(target.removesuffix(EOS))
    if not obj["reflection"]:
        return weights
    left = len('{"reflection":"')
    right = left + len(encoded(obj["reflection"])) - 2
    check(
        target.startswith('{"reflection":"') and target[right:].startswith('","action":'),
        "noncanonical reflection",
    )
    selected = [a < right and b > left for a, b in offsets]
    n = len(selected)
    words = sum(selected)
    check(0 < words < n, "invalid token partition")
    return [n / (2 * (words if part else n - words)) for part in selected]


def apply_mask(encoded_row, tokenizer, balanced=False):
    """Keep the original tokenization and an exact assistant suffix ending with EOS."""
    ids = encoded_row["input_ids"]
    labels = encoded_row["labels"]
    valid = [i for i, t in enumerate(labels) if t != -100]
    check(valid and valid == list(range(valid[0], valid[-1] + 1)), "expected one supervised response")
    text = tokenizer.decode(
        ids[valid[0] : valid[-1] + 1], skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    target = text.removeprefix(EMPTY_THINK).rstrip("\r\n")
    check(
        target.endswith(EOS) and target.count(EOS) == 1 and "<think>" not in target and target != EOS,
        "invalid response boundary",
    )
    end = valid[0] + ids[valid[0] : valid[-1] + 1].index(tokenizer.convert_tokens_to_ids(EOS)) + 1
    tokens = tokenizer(target, add_special_tokens=False, return_offsets_mapping=balanced)
    start = end - len(tokens["input_ids"])
    check(start >= valid[0] and ids[start:end] == tokens["input_ids"], "response tokenization drift")
    encoded_row["labels"] = [-100] * start + ids[start:end] + [-100] * (len(ids) - end)
    if balanced or encoded_row.get("loss_scale") is not None:
        scales = span_weights(target, tokens["offset_mapping"]) if balanced else [1.0] * (end - start)
        encoded_row["loss_scale"] = [0.0] * start + scales + [0.0] * (len(ids) - end)
    return encoded_row
