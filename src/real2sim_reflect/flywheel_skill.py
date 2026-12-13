"""E78 standalone Skill validation and bounded retry memory."""

import re

MEMORY_HEADER = "[已沉淀 Skill 记忆]"


def token_count(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False))


_LABELS = ("场景/对象", "失败教训", "可执行Skill")
_SKILL = re.compile(
    r"<skill_distill>\n\s*\[场景/对象\][ \t]*([^\r\n<>\[\]]+)\n"
    r"\s*\[失败教训\][ \t]*([^\r\n<>\[\]]+)\n"
    r"\s*\[可执行 ?Skill\][ \t]*([^\r\n<>\[\]]+)\n\s*</skill_distill>"
)
_SHORT_MEMORY_SUFFIX = "下次尝试先核对画面，再按这条策略调整。"


def parse_skill(text, tokenizer, *, max_body_tokens=60):
    text = text.strip()
    match = _SKILL.fullmatch(text)
    if match is None or not all(field.strip() for field in match.groups()):
        raise ValueError("expected a standalone Skill block with all three fields")
    body = text.removeprefix("<skill_distill>").removesuffix("</skill_distill>").strip()
    if token_count(tokenizer, body) > max_body_tokens:
        raise ValueError(f"Skill body exceeds {max_body_tokens} tokens")
    return tuple(field.strip() for field in match.groups())


def skill_memory(fields, tokenizer):
    values = list(fields)

    def render(suffix=""):
        return (
            MEMORY_HEADER
            + "\n"
            + "\n".join(f"[{label}] {value}" for label, value in zip(_LABELS, values, strict=True))
            + suffix
        )

    # Retain the executable strategy first, then the lesson and the object.
    for index in (0, 1, 2):
        while token_count(tokenizer, render()) > 60 and len(values[index]) > 2:
            field = values[index].removesuffix("…")
            values[index] = field[:-1] + "…"
    memory = render()
    if token_count(tokenizer, memory) < 40:
        memory = render("\n" + _SHORT_MEMORY_SUFFIX)
    if not 40 <= token_count(tokenizer, memory) <= 60:
        raise ValueError("could not construct a 40–60 token Skill memory")
    return memory
