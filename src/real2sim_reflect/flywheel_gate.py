"""Validate E78 recovery reflections and independently replayed supervision boundaries."""

import json
import re
import unicodedata

FORBIDDEN = re.compile(
    r"libero[-_\s]*realized[-_\s]*motion[-_\s]*v1|"
    r"[\[【]\s*状态\s*[\]】].*(?:动作意图|->|→)|"
    r"[\[【]\s*动作意图\s*[\]】]",
    re.IGNORECASE | re.DOTALL,
)


def reject_template(value):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)
    if FORBIDDEN.search(unicodedata.normalize("NFKC", text)):
        raise ValueError("legacy post-hoc reflection template")


DISTANCE = re.compile(
    r"(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千点半]+)\s*(?:厘米|毫米|cm|mm)", re.IGNORECASE
)
PRIVILEGED_TEXT = re.compile(
    r"Measured scene evidence|Qualitative scene evidence|"
    r"grounding[_ .-]*(?:observation|measurement|evidence)|"
    r"(?:offset|gripper_width|object_to_destination)_cm|量得|量测真值",
    re.IGNORECASE,
)


def reject_privileged(row):
    if isinstance(row, dict):
        for key, value in row.items():
            reject_privileged(key)
            reject_privileged(value)
    elif isinstance(row, list):
        for value in row:
            reject_privileged(value)
    elif isinstance(row, str):
        text = unicodedata.normalize("NFKC", row)
        if PRIVILEGED_TEXT.search(text) or DISTANCE.search(text):
            raise ValueError("student row contains privileged scene measurements")


APERTURE_LABEL = re.compile(r"(?:开度|开口宽度|张开幅度)(?:为|是|呈|处于|[:=])?(?=已闭合|全开|半开)")
APERTURE_STATE = re.compile(r"已闭合|全开|半开")
APERTURE_STATE_TWO = re.compile(r"已闭合|全开")
APERTURE_LABEL_TWO = re.compile(r"(?:开度|开口宽度|张开幅度)(?:为|是|呈|处于|[:=])?(?=已闭合|全开)")
APERTURE_ALIAS = re.compile(
    r"开度|开口宽度|张开幅度|开合(?:程度|幅度|量)|张开|张着|开着|开口|闭着|合拢|"
    r"微开|稍开|略开|开了(?:一|些)|闭合(?!指令|动作|时|后)|"
    r"(?:夹爪|手爪|钳口)[^，。；、]*?(?:打开|开启|(?:偏|过|较|很|太)[宽窄]|只开|半闭|闭紧)"
)
APERTURE_ENGLISH = re.compile(r"\b(?:aperture|ajar|open|closed)\b", re.IGNORECASE)
APERTURE_MODIFIED = re.compile(
    r"(?:未|不|没|并非|并不|非|接近|近乎|几乎|尚未|略|稍|微|完全|基本|大致|比较|"
    r"较为|约|偏向|超过|介于)(?:已闭合|全开|半开)|"
    r"(?:已闭合|全开|半开)(?:左右|以上|以下|一半|一点|一些|出头|至|到)"
)


def reject_gripper_aperture(diagnosis, *, allow_half_open=True):
    # Canonical labels can be embedded in normal Chinese sentences. Strip only
    # those labels, then reject any remaining description of aperture.
    normalized = unicodedata.normalize("NFKC", diagnosis)
    compact = re.sub(r"\s+", "", normalized)
    if not allow_half_open and "半开" in compact:
        raise ValueError("gripper aperture must use only 已闭合、全开")
    label_re = APERTURE_LABEL if allow_half_open else APERTURE_LABEL_TWO
    state_re = APERTURE_STATE if allow_half_open else APERTURE_STATE_TWO
    if (
        APERTURE_ENGLISH.search(normalized)
        or APERTURE_MODIFIED.search(compact)
        or APERTURE_ALIAS.search(state_re.sub("", label_re.sub("", compact)))
    ):
        allowed = "已闭合、全开、半开" if allow_half_open else "已闭合、全开"
        raise ValueError(f"gripper aperture must use only {allowed}")


SENTENCE = re.compile(r"([^。！？]+)。立即([^。！？]+)。")
DIRECTION_CAUSES = {
    "前移": r"偏后|后方|后侧|后面|落后",
    "后移": r"偏前|前方|前侧|前面|超前",
    "左移": r"偏右|右侧|右边|右方",
    "右移": r"偏左|左侧|左边|左方",
    "抬升": r"偏低|低于|下方|过低|低位|贴住|贴近桌面|抵住|被卡|卡住",
    "下放": r"偏高|高于|上方|过高|高位",
    "张开夹爪": r"已闭合|夹紧|夹空|空夹|未松|未释放|仍夹|还夹|夹持中",
    "闭合夹爪": r"全开|半开|未夹住|未抓住|未建立夹持|夹持不稳",
    "正向滚转": r"负向滚转|滚转(?:角)?(?:偏负|偏小|过小)",
    "负向滚转": r"正向滚转|滚转(?:角)?(?:偏正|偏大|过大)",
    "正向俯仰": r"负向俯仰|俯仰(?:角)?(?:偏负|偏小|过小)",
    "负向俯仰": r"正向俯仰|俯仰(?:角)?(?:偏正|偏大|过大)",
    "正向偏航": r"负向偏航|偏航(?:角)?(?:偏负|偏小|过小)",
    "负向偏航": r"正向偏航|偏航(?:角)?(?:偏正|偏大|过大)",
}


def reflection_parts(reflection, *, allow_half_open=True):
    reject_template(reflection)
    if DISTANCE.search(unicodedata.normalize("NFKC", reflection)):
        raise ValueError("reflection contains an exact distance in cm or mm")
    match = SENTENCE.fullmatch(reflection)
    if match is None:
        raise ValueError("expected diagnosis and immediate action as two short sentences")
    diagnosis, instruction = match.groups()
    reject_gripper_aperture(diagnosis, allow_half_open=allow_half_open)
    for direction in instruction.split("、"):
        cause = DIRECTION_CAUSES.get(direction)
        if cause is None:
            raise ValueError(f"unknown reflection correction {direction}")
        if not re.search(cause, diagnosis):
            raise ValueError(f"reflection correction {direction} has no corresponding diagnosis")
    return diagnosis, instruction


def require_terminal_success(final):
    if final.get("success") is not True or final.get("status") != "terminal":
        raise ValueError(f"terminal LIBERO check_success failed ({final.get('status', 'missing status')})")


def supervised_prefix(final, proof, turns):
    require_terminal_success(final)
    stop = proof.get("verified_success_turns")
    if proof.get("terminal_success") is not True or type(stop) is not int or not 0 < stop <= len(turns):
        raise ValueError("missing independently replayed LIBERO check_success boundary")
    return turns[:stop]
