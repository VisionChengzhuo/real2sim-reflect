"""Deterministic local inference. A malformed first reply is a scored failure."""

import base64
import hashlib
import io
import json
import time
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path

from PIL import Image

from .io import check, encoded


def _png_url(data):
    buffer = io.BytesIO()
    with Image.open(io.BytesIO(data)) as im:
        check(im.mode == "RGB" and im.size == (512, 512), "unexpected camera format")
        im.save(buffer, format="PNG", compress_level=1)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def frame_encoder():
    """Use a fresh, two-view cache per episode. Keys are the complete source bytes."""
    return lru_cache(maxsize=2)(_png_url)


def messages(packet, *, encode_frame=_png_url):
    system, user = packet["messages"]
    chunks = user["content"].split("<image>")
    check(len(chunks) == 1 + len(packet["images"]), "image placeholders")
    content = []
    for i, chunk in enumerate(chunks):
        if chunk:
            content.append({"type": "text", "text": chunk})
        if i < len(packet["images"]):
            url = encode_frame(Path(packet["images"][i]).read_bytes())
            content.append({"type": "image_url", "image_url": {"url": url}})
    return [system, {"role": "user", "content": content}]


def request_bytes(packet, model, *, temperature=0.0, seed=0, encode_frame=_png_url):
    """Use identical bytes for transmission and offline request verification."""
    return encoded(
        dict(
            model=model,
            messages=messages(packet, encode_frame=encode_frame),
            temperature=temperature,
            top_p=1.0,
            seed=seed,
            stream=False,
            max_tokens=256,
            chat_template_kwargs={"enable_thinking": False},
        )
    ).encode()


def query(packet, model, port, *, temperature=0.0, seed=0, encode_frame=_png_url):
    data = request_bytes(packet, model, temperature=temperature, seed=seed, encode_frame=encode_frame)
    request = urllib.request.Request(
        f"http://127.0.0.1:{int(port)}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    start = time.monotonic()
    try:
        with client.open(request, timeout=480) as response:
            reply = json.load(response)
    except urllib.error.HTTPError as e:
        message = e.read().lower()
        if e.code != 400 or not any(
            x in message
            for x in (b"context length", b"too many tokens", b"maximum context", b"exceed the model")
        ):
            raise
        out = dict(raw="", finish="overflow", prompt=0, generated=0, reasoning=False)
    else:
        check(reply["model"] == model and len(reply["choices"]) == 1, "wrong model or candidate count")
        item = reply["choices"][0]
        msg = item["message"]
        out = dict(
            raw=msg.get("content") or "",
            finish=item["finish_reason"],
            prompt=reply["usage"]["prompt_tokens"],
            generated=reply["usage"]["completion_tokens"],
            reasoning=bool(msg.get("reasoning_content") or msg.get("reasoning")),
        )
    end = time.monotonic()
    out.update(
        request_begin=start,
        request_end=end,
        latency=end - start,
        body_sha=hashlib.sha256(data).hexdigest(),
        overflow=out["finish"] == "overflow" or out["prompt"] >= 12000,
    )
    return out
