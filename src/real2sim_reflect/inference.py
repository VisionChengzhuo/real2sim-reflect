"""Deterministic local inference. A malformed first reply is a scored failure."""

import base64
import hashlib
import io
import json
import time
import urllib.error
import urllib.request

from PIL import Image

from .io import check, encoded


def messages(packet):
    system, user = packet["messages"]
    chunks = user["content"].split("<image>")
    check(len(chunks) == 1 + len(packet["images"]), "image placeholders")
    content = []
    for i, chunk in enumerate(chunks):
        if chunk:
            content.append({"type": "text", "text": chunk})
        if i < len(packet["images"]):
            buffer = io.BytesIO()
            with Image.open(packet["images"][i]) as im:
                check(im.mode == "RGB" and im.size == (512, 512), "unexpected camera format")
                im.save(buffer, format="PNG", compress_level=1)
            url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
            content.append({"type": "image_url", "image_url": {"url": url}})
    return [system, {"role": "user", "content": content}]


def request_bytes(packet, model, *, temperature=0.0, seed=0):
    """Use identical bytes for transmission and offline request verification."""
    return encoded(
        dict(
            model=model,
            messages=messages(packet),
            temperature=temperature,
            top_p=1.0,
            seed=seed,
            stream=False,
            max_tokens=256,
            chat_template_kwargs={"enable_thinking": False},
        )
    ).encode()


def query(packet, model, port, *, temperature=0.0, seed=0):
    data = request_bytes(packet, model, temperature=temperature, seed=seed)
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
