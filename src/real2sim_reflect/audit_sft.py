"""CPU audit of the exact ms-swift tokenization consumed by training."""

import argparse
import hashlib
import multiprocessing as mp
import os
from pathlib import Path

from .export import read_jsonl
from .io import check, digest, encoded, write
from .labels import EOS
from .protocol import PROMPT, parse, public

_template = None


def audit(row):
    import torch

    check(set(row) == {"messages", "images"}, "unapproved training fields")
    messages = row["messages"]
    check(
        [m["role"] for m in messages] == ["system", "user", "assistant"]
        and all(set(m) == {"role", "content"} for m in messages),
        "one supervised assistant response required",
    )
    system, user, target = (m["content"] for m in messages)
    check(user.count("<image>") == len(row["images"]), "image pairing")
    public(user.replace("<image>", ""))
    if system == PROMPT:
        control = parse(target)
        check(len(row["images"]) in (2, 4, 6, 8, 10), "wrong camera count")
        kind = "reflection" if control["reflection"] else "action"
    else:
        public(system)
        public(target)
        check(len(row["images"]) == 1 and len(target.split()) == 1, "unexpected alternate prompt")
        kind = "vqa"
    tokens = _template.encode(row)
    ids = tokens["input_ids"]
    labels = tokens["labels"]
    supervised = [v for v in labels if v != -100]
    check(all(x in (-100, t) for x, t in zip(labels, ids, strict=True)), "changed label values")
    check(torch.isfinite(tokens["pixel_values"]).all().item(), "nonfinite image")
    text = _template.tokenizer.decode(
        supervised, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    check(text == target + EOS, "failure history or prompt leaked into labels")
    if kind == "reflection":
        scales = tokens["loss_scale"]
        check(all((x > 0) == (v != -100) for x, v in zip(scales, labels, strict=True)), "wrong weight mask")
        weights = set(scales) - {0.0}
        check(1 <= len(weights) <= 2 and abs(sum(scales) - len(supervised)) < 1e-4, "unbalanced weight sum")
        for w in weights:
            check(abs(scales.count(w) * w - len(supervised) / len(weights)) < 1e-4, "unbalanced reflection")
    return kind, len(ids), len(supervised), hashlib.sha256(encoded([ids, labels]).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    check(os.getenv("CUDA_VISIBLE_DEVICES") == "" and args.workers > 0, "CPU-only audit")
    check(digest(args.data) == args.sha, "unapproved dataset")
    import torch
    from swift.model import get_model_processor
    from swift.template import get_template

    from . import swift_plugin

    torch.set_num_threads(1)
    check(not torch.cuda.is_available(), "CPU required")
    _, processor = get_model_processor(str(args.model.resolve()), load_model=False, download_model=False)
    global _template
    limit = 8192 if args.stage == 1 else 12288
    _template = get_template(
        processor,
        template_type="reflect_qwen" if args.stage == 1 else "reflect_qwen_s2",
        max_length=limit,
        loss_scale="last_round",
        enable_thinking=False,
        preserve_thinking=False,
        is_binary_loss_scale=args.stage == 1,
    )
    check(isinstance(_template, swift_plugin.ReflectTemplate), "missing project template")
    _template.set_mode("train")
    counts = dict(action=0, reflection=0, vqa=0)
    proof = hashlib.sha256()
    high = supervised = 0
    with mp.get_context("fork").Pool(args.workers) as pool:
        for i, (kind, n, k, sha) in enumerate(pool.imap(audit, read_jsonl(args.data), chunksize=12), 1):
            check(0 < k < n <= limit, "unexpected sequence length")
            counts[kind] += 1
            high = max(n, high)
            supervised += k
            proof.update(bytes.fromhex(sha))
            if i % 500 == 0:
                print("Verified", i, flush=True)
    check(counts["action"] and (counts["reflection"] > 0) == (args.stage == 2), "stage mix")
    check(digest(args.data) == args.sha, "dataset changed during validation")
    report = dict(
        counts=counts,
        max_length=high,
        labels=supervised,
        stage=args.stage,
        data_sha=args.sha,
        token_and_label_sha=proof.hexdigest(),
    )
    write(args.output, report)
    print("Verified training input", encoded(report))


if __name__ == "__main__":
    main()
