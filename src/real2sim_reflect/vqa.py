"""Run a local CLEVR split through EvalScope's multimodal API, with strict short answers."""

import argparse
import base64
from pathlib import Path

from evalscope import TaskConfig, run_task
from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.metric import Score
from evalscope.api.registry import register_benchmark
from evalscope.benchmarks.general_vqa.general_vqa_adapter import GeneralVQAAdapter

from .benchmarks import NAME, VOCAB
from .io import check, digest, encoded, roster, write


@register_benchmark(
    BenchmarkMeta(
        name=NAME,
        dataset_id=NAME,
        pretty_name="CLEVR short answer",
        description="One-word answers on held-out CLEVR images, scored by exact match.",
        metric_list=["exact_match"],
        eval_split="test",
        few_shot_num=0,
    )
)
class ShortAnswer(GeneralVQAAdapter):
    def record_to_sample(self, record):
        sample = super().record_to_sample(record)
        sample.metadata = {"case": record["case"]}
        return sample

    def match_score(self, original_prediction, filtered_prediction, reference, task_state):
        answer = original_prediction.strip()
        valid = answer in VOCAB
        return Score(
            value={"exact_match": float(valid and answer == reference), "short_answer": float(valid)},
            main_score_name="exact_match",
            prediction=original_prediction,
            extracted_prediction=answer,
        )


def convert(row):
    system, user, expected = row["messages"]
    check([x["role"] for x in (system, user, expected)] == ["system", "user", "assistant"], "roles")
    check(expected["content"] in VOCAB and len(row["images"]) == 1, "CLEVR reference")
    image = Path(row["images"][0]).read_bytes()
    check(image.startswith(b"\x89PNG") and user["content"].startswith("<image>\n"), "CLEVR image")
    url = "data:image/png;base64," + base64.b64encode(image).decode()
    prompt = [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": user["content"][7:]},
    ]
    return {
        "case": row["id"],
        "messages": [system, {"role": "user", "content": prompt}],
        "answer": expected["content"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--shard", type=int)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    check(args.preflight or args.port, "live inference requires a local port")
    rows = roster(args.roster, args.shard)
    if args.preflight:
        rows = rows[:2]
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    data = root / "input"
    data.mkdir()
    with (data / "default_test.jsonl").open("x") as f:
        for row in rows:
            f.write(encoded(convert(row)) + "\n")
    api = {} if args.preflight else {"api_url": f"http://127.0.0.1:{args.port}/v1"}
    config = TaskConfig(
        model=args.model,
        eval_type="mock_llm" if args.preflight else "openai_api",
        **api,
        datasets=[NAME],
        dataset_args={NAME: {"dataset_id": str(data)}},
        generation_config={
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 32,
            "timeout": 480,
            "retries": 0,
            "seed": 0,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        },
        seed=0,
        repeats=1,
        eval_batch_size=4,
        work_dir=str(root / "evalscope"),
        no_timestamp=True,
    )
    run_task(config)
    write(
        root / "run.json",
        dict(
            preflight=args.preflight,
            model=args.model,
            roster_sha=digest(args.roster),
            ids=[r["id"] for r in rows],
            n=len(rows),
        ),
    )


if __name__ == "__main__":
    main()
