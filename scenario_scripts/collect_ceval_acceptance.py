#!/usr/bin/env python3
"""Collect per-category and per-question speculative acceptance from vLLM SSE."""

import argparse
import json
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import requests
from tqdm import tqdm


def load_questions(path):
    questions = []
    ids = set()
    with path.open(encoding="utf-8") as source:
        for line_num, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                task = json.loads(line)
                if not isinstance(task, dict):
                    raise ValueError("expected a JSON object")
                question_id = task.get("id")
                if type(question_id) not in (str, int) or not str(question_id).strip():
                    raise ValueError("id must be a nonempty string or an integer")
                question_id = str(question_id)
                if question_id in ids:
                    raise ValueError(f"duplicate id {question_id!r}")
                category = task.get("category", "default")
                if not isinstance(category, str) or not category.strip():
                    raise ValueError("category must be a nonempty string")
                messages = task.get("messages")
                if not messages and isinstance(task.get("turns"), list):
                    messages = [
                        {"role": "user", "content": turn} if isinstance(turn, str) else turn
                        for turn in task["turns"]
                    ]
                if not isinstance(messages, list) or not messages or any(
                    not isinstance(message, dict) or not message.get("role") for message in messages
                ):
                    raise ValueError("expected nonempty messages or turns")
                tools = task.get("tools", [])
                if not isinstance(tools, list):
                    raise ValueError("tools must be a list")
            except ValueError as exc:
                raise ValueError(f"{path}:{line_num}: {exc}") from exc
            ids.add(question_id)
            questions.append((question_id, category, messages, tools))
    if not questions:
        raise ValueError(f"{path}: no questions")
    return questions


def collect_question(url, args, question):
    question_id, category, messages, tools = question
    payload = {
        "model": args.model,
        "messages": messages,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
        "chat_template_kwargs": {"enable_thinking": args.enable_thinking},
    }
    if tools:
        payload["tools"] = tools

    spec = usage = first_token = last_token = None
    streamed_tokens = 0
    done = False
    start = perf_counter()
    try:
        with requests.post(url, json=payload, stream=True, timeout=args.request_timeout) as response:
            response.raise_for_status()
            response.encoding = "utf-8"
            for line in response.iter_lines(decode_unicode=True):
                if not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise ValueError(f"server SSE error: {event['error']}")
                if event.get("usage") is not None:
                    usage = event["usage"]
                metrics = event.get("metrics") or {}
                if metrics.get("speculative_decoding") is not None:
                    spec = metrics["speculative_decoding"]
                choices = event.get("choices") or []
                if choices and choices[0].get("token_ids"):
                    last_token = perf_counter()
                    if first_token is None:
                        first_token = last_token
                    streamed_tokens += len(choices[0]["token_ids"])

        if not done:
            raise ValueError("incomplete SSE stream (missing [DONE])")
        if not isinstance(spec, dict):
            raise ValueError(
                "missing metrics.speculative_decoding; enable "
                "--per-request-spec-decode-metrics summary and generate enough tokens for speculation"
            )
        k, steps, drafted, accepted = (
            spec.get(key) for key in (
                "num_spec_tokens", "num_spec_steps", "num_draft_tokens", "num_accepted_draft_tokens"
            )
        )
        if any(type(value) is not int for value in (k, steps, drafted, accepted)) or (
            k < 1 or steps < 0 or not 0 <= accepted <= drafted <= steps * k
        ):
            raise ValueError(f"invalid speculative counters: {spec}")
        completion_tokens = (usage or {}).get("completion_tokens")
        valid_token_timing = first_token is not None and completion_tokens == streamed_tokens
        return {
            "id": question_id,
            "category": category,
            "num_speculative_tokens": k,
            "num_spec_steps": steps,
            "num_draft_tokens": drafted,
            "num_accepted_draft_tokens": accepted,
            "completion_tokens": completion_tokens,
            "ttft_ms": (first_token - start) * 1000 if valid_token_timing else None,
            "tpot_ms": (
                (last_token - first_token) * 1000 / (streamed_tokens - 1)
                if valid_token_timing and streamed_tokens > 1 else None
            ),
            "e2e_ms": (perf_counter() - start) * 1000,
        }
    except (requests.RequestException, ValueError, AttributeError, TypeError) as exc:
        raise ValueError(f"question {question_id!r} (category {category!r}): {exc}") from exc


def summarize(rows, k):
    steps = sum(row["num_spec_steps"] for row in rows)
    drafted = sum(row["num_draft_tokens"] for row in rows)
    accepted = sum(row["num_accepted_draft_tokens"] for row in rows)
    request_rates = [
        row["num_accepted_draft_tokens"] / row["num_draft_tokens"]
        for row in rows if row["num_draft_tokens"] > 0
    ]
    return {
        "num_questions": len(rows),
        "num_spec_steps": steps,
        "num_draft_tokens": drafted,
        "num_accepted_draft_tokens": accepted,
        "draft_acceptance_rate": accepted / drafted if drafted else None,
        "mean_request_draft_acceptance_rate": mean(request_rates) if request_rates else None,
        "mean_acceptance_length": 1 + accepted / steps if steps else None,
        "expected_verify_tokens": 1 + (accepted * k + drafted - 1) // drafted if drafted else None,
    }


def collect(args):
    questions = load_questions(args.dataset)
    host = f"[{args.ip}]" if ":" in args.ip and not args.ip.startswith("[") else args.ip
    url = f"http://{host}:{args.port}/v1/chat/completions"

    def measure(question):
        return collect_question(url, args, question)

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        rows = list(tqdm(executor.map(measure, questions), total=len(questions), desc="Collecting acceptance"))

    spec_widths = {row["num_speculative_tokens"] for row in rows}
    if len(spec_widths) != 1:
        raise ValueError(f"service reported different num_speculative_tokens values: {sorted(spec_widths)}")
    k = spec_widths.pop()
    by_category = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)

    return {
        "schema_version": 1,
        "dataset": str(args.dataset.resolve()),
        "url": url,
        "model": args.model,
        "concurrency": args.concurrency,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "enable_thinking": args.enable_thinking,
        "num_speculative_tokens": k,
        "overall": summarize(rows, k),
        "categories": {category: summarize(items, k) for category, items in sorted(by_category.items())},
        "questions": {
            row["id"]: {
                **summarize([row], k),
                "category": row["category"],
                "completion_tokens": row["completion_tokens"],
                "ttft_ms": row["ttft_ms"],
                "tpot_ms": row["tpot_ms"],
                "e2e_ms": row["e2e_ms"],
            }
            for row in rows
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="Input JSONL")
    parser.add_argument("--ip", required=True, help="Inference service IP address or hostname")
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path, help="Path for a new JSON report")
    parser.add_argument("--model", default="qwen", help="Served model name")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--request-timeout", type=float, default=600)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.concurrency < 1 or args.max_tokens < 1:
        parser.error("--port must be in 1..65535, and --concurrency and --max-tokens must be positive")
    if not math.isfinite(args.request_timeout) or args.request_timeout <= 0:
        parser.error("--request-timeout must be positive and finite")
    if not math.isfinite(args.temperature) or args.temperature < 0 or not 0 < args.top_p <= 1:
        parser.error("--temperature must be nonnegative and finite, and --top-p must be in (0, 1]")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    try:
        report = collect(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as dest:
            json.dump(report, dest, ensure_ascii=False, indent=2)
            dest.write("\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote {len(report['questions'])} questions in {len(report['categories'])} categories to {args.output}")


if __name__ == "__main__":
    main()
