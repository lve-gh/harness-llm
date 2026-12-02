import argparse
import asyncio
import logging
import os
import re
import sqlite3
import sys
from itertools import product
from pathlib import Path

import httpx
from jinja2 import TemplateError

from evalh.demo import demo
from evalh.io import json_text, setup_logging
from evalh.judge import judge, load_annotations
from evalh.runner.api import Endpoint, ModelClient
from evalh.runner.cache import ResponseCache
from evalh.runner.run import Prepared, evaluate, prepare
from evalh.tasks.config import MatrixConfig, read_yaml
from evalh.tasks.data import DatasetStore
from evalh.tasks.registry import Registry
from evalh.track import track

BUILTIN_TASKS = Path(__file__).parent / "tasks" / "builtin"
logger = logging.getLogger(__name__)


def integer(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def seed_arg(value: str) -> int:
    parsed = int(value)
    if not 0 <= parsed < 2**31:
        raise argparse.ArgumentTypeError("must be between 0 and 2147483647")
    return parsed


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(prog="evalh", description="Evaluate OpenAI-compatible LLMs")
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--tasks-dir", type=Path, default=BUILTIN_TASKS)
    shared.add_argument("--output", type=Path, default=Path(".evalh"))
    shared.add_argument("--concurrency", type=integer, default=1)
    shared.add_argument("--track", choices=("local", "mlflow", "wandb"), default="local")
    subs = command.add_subparsers(dest="command", required=True)
    run = subs.add_parser("run", parents=[shared], help="evaluate one model, task and prompt")
    run.add_argument("--task", required=True)
    run.add_argument("--model")
    run.add_argument("--prompt", default="default")
    run.add_argument("--seed", type=seed_arg, default=42)
    run.add_argument("--limit", type=integer)
    matrix = subs.add_parser("matrix", parents=[shared], help="evaluate every config combination")
    matrix.add_argument("config", type=Path)
    listing = subs.add_parser("tasks", help="list available task configurations")
    listing.add_argument("--tasks-dir", type=Path, default=BUILTIN_TASKS)
    offline = subs.add_parser("demo", help="run an offline smoke test with a mock model")
    offline.add_argument("--output", type=Path, default=Path(".evalh/demo"))
    judging = subs.add_parser("judge", help="compare LLM verdicts with human annotations")
    judging.add_argument("annotations", type=Path)
    judging.add_argument("--model")
    judging.add_argument("--seed", type=seed_arg, default=42)
    judging.add_argument("--output", type=Path, default=Path(".evalh"))
    judging.add_argument("--concurrency", type=integer, default=1)
    return command


def endpoint_from_env() -> Endpoint:
    return Endpoint(
        os.environ.get("EVALH_BASE_URL", "http://127.0.0.1:11434/v1"),
        os.environ.get("EVALH_API_KEY", ""),
        os.environ.get("EVALH_CACHE_NAMESPACE", ""),
    )


async def execute(args: argparse.Namespace) -> None:
    if args.command == "demo":
        summary, _ = await demo(args.output)
        sys.stdout.write(json_text(summary) + "\n")
        return
    if args.command == "judge":
        model = args.model or os.environ.get("EVALH_JUDGE_MODEL")
        if not model or not model.strip():
            raise ValueError("set EVALH_JUDGE_MODEL or pass --model")
        annotations = load_annotations(args.annotations)
        with ResponseCache(args.output / "responses.sqlite3") as cache:
            async with httpx.AsyncClient(timeout=180) as http:
                client = ModelClient(http, endpoint_from_env(), cache, args.concurrency)
                result = await judge(client, model, annotations, args.output, args.seed)
        logger.info("judge_completed", extra={"fields": result})
        sys.stdout.write(json_text(result) + "\n")
        return
    registry = Registry(args.tasks_dir)
    if args.command == "tasks":
        sys.stdout.write(json_text(list(registry.tasks)) + "\n")
        return
    if args.command == "matrix":
        matrix = MatrixConfig.model_validate(read_yaml(args.config))
        models, tasks, prompts, limit, seed = (
            matrix.models,
            matrix.tasks,
            matrix.prompts,
            matrix.limit,
            matrix.seed,
        )
    else:
        model = args.model or os.environ.get("EVALH_MODEL")
        if not model or not model.strip():
            raise ValueError("set EVALH_MODEL or pass --model")
        models, tasks, prompts, limit, seed = (
            (model,),
            (args.task,),
            (args.prompt,),
            args.limit,
            args.seed,
        )
    with httpx.Client(timeout=60, follow_redirects=True) as data_http:
        datasets = DatasetStore(args.output / "datasets", data_http)
        prepared: list[Prepared] = [
            prepare(datasets, registry.get(task), prompt, limit, seed)
            for task, prompt in product(tasks, prompts)
        ]
    with ResponseCache(args.output / "responses.sqlite3") as cache:
        async with httpx.AsyncClient(timeout=180) as http:
            client = ModelClient(http, endpoint_from_env(), cache, args.concurrency)
            for model, combination in product(models, prepared):
                summary, directory = await evaluate(
                    client, model, combination, args.output / "runs"
                )
                try:
                    track(args.track, summary, directory)
                except Exception as error:
                    raise RuntimeError(
                        f"{args.track} tracking failed for {summary['run_id']}: {error}"
                    ) from error
                sys.stdout.write(json_text(summary) + "\n")
                sys.stdout.flush()


def error_message(error: BaseException) -> str:
    if isinstance(error, BaseExceptionGroup):
        return "; ".join(error_message(item) for item in error.exceptions)
    return str(error)


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    args = parser().parse_args(argv)
    try:
        asyncio.run(execute(args))
    except KeyboardInterrupt:
        logger.info("run_interrupted")
        return 130
    except (
        OSError,
        ValueError,
        RuntimeError,
        ImportError,
        httpx.HTTPError,
        TemplateError,
        re.error,
        sqlite3.Error,
        ExceptionGroup,
    ) as error:
        logger.error("run_failed", extra={"fields": {"error": error_message(error)}})
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
