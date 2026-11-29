import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path

import yaml

from .client import Ollama
from .experiment import Experiment, report
from .io import digest, dumps, read_json, write_json
from .memory import Memory
from .roles import Roles

PROJECT = Path(__file__).resolve().parents[2]


def validate_config(config):
    mem, ep = config["memory"], config["episode"]
    if mem["candidates"] != 5 or mem["sample_size"] != 3:
        raise ValueError("This protocol uses five candidates and three samples per kind")
    if not isinstance(config["seed"], int) or isinstance(config["seed"], bool):
        raise ValueError("Seed must be an integer")
    for key in ("aggregation_interval", "shortlist", "content_tokens", "guide_tokens"):
        if isinstance(mem[key], bool) or not isinstance(mem[key], int) or mem[key] < 1:
            raise ValueError(f"Invalid memory budget: {key}")
    if mem["aggregation_interval"] < 1 or mem["shortlist"] < 5:
        raise ValueError("Invalid aggregation/retrieval budget")
    if not 0 <= mem["similarity_threshold"] <= 1 or not 0 <= mem["utility_initial"] <= 1:
        raise ValueError("Invalid similarity or initial utility")
    if not 0 < mem["utility_learning_rate"] <= 1:
        raise ValueError("Utility learning rate must be in (0,1]")
    if not 0 <= mem["accuracy_weight"] <= 1:
        raise ValueError("Accuracy weight must be in [0,1]")
    if min(mem["cluster_temperature"], mem["trajectory_temperature"]) <= 0:
        raise ValueError("Sampling temperatures must be positive")
    if ep["max_reflections"] not in (0, 1, 2):
        raise ValueError("At most two in-place reflections are allowed")
    for key in ("first_steps", "continuation_steps", "recent_steps", "compress_every_steps", "invalid_action_streak", "summary_tokens", "evidence_tokens_per_branch"):
        if isinstance(ep[key], bool) or not isinstance(ep[key], int) or ep[key] < 1:
            raise ValueError(f"Invalid episode budget: {key}")


@contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process is using this run directory") from exc
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def prepare_run(project, directory, config):
    files = sorted(list((project / "src").rglob("*.py")) + list((project / "prompts").glob("*.txt")))
    content = {str(p.relative_to(project)): p.read_text(encoding="utf-8") for p in files}
    manifest = read_json(project / config["tasks"])
    signature = digest({"config": config, "source": content, "tasks": manifest})
    info_path = directory / "run_info.json"
    if info_path.exists():
        if read_json(info_path)["fingerprint"] != signature:
            raise ValueError("Code, prompts, config or task manifest changed; use a new run directory")
    else:
        if any(directory.glob("rounds/*.json")) or (directory / "memory_final.json").exists():
            raise ValueError("Refusing an existing run without a matching V3 fingerprint")
        for relative, text in content.items():
            path = directory / "snapshot" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        (directory / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
        write_json(directory / "tasks_snapshot.json", manifest)
        write_json(info_path, {"protocol": "aggregated-experience-v3", "fingerprint": signature})
    seen = set()
    for split, rows in manifest.items():
        for task in rows:
            if task["id"] in seen:
                raise ValueError(f"Task overlap/duplicate in manifest: {split}")
            seen.add(task["id"])
    return manifest


def save_manifest(path, rows):
    if path.exists() and read_json(path) != rows:
        raise ValueError("Task subset/order changed; start a new run rather than changing aggregation history")
    write_json(path, rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description="V3: aggregate experience, two-level sampling, in-place reflection")
    parser.add_argument("command", choices=["check", "smoke", "train", "evaluate", "run", "status", "report"])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--run-dir")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--test-limit", type=int)
    parser.add_argument("--max-steps", type=int, help="initial segment budget")
    parser.add_argument("--continuation-steps", type=int)
    parser.add_argument("--no-reflection", action="store_true")
    args = parser.parse_args(argv)
    if any(x is not None and x < 1 for x in (args.limit, args.test_limit)):
        parser.error("Task limits must be positive")
    directory = PROJECT / (args.run_dir or ("runs/smoke" if args.command == "smoke" else "runs/main"))
    if args.command == "status":
        print(dumps(read_json(directory / "status.json")))
        return
    if args.command == "report":
        print(dumps(report(directory)))
        return
    config = yaml.safe_load((PROJECT / args.config).read_text(encoding="utf-8"))
    if args.command == "smoke":
        args.limit, args.max_steps, args.continuation_steps = 1, 2, 2
        config["episode"]["max_reflections"] = 1
    if args.max_steps is not None:
        config["episode"]["first_steps"] = args.max_steps
    if args.continuation_steps is not None:
        config["episode"]["continuation_steps"] = args.continuation_steps
    if args.no_reflection:
        config["episode"]["max_reflections"] = 0
    validate_config(config)
    with run_lock(directory):
        tasks = prepare_run(PROJECT, directory, config)
        os.environ["ALFWORLD_DATA"] = str((PROJECT / config["data_root"]).parent.resolve())
        client = Ollama(config, PROJECT, directory)
        roles = Roles(client, PROJECT / "prompts", config)
        experiment = Experiment(config, PROJECT, directory, roles)
        if args.command == "check":
            metadata = client.metadata()
            embeddings = client.embed(["清洁前需要持有目标", "搜索目标后清洁并放置"])
            env = experiment.new_environment(tasks["train"][0])
            try:
                initial, _ = env.reset()
            finally:
                env.close()
            result = {"metadata": metadata, "embedding_shape": list(embeddings.shape),
                      "environment_reset": bool(initial), "tasks": {k: len(v) for k, v in tasks.items()}}
            write_json(directory / "check.json", result)
            print(dumps(result))
            return
        if not (directory / "metadata.json").exists():
            write_json(directory / "metadata.json", client.metadata())
        if args.command in {"train", "run", "smoke"}:
            selected = tasks["train"][:args.limit]
            save_manifest(directory / "training_tasks.json", selected)
            memory = experiment.train(selected)
        else:
            memory = Memory(read_json(directory / "memory_final.json"))
        if args.command in {"run", "evaluate"}:
            selected = tasks["test"][:args.test_limit if args.test_limit is not None else args.limit]
            save_manifest(directory / "evaluation_tasks.json", selected)
            experiment.evaluate(selected, memory)
        if args.command == "smoke":
            write_json(directory / "diagnostic.json", {"diagnostic_only": True, "tasks": 1,
                "branches": 3, "first_steps": 2, "continuation_steps": 2,
                "max_reflections": config["episode"]["max_reflections"]})
        print(dumps(report(directory)))


if __name__ == "__main__":
    main()
