"""Three independent worlds; reflection extends the SAME world and trajectory."""
from copy import deepcopy
from pathlib import Path

from .environment import Alfworld, task_goal
from .io import digest, dumps, event, read_json, seed_for, write_json
from .memory import Memory
from .roles import empty_summary, evidence_packet
from .sampling import group_values


def rejected(observation):
    text = observation.strip().lower()
    return text.startswith(("nothing happens", "invalid action", "invalid command"))


class Experiment:
    def __init__(self, config, project, directory, roles, environment=Alfworld):
        self.config, self.project, self.directory = config, Path(project), Path(directory)
        self.roles, self.client, self.environment = roles, roles.client, environment
        self.seed = config["seed"]

    def new_environment(self, task):
        return self.environment(self.project / self.config["data_root"] / task["game_path"],
                                seed_for(self.seed, "environment", task["id"]))

    def _compress(self, trace, until, tag):
        summary, covered = self.roles.compress(trace, until, seed_for(self.seed, trace["id"], tag),
                                               trace["id"] + "/summary/" + tag)
        trace["summary"], trace["summary_covered_steps"] = summary, covered

    def actor_messages(self, trace):
        recent = self.config["episode"]["recent_steps"]
        # Keep ALL steps not yet represented in the summary, plus at least the last four.
        start = min(trace["summary_covered_steps"], max(0, len(trace["steps"]) - recent))
        payload = {"task_goal": task_goal(trace["initial_observation"]),
                   "initial_observation": trace["initial_observation"], "plan": trace["plan"],
                   "experiences": [e for e in trace["provided"] if e["type"] != "planner"],
                   "summary": trace["summary"], "summary_covers_through_step": trace["summary_covered_steps"],
                   "reflection_guidance": trace["reflections"][-1]["guidance"] if trace["reflections"] else [],
                   "environment_reset": False}
        messages = [{"role": "system", "content": self.roles.prompts["actor"]},
                    {"role": "user", "content": dumps(payload)}]
        for number, step in enumerate(trace["steps"][start:], start + 1):
            messages.append({"role": "assistant", "content": dumps({"action": step["action"]})})
            messages.append({"role": "user", "content": dumps({"step": number, "observation": step["observation"],
                "task_score": step["score"], "task_done": step["done"], "task_won": step["won"]})})
        return messages

    def _actor_input(self, trace):
        cfg = self.config["episode"]
        prefix = max(0, len(trace["steps"]) - cfg["recent_steps"])
        if prefix - trace["summary_covered_steps"] >= cfg["compress_every_steps"]:
            self._compress(trace, prefix, f"rolling-{prefix}")
        messages = self.actor_messages(trace)
        settings = self.config["model"]["roles"]["actor"]
        if self.client.message_tokens(messages) + settings["output"] > settings["context"]:
            if prefix > trace["summary_covered_steps"]:
                self._compress(trace, prefix, f"context-{prefix}")
                messages = self.actor_messages(trace)
            if self.client.message_tokens(messages) + settings["output"] > settings["context"]:
                raise ValueError("Actor context still exceeds budget after compression; task and raw recent feedback were not truncated")
        return messages

    def _segment(self, trace, env, stage, save, sampling_tag):
        cfg = self.config["episode"]
        if not trace["segments"] or trace["segments"][-1]["index"] != stage:
            trace["segments"].append({"index": stage, "start_step": len(trace["steps"]) + 1,
                "end_step": len(trace["steps"]), "budget": cfg["first_steps"] if stage == 0 else cfg["continuation_steps"],
                "complete": False, "won": False, "reason": None})
            trace["invalid_streak"] = 0
            save()
        segment = trace["segments"][-1]
        while (not trace["won"] and not trace["done"]
               and len(trace["steps"]) - segment["start_step"] + 1 < segment["budget"]
               and trace["invalid_streak"] < cfg["invalid_action_streak"]):
            messages = self._actor_input(trace)
            number = len(trace["steps"]) + 1
            action = self.roles.act(messages, seed_for(self.seed, sampling_tag, trace["task_id"],
                trace["branch_index"], "action", number), trace["id"] + f"/action-{number}")
            observation, score, done, won = env.step(action)
            invalid = rejected(observation)
            trace["steps"].append({"action": action, "observation": observation, "score": score,
                                   "done": done, "won": won, "invalid": invalid, "segment": stage})
            trace["won"], trace["done"] = won, done
            trace["invalid_streak"] = trace["invalid_streak"] + 1 if invalid else 0
            segment["end_step"] = len(trace["steps"])
            save()
            event(self.directory, "step", branch_id=trace["id"], segment=stage, step=number, action=action, won=won)
            print(f"  {trace['id']} segment {stage}: step {number}: {action}", flush=True)
        segment["reason"] = ("won" if trace["won"] else "environment_done" if trace["done"] else
                             "invalid_action_streak" if trace["invalid_streak"] >= cfg["invalid_action_streak"] else "segment_budget")
        segment["won"] = trace["won"]
        self._compress(trace, len(trace["steps"]), f"segment-{stage}-end")
        segment["complete"] = True
        save()

    def _reference(self, initial, successes, memory):
        if successes:
            best = min(successes, key=lambda t: (len(t["steps"]), t["id"]))
            packet = evidence_packet(best, self.client, self.config["episode"]["evidence_tokens_per_branch"])
            return {"id": best["id"], "same_task": True, "goal": task_goal(initial),
                    "total_steps": len(best["steps"]), "compact_trace": {
                        "summary": best["summary"], "key_steps": packet["evidence"]}}
        reference = memory.historical_reference(initial, self.client, self.config["memory"]["similarity_threshold"])
        if reference:
            reference["same_task"] = False
        return reference

    def solve(self, task, memory, label, sampling_tag, reflections=True):
        path = self.directory / "solutions" / (label + ".json")
        progress = path.with_suffix(".progress.json")
        fingerprint = digest(memory.data)
        if path.exists():
            result = read_json(path)
            if result["memory_digest"] != fingerprint or result["task_id"] != task["id"]:
                raise ValueError("Saved solution belongs to another task or memory snapshot")
            return result
        result = read_json(progress) if progress.exists() else None
        if result and (result["memory_digest"] != fingerprint or result["task_id"] != task["id"]):
            raise ValueError("In-progress solution belongs to a different memory/task")
        environments = []
        try:
            initials, initial_wins = [], []
            for index in range(3):
                env = self.new_environment(task)
                environments.append(env)
                initial, won = env.reset()
                initials.append(initial)
                initial_wins.append(won)
            if len(set(initials)) != 1:
                raise ValueError("Three branches must start from the same visible task state")
            if result is None:
                selection = memory.select(initials[0], self.roles, self.config["memory"],
                    seed_for(self.seed, sampling_tag, task["id"], "selection"), label + "/selection", self.directory)
                result = {"task_id": task["id"], "initial_observation": initials[0], "memory_digest": fingerprint,
                          "memory_version": memory.data["version"], "selection": selection,
                          "episodes": [], "stage_references": {}}
                for index, anchor in enumerate(selection["anchors"]):
                    shared = selection["selected"]["error"] + selection["selected"]["environment"]
                    supplied = deepcopy(shared + ([anchor["cluster"]] if anchor["cluster"] else []))
                    result["episodes"].append({"id": label + f"-plan{index + 1}", "task_id": task["id"],
                        "branch_index": index, "initial_observation": initials[index], "original_plan": None, "plan": None,
                        "provided": supplied, "example_id": anchor["trajectory"]["id"] if anchor["trajectory"] else None,
                        "steps": [], "segments": [], "reflections": [], "summary": empty_summary(),
                        "summary_covered_steps": 0, "won": initial_wins[index], "done": False,
                        "invalid_streak": 0, "termination": None})
            def save():
                write_json(progress, result)
            save()
            # Checkpoint recovery replays saved actions into fresh worlds, without model calls.
            # This is process recovery, never a reset between reflection segments.
            for index, trace in enumerate(result["episodes"]):
                if initials[index] != trace["initial_observation"]:
                    raise ValueError("Environment initial state changed during recovery")
                for saved in trace["steps"]:
                    observation, score, done, won = environments[index].step(saved["action"])
                    actual = {"observation": observation, "score": score, "done": done, "won": won}
                    if actual != {k: saved[k] for k in actual}:
                        raise ValueError("Environment replay diverged; refusing to continue from an invented state")
                if trace["plan"] is None:
                    anchor = result["selection"]["anchors"][index]
                    shared = result["selection"]["selected"]["error"] + result["selection"]["selected"]["environment"]
                    plan = self.roles.plan(initials[index], anchor["cluster"], Memory.example(anchor["trajectory"]),
                        shared, index, seed_for(self.seed, sampling_tag, task["id"], index, "planner"), trace["id"] + "/planner")
                    trace["original_plan"], trace["plan"] = deepcopy(plan), plan
                    save()
            maximum = self.config["episode"]["max_reflections"] if reflections else 0
            for stage in range(maximum + 1):
                if stage and str(stage) not in result["stage_references"]:
                    # Freeze same-task references at the start of each reflection wave.
                    successes = [t for t in result["episodes"] if t["won"]]
                    result["stage_references"][str(stage)] = self._reference(initials[0], successes, memory)
                    save()
                for index, trace in enumerate(result["episodes"]):
                    current = next((s for s in trace["segments"] if s["index"] == stage), None)
                    if current and current["complete"]:
                        continue
                    if current is None and (trace["won"] or trace["done"]):
                        continue
                    if stage and not any(r["stage"] == stage for r in trace["reflections"]):
                        reflection = self.roles.reflect(trace, result["stage_references"][str(stage)],
                            seed_for(self.seed, sampling_tag, task["id"], index, "reflection", stage),
                            trace["id"] + f"/reflection-{stage}")
                        trace["reflections"].append({**reflection, "stage": stage, "after_step": len(trace["steps"]),
                            "reference_id": (result["stage_references"][str(stage)] or {}).get("id")})
                        trace["plan"] = reflection["revised_plan"]
                        save()
                    self._segment(trace, environments[index], stage, save, sampling_tag)
            values = group_values(result["episodes"])
            for trace in result["episodes"]:
                trace["value"] = values[trace["id"]]
                trace["termination"] = "won" if trace["won"] else "environment_done" if trace["done"] else "reflection_limit"
                write_json(self.directory / "episodes" / (trace["id"] + ".json"), trace)
            result["trajectory_values"] = values
            write_json(path, result)
            progress.unlink(missing_ok=True)
            return result
        finally:
            for env in environments:
                env.close()

    def _packets(self, result):
        return [evidence_packet(t, self.client, self.config["episode"]["evidence_tokens_per_branch"])
                for t in result["episodes"]]

    @staticmethod
    def _validate_shown_sources(extracted, guides, packets):
        visible = {p["id"]: {s["step"] for s in p["evidence"]} for p in packets}
        for candidate in [c for group in extracted.values() for c in group] + guides:
            for ref in candidate["evidence"]:
                if ref["branch_id"] not in visible or any(i not in visible[ref["branch_id"]] for i in ref["steps"]):
                    raise ValueError("Writer cited evidence outside its successful-branch input")

    def train(self, tasks):
        memory = Memory()
        for index, task in enumerate(tasks, 1):
            path = self.directory / "rounds" / f"{index:03d}.json"
            if path.exists():
                saved = read_json(path)
                if saved["task_id"] != task["id"] or saved["memory_before"] != digest(memory.data):
                    raise ValueError("Training order or committed memory chain changed")
                memory = Memory(saved["memory_after"])
                continue
            if task["id"] in memory.data["processed_tasks"]:
                raise ValueError("Duplicate task in training manifest")
            write_json(self.directory / "status.json", {"phase": "train", "round": index, "total": len(tasks)})
            before = digest(memory.data)
            result = self.solve(task, memory, f"train-{index:03d}", "train")
            packets = self._packets(result)
            supplied = {}
            for trace in result["episodes"]:
                for item in trace["provided"]:
                    supplied.setdefault(item["id"], {**item, "branch_ids": []})["branch_ids"].append(trace["id"])
            review = (self.roles.evaluate_experiences(result["initial_observation"], list(supplied.values()), packets,
                seed_for(self.seed, "evaluate-experiences", task["id"]), f"round-{index}/evaluate-experiences") if supplied else
                {"reviews": []})
            successful_packets = [p for p in packets if p["won"]]
            selection_context = {"reason": result["selection"]["choice"]["reason"],
                "candidates": result["selection"]["candidates"],
                "provided": [{"id": e["id"], "type": e["type"],
                    "branch_ids": e["branch_ids"],
                    "state": e["content"].get("state", e["content"].get("goal_pattern"))} for e in supplied.values()]}
            written = (self.roles.write_experiences(result["initial_observation"], successful_packets, selection_context, review,
                seed_for(self.seed, "write-experiences", task["id"]), f"round-{index}/write-experiences") if successful_packets else
                {"error": [], "environment": [], "planner": [], "selection": []})
            extracted = {kind: written[kind] for kind in ("error", "environment", "planner")}
            guides = written["selection"]
            self._validate_shown_sources(extracted, guides, successful_packets)
            after = Memory(memory.data)
            after.record_uses(result["episodes"])
            after.apply_reviews(review["reviews"], result["episodes"], task["id"],
                                self.config["memory"]["utility_learning_rate"], self.config["memory"]["accuracy_weight"])
            after.register_trajectories(result["episodes"], packets, result["trajectory_values"], self.client)
            after.stage(extracted, guides, result["episodes"], self.roles,
                        self.config["memory"], seed_for(self.seed, "stage", index), f"round-{index}")
            after.data["task_count"] += 1
            boundary = after.data["task_count"] % self.config["memory"]["aggregation_interval"] == 0
            if boundary or index == len(tasks):
                after.flush(self.roles, self.config["memory"], seed_for(self.seed, "flush", index), f"round-{index}/aggregate")
            after.data["processed_tasks"].append(task["id"])
            after.data["version"] += 1
            # Round JSON is the sole transaction commit, including old-version reviews and new content.
            write_json(path, {"task_id": task["id"], "memory_before": before, "solution": result,
                             "review": review, "extracted": extracted, "selection_experiences": guides, "aggregation_boundary": boundary,
                             "tail_flush": index == len(tasks) and not boundary, "memory_after": after.data})
            memory = after
            write_json(self.directory / "memory.json", memory.data)
            event(self.directory, "memory_commit", round=index, clusters=len(memory.data["clusters"]),
                  memory_version=memory.data["version"], aggregation_boundary=boundary)
        write_json(self.directory / "memory_final.json", memory.data)
        write_json(self.directory / "status.json", {"phase": "trained", "completed": len(tasks)})
        return memory

    def evaluate(self, tasks, memory):
        before = digest(memory.data)
        outcomes = {}
        for name, snapshot in (("initial", Memory()), ("final", Memory(memory.data))):
            signature = digest(snapshot.data)[:12]
            rows = []
            for index, task in enumerate(tasks, 1):
                write_json(self.directory / "status.json", {"phase": "evaluate", "group": name,
                    "completed": index - 1, "total": len(tasks)})
                rows.append(self.solve(task, snapshot, f"test-{name}-{signature}-{index:03d}", "evaluate",
                                       reflections=self.config["evaluation"]["reflections"]))
            outcomes[name] = rows
        if digest(memory.data) != before:
            raise AssertionError("Evaluation mutated training memory")
        result = {"outcomes": outcomes, "metrics": {name: metrics(rows) for name, rows in outcomes.items()},
                  "frozen_memory_digest": before}
        write_json(self.directory / "evaluation.json", result)
        write_json(self.directory / "status.json", {"phase": "complete", "metrics": result["metrics"]})
        return result


def metrics(rows):
    traces = [t for row in rows for t in row["episodes"]]
    if not traces:
        return {"tasks": len(rows), "trajectories": 0, "success_rate": None}
    initial = lambda t: bool(t["segments"][0]["won"]) if t["segments"] else bool(t["won"])
    return {"tasks": len(rows), "trajectories": len(traces),
            "initial_segment_success_rate": sum(initial(t) for t in traces) / len(traces),
            "initial_first_plan_success_rate": sum(initial(r["episodes"][0]) for r in rows) / len(rows),
            "first_plan_success_rate": sum(r["episodes"][0]["won"] for r in rows) / len(rows),
            "success_rate": sum(t["won"] for t in traces) / len(traces),
            "task_any_success_rate": sum(any(t["won"] for t in r["episodes"]) for r in rows) / len(rows),
            "mean_total_steps": sum(len(t["steps"]) for t in traces) / len(traces),
            "segments": sum(len(t["segments"]) for t in traces),
            "reflections": sum(len(t["reflections"]) for t in traces)}


def report(directory):
    directory = Path(directory)
    rounds = [read_json(p) for p in sorted((directory / "rounds").glob("*.json"))]
    calls = [read_json(p) for p in (directory / "model_calls").glob("*.json")]
    value = {"completed_tasks": len(rounds), "training": metrics([r["solution"] for r in rounds]),
             "model_calls": len(calls),
             "prompt_tokens": sum(c["response"].get("prompt_eval_count", 0) for c in calls),
             "output_tokens": sum(c["response"].get("eval_count", 0) for c in calls)}
    if (directory / "evaluation.json").exists():
        value["evaluation"] = read_json(directory / "evaluation.json")["metrics"]
    if (directory / "memory_final.json").exists():
        mem = read_json(directory / "memory_final.json")
        value["memory"] = {"clusters": len(mem["clusters"]), "sources": len(mem["sources"]),
                           "success_traces": len(mem["trajectories"]), "guide_version": mem["guide_version"]}
    write_json(directory / "report.json", value)
    (directory / "report.md").write_text("# V3 结果\n\n每题三条完整轨迹，反思后现场续跑；首段与最终结果分别统计。\n\n```json\n" +
        __import__("json").dumps(value, ensure_ascii=False, indent=2) + "\n```\n", encoding="utf-8")
    return value
