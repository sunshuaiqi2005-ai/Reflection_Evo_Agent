from .environment import task_goal
from .io import dumps
from .protocol import (CONTENTS, EVIDENCE, KINDS, PLAN, REFLECTION, SUMMARY,
                       TEXT, TEXTS, TOOLS, array, obj, validate)


def empty_summary():
    return {"confirmed_progress": [], "current_state": [], "failed_attempts": [],
            "remaining_goals": [], "uncertain": []}


def numbered_steps(trace, indices):
    return [{"step": i, **trace["steps"][i - 1]} for i in sorted(set(indices))
            if 1 <= i <= len(trace["steps"])]


def evidence_packet(trace, client, token_budget):
    """Raw evidence is retained with global step numbers; never invent a compressed action."""
    preferred = []
    for field in ("failed_attempts", "current_state", "confirmed_progress"):
        preferred.extend(i for fact in trace["summary"][field] for i in fact["steps"] if i)
    for reflection in trace["reflections"]:
        preferred.extend(reflection["evidence_steps"])
    preferred.extend(range(max(1, len(trace["steps"]) - 3), len(trace["steps"]) + 1))
    preferred.extend(range(1, min(4, len(trace["steps"])) + 1))
    selected = []
    for index in dict.fromkeys(preferred):
        candidate = numbered_steps(trace, [*selected, index])
        if client.tokens(dumps(candidate)) <= token_budget:
            selected.append(index)
    reflections = [{key: r[key] for key in ("stage", "after_step", "evidence_steps", "guidance")}
                   for r in trace["reflections"]]
    return {"id": trace["id"], "task_goal": task_goal(trace["initial_observation"]),
            "plan": trace["original_plan"], "won": trace["won"],
            "total_steps": len(trace["steps"]), "segments": trace["segments"],
            "summary": trace["summary"], "reflections": reflections,
            "evidence": numbered_steps(trace, selected)}


class Roles:
    def __init__(self, client, prompts, config):
        self.client, self.config = client, config
        self.prompts = {p.stem: p.read_text(encoding="utf-8") for p in prompts.glob("*.txt")}

    def call(self, role, data, schema, seed, purpose, token_limit=None):
        value = self.client.chat(role, [{"role": "system", "content": self.prompts[role]},
                                       {"role": "user", "content": dumps(data)}], schema, seed, purpose)
        validate(value, schema)
        if token_limit is not None and self.client.tokens(dumps(value)) > token_limit:
            raise ValueError(f"{purpose}: structured output exceeds {token_limit} tokens; increase its budget or shorten the prompt")
        return value

    def select(self, initial, guide, catalogue, seed, purpose):
        maximum = self.config["memory"]["candidates"]
        ids = array(TEXT, maximum)
        ids["uniqueItems"] = True
        return self.call("selector", {"task_goal": task_goal(initial), "initial_observation": initial,
            "selection_guide": guide, "catalogue": catalogue, "max_candidates": maximum},
            obj({"planner": ids, "error": ids, "environment": ids, "reason": TEXT}), seed, purpose)

    def plan(self, initial, anchor, example, shared, index, seed, purpose):
        return self.call("planner", {"task_goal": task_goal(initial), "initial_observation": initial,
            "flow_experience": anchor, "historical_success": example, "experiences": shared,
            "branch_index": index, "cold_start_strategy": ("prioritize open surfaces", "systematic container search", "adaptive search by visible clues")[index]},
            PLAN, seed, purpose)

    def act(self, messages, seed, purpose):
        return self.client.chat("actor", messages, obj({"action": TEXT}), seed, purpose)["action"]

    def compress(self, trace, until, seed, purpose):
        """Only new raw steps are folded in; previous facts keep source step references."""
        covered = trace.get("summary_covered_steps", 0)
        summary = trace.get("summary", empty_summary())
        if until <= covered:
            return summary, covered
        settings = self.config["model"]["roles"]["compressor"]
        while covered < until:
            end = covered
            payload = None
            while end < until:
                candidate = {"task_goal": task_goal(trace["initial_observation"]),
                    "initial_observation": trace["initial_observation"], "previous_summary": summary,
                    "plan": trace["plan"], "raw_steps": numbered_steps(trace, range(covered + 1, end + 2)),
                    "summary_token_limit": self.config["episode"]["summary_tokens"]}
                messages = [{"role": "system", "content": self.prompts["compressor"]},
                            {"role": "user", "content": dumps(candidate)}]
                if self.client.message_tokens(messages) + settings["output"] > settings["context"]:
                    break
                payload, end = candidate, end + 1
            if payload is None:
                raise ValueError("One raw feedback item exceeds compressor context; no history was discarded")
            summary = self.call("compressor", payload, SUMMARY, seed, purpose + f"/through-{end}",
                                self.config["episode"]["summary_tokens"])
            for field in ("confirmed_progress", "current_state", "failed_attempts"):
                for fact in summary[field]:
                    if not fact["steps"] or any(i < 0 or i > end for i in fact["steps"]):
                        raise ValueError("Summary fact lacks valid source steps (0 denotes initial observation)")
            covered = end
        return summary, covered

    def reflect(self, trace, reference, seed, purpose):
        payload = {"task_goal": task_goal(trace["initial_observation"]), "plan": trace["plan"],
            "current_summary": trace["summary"], "recent_feedback": numbered_steps(trace, range(max(1, len(trace["steps"]) - 3), len(trace["steps"]) + 1)),
            "successful_reference": reference, "completed_steps": len(trace["steps"]),
            "continuation_steps": self.config["episode"]["continuation_steps"], "environment_reset": False}
        result = self.call("reflector", payload, REFLECTION, seed, purpose)
        if not result["evidence_steps"] or any(i < 1 or i > len(trace["steps"]) for i in result["evidence_steps"]):
            raise ValueError("Reflection cites a nonexistent step")
        return result

    def evaluate_experiences(self, initial, experiences, packets, seed, purpose):
        if not experiences:
            return {"reviews": []}
        # The LLM returns ONLY score + reason, in input order; identity/version are owned by code.
        review = obj({"score": {"type": "number", "minimum": 0, "maximum": 1}, "reason": TEXT})
        reviews = array(review, len(experiences))
        reviews["minItems"] = len(experiences)
        result = self.call("evaluator", {"task_goal": task_goal(initial), "provided_experiences": experiences,
            "branches": packets}, obj({"reviews": reviews}), seed, purpose)
        if any(not item["reason"].strip() for item in result["reviews"]):
            raise ValueError("Each cluster evaluation requires a reason")
        return {"reviews": [{"cluster_id": experience["id"], "content_version": experience["content_version"],
                             **evaluation} for experience, evaluation in zip(experiences, result["reviews"])]}

    def write_experiences(self, initial, packets, selection_context, evaluation, seed, purpose):
        if not packets or any(not p["won"] for p in packets):
            raise ValueError("Experience writer accepts final-success branches only")
        repaired = any(p["reflections"] for p in packets)
        schemas = {}
        for kind in (*KINDS, "selection"):
            properties = {"content": CONTENTS[kind], "evidence": array(EVIDENCE)}
            if kind == "environment":
                properties["tool_key"] = {"type": "string", "enum": list(TOOLS)}
            schemas[kind] = array(obj(properties))
            if kind != "error" or repaired:
                schemas[kind]["minItems"] = 1
            else:
                schemas[kind]["maxItems"] = 0
        return self.call("writer", {"task_goal": task_goal(initial), "successful_branches": packets,
                         "selection_context": selection_context, "usage_evaluation": evaluation},
                         obj(schemas), seed, purpose)

    def assign(self, kind, content, candidates, seed, purpose):
        if not candidates:
            return None
        result = self.call("manager", {"operation": "assign", "type": kind,
            "new_content": content, "candidates": candidates},
            obj({"cluster_id": {"type": ["string", "null"]}, "reason": TEXT}), seed, purpose)
        identifier = result["cluster_id"]
        if identifier is not None and identifier not in {c["id"] for c in candidates}:
            raise ValueError("Manager assigned experience to a cluster outside its shortlist")
        return identifier

    def consolidate(self, kind, old_content, sources, seed, purpose):
        limit = self.config["memory"]["guide_tokens" if kind == "selection" else "content_tokens"]
        # Keep file paths and other internal task metadata out of model input; deduplicate actual evidence.
        raw = {(f["branch_id"], f["step"]): f for s in sources for f in s["feedback"]}
        visible_sources = [{key: s[key] for key in ("id", "content", "tool_key", "evidence")} for s in sources]
        result = self.call("manager", {"operation": "consolidate", "type": kind,
            "old_content": old_content, "new_sources": visible_sources, "source_feedback": list(raw.values()), "content_token_limit": limit},
            obj({"content": CONTENTS[kind], "change_kind": {"type": "string", "enum": ["unchanged", "compatible", "replacement"]},
                 "reason": TEXT}), seed, purpose)
        if self.client.tokens(dumps(result["content"])) > limit:
            raise ValueError(f"{purpose}: aggregated content exceeds {limit} tokens")
        if result["change_kind"] == "unchanged" and result["content"] != old_content:
            raise ValueError("Manager marked changed text as unchanged")
        return result
