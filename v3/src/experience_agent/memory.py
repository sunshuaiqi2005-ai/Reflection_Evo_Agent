from copy import deepcopy
import math

import numpy as np

from .environment import task_goal
from .io import digest, dumps, event, seed_for
from .protocol import CONTENTS, KINDS, TOOLS, validate, validate_evidence
from .sampling import weighted_sample


def normalized(vector):
    value = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(value)
    if value.ndim != 1 or not np.isfinite(value).all() or norm <= 0:
        raise ValueError("Invalid state/flow embedding")
    return (value / norm).tolist()


def index_text(kind, content):
    if kind == "planner":
        return dumps({key: content[key] for key in ("goal_pattern", "conditions", "strategy", "workflow")})
    return content["state"]


def provided(cluster):
    return {key: deepcopy(cluster[key]) for key in ("id", "type", "content_version", "content")}


class Memory:
    def __init__(self, data=None):
        if data is not None and data.get("schema_version") != 3:
            raise ValueError("Expected V3 memory; V2 runs must not be reused or silently migrated")
        self.data = deepcopy(data) if data is not None else {
            "schema_version": 3, "version": 0, "task_count": 0, "next_cluster": 1,
            "clusters": {}, "trajectories": {}, "sources": {}, "pending": {},
            "guide": None, "guide_version": 0, "guide_history": [], "guide_sources": [],
            "pending_guide": [], "processed_tasks": [], "usage_events": [], "review_history": [],
        }

    def embed(self, client, text):
        return normalized(client.embed([text])[0])

    def catalogue(self, initial, roles, config):
        if not self.data["clusters"]:
            return {kind: [] for kind in KINDS}
        query = self.embed(roles.client, task_goal(initial))
        result = {}
        for kind in KINDS:
            clusters = [c for c in self.data["clusters"].values() if c["type"] == kind]
            if kind == "planner":
                clusters = [c for c in clusters if any(
                    self.data["trajectories"][i]["won"] for i in c["trajectory_ids"])]
            clusters.sort(key=lambda c: -float(np.dot(query, c["vector"])))
            cards = []
            for cluster in clusters[:config["shortlist"]]:
                content = cluster["content"]
                description = ({key: content[key] for key in ("goal_pattern", "conditions", "strategy")}
                               if kind == "planner" else {"state": content["state"]})
                cards.append({"id": cluster["id"], **description})
            result[kind] = cards
        return result

    def select(self, initial, roles, config, seed, purpose, directory):
        catalogue = self.catalogue(initial, roles, config)
        # Trim retrieval candidates, never the full current guide or the task instruction.
        settings = roles.config["model"]["roles"]["selector"]
        while any(catalogue.values()):
            payload = {"task_goal": task_goal(initial), "initial_observation": initial,
                       "selection_guide": self.data["guide"], "catalogue": catalogue,
                       "max_candidates": config["candidates"]}
            messages = [{"role": "system", "content": roles.prompts["selector"]},
                        {"role": "user", "content": dumps(payload)}]
            if roles.client.message_tokens(messages) + settings["output"] <= settings["context"]:
                break
            largest = max(KINDS, key=lambda k: roles.client.tokens(dumps(catalogue[k])))
            catalogue[largest].pop()
        choice = (roles.select(initial, self.data["guide"], catalogue, seed, purpose)
                  if any(catalogue.values()) else
                  {"planner": [], "error": [], "environment": [], "reason": "Empty memory"})
        candidates = {}
        for kind in KINDS:
            allowed = {c["id"]: c for c in catalogue[kind]}
            identifiers = choice[kind]
            if len(identifiers) > config["candidates"] or len(set(identifiers)) != len(identifiers):
                raise ValueError("Selector returned too many or duplicate candidates")
            if any(i not in allowed for i in identifiers):
                raise ValueError("Selector returned a cluster outside its typed catalogue")
            candidates[kind] = identifiers
        selected, draw_logs = {}, {}
        for kind in KINDS:
            pool = [self.data["clusters"][i] for i in candidates[kind]]
            chosen, draws = weighted_sample(pool, config["sample_size"], lambda c: c["utility"],
                lambda c: c["use_count"], config["cluster_temperature"], seed_for(seed, "cluster", kind))
            selected[kind], draw_logs[kind] = [provided(c) for c in chosen], draws
        anchors = []
        for cluster in selected["planner"]:
            stored = self.data["clusters"][cluster["id"]]
            pool = [self.data["trajectories"][i] for i in stored["trajectory_ids"]
                    if self.data["trajectories"][i]["won"]]
            chosen, draws = weighted_sample(pool, 1, lambda t: t["value"], lambda t: t["use_count"],
                config["trajectory_temperature"], seed_for(seed, "trajectory", cluster["id"]))
            anchors.append({"cluster": cluster, "trajectory": deepcopy(chosen[0]), "draws": draws})
        while len(anchors) < config["sample_size"]:
            anchors.append({"cluster": None, "trajectory": None, "draws": []})
        result = {"guide_version": self.data["guide_version"], "memory_version": self.data["version"],
                  "catalogue": catalogue, "choice": choice, "candidates": candidates,
                  "selected": selected, "cluster_draws": draw_logs, "anchors": anchors}
        event(directory, "selection", purpose=purpose, memory_version=self.data["version"],
              candidates=candidates, selected={k: [c["id"] for c in v] for k, v in selected.items()})
        return result

    @staticmethod
    def example(trajectory):
        if trajectory is None:
            return None
        return {key: deepcopy(trajectory[key]) for key in ("id", "goal", "total_steps", "value", "compact_trace")}

    def historical_reference(self, initial, client, threshold):
        if not self.data["trajectories"]:
            return None
        query = self.embed(client, task_goal(initial))
        pool = [t for t in self.data["trajectories"].values() if t["won"]
                and np.dot(query, t["goal_vector"]) >= threshold]
        if not pool:
            return None
        match = max(pool, key=lambda t: (float(np.dot(query, t["goal_vector"])), t["value"]))
        return self.example(match)

    def record_uses(self, traces):
        seen = set(self.data["usage_events"])
        for trace in traces:
            for ref in trace["provided"]:
                cluster = self.data["clusters"][ref["id"]]
                if cluster["content_version"] != ref["content_version"]:
                    raise ValueError("Cannot credit usage to a rewritten cluster version")
                key = f"cluster/{trace['id']}/{ref['id']}"
                if key not in seen:
                    cluster["use_count"] += 1
                    seen.add(key)
            tid = trace.get("example_id")
            if tid:
                key = f"trajectory/{trace['id']}/{tid}"
                if key not in seen:
                    self.data["trajectories"][tid]["use_count"] += 1
                    seen.add(key)
        self.data["usage_events"] = sorted(seen)

    def apply_reviews(self, reviews, traces, task_id, learning_rate, accuracy_weight=.5):
        if not 0 < learning_rate <= 1 or not 0 <= accuracy_weight <= 1:
            raise ValueError("Invalid smoothing/accuracy weight")
        expected = {ref["id"] for t in traces for ref in t["provided"]}
        identifiers = [r["cluster_id"] for r in reviews]
        if len(set(identifiers)) != len(identifiers) or set(identifiers) != expected:
            raise ValueError("Evaluator must cover each provided old cluster exactly once")
        lookup = {t["id"]: t for t in traces}
        updates = []
        for review in reviews:
            cluster = self.data["clusters"][review["cluster_id"]]
            if review["content_version"] != cluster["content_version"]:
                raise ValueError("Review version mismatch")
            allowed_branches = {t["id"] for t in traces if review["cluster_id"] in {r["id"] for r in t["provided"]}}
            coefficient = review["score"]
            if isinstance(coefficient, bool) or not isinstance(coefficient, (int, float)) or not math.isfinite(coefficient) or not 0 <= coefficient <= 1:
                raise ValueError("Cluster effectiveness must be finite and in [0,1]")
            if not isinstance(review["reason"], str) or not review["reason"].strip():
                raise ValueError("Each cluster evaluation requires a reason")
            # A is computed by code over this cluster's served branches, never supplied by the LLM.
            accuracy = sum(lookup[i]["won"] for i in allowed_branches) / len(allowed_branches)
            reward = accuracy_weight * accuracy + (1 - accuracy_weight) * coefficient
            updates.append((review, cluster, sorted(allowed_branches), accuracy, reward))
        # Validate the full batch before mutating any cluster.
        for review, cluster, allowed_branches, accuracy, reward in updates:
            old = cluster["utility"]
            cluster["utility"] += learning_rate * (reward - cluster["utility"])
            cluster["review_count"] += 1
            self.data["review_history"].append({"task_id": task_id, **deepcopy(review),
                "accuracy": accuracy, "served_branches": allowed_branches, "accuracy_weight": accuracy_weight,
                "reward": reward, "utility_before": old, "utility_after": cluster["utility"]})

    def register_trajectories(self, traces, packets, values, client):
        for trace, packet in zip(traces, packets):
            if not trace["won"]:
                continue
            goal = task_goal(trace["initial_observation"])
            if trace["id"] not in self.data["trajectories"]:
                self.data["trajectories"][trace["id"]] = {
                    "id": trace["id"], "task_id": trace["task_id"], "goal": goal,
                    "goal_vector": self.embed(client, goal), "won": True, "value": values[trace["id"]],
                    "total_steps": len(trace["steps"]), "use_count": 0,
                    "full_trace_ref": "episodes/" + trace["id"] + ".json",
                    "compact_trace": {"summary": deepcopy(trace["summary"]),
                                      "key_steps": deepcopy(packet["evidence"])}}

    def _source(self, kind, candidate, traces, task_id):
        validate(candidate["content"], CONTENTS[kind])
        validate_evidence(candidate["evidence"], traces)
        if not candidate["evidence"]:
            raise ValueError("Generated experience requires actual trajectory evidence")
        lookup = {t["id"]: t for t in traces}
        if any(not lookup[e["branch_id"]]["won"] for e in candidate["evidence"]):
            raise ValueError("All experience types must derive from final-success branches; failed repairs are not summarized")
        if kind == "error":
            supported = False
            for evidence in candidate["evidence"]:
                trace = lookup[evidence["branch_id"]]
                if trace["won"] and trace["reflections"]:
                    boundary = trace["segments"][0]["end_step"]
                    if any(i <= boundary for i in evidence["steps"]) and any(i > boundary for i in evidence["steps"]):
                        supported = True
            if not supported or not candidate["content"]["observed_effect"].strip():
                raise ValueError("Error experience requires evidence before and after a successful correction")
        tool = candidate.get("tool_key")
        if kind == "environment" and tool not in TOOLS:
            raise ValueError("Unknown tool/interface key")
        # Same task + same content is one source, even if the model repeats the extraction.
        identifier = "R" + digest([task_id, kind, tool, candidate["content"]])[:20]
        feedback = [{"branch_id": ref["branch_id"], "step": i, **deepcopy(lookup[ref["branch_id"]]["steps"][i - 1])}
                    for ref in candidate["evidence"] for i in ref["steps"]]
        return {"id": identifier, "type": kind, "task_id": task_id, "content": deepcopy(candidate["content"]),
                "tool_key": tool, "evidence": deepcopy(candidate["evidence"]),
                "feedback": feedback,
                "trajectory_ids": list(dict.fromkeys(e["branch_id"] for e in candidate["evidence"]
                                                     if lookup[e["branch_id"]]["won"]))}

    def _new_cluster(self, kind, source, vector, initial_utility):
        identifier = f"C{self.data['next_cluster']:05d}"
        self.data["next_cluster"] += 1
        cluster = {"id": identifier, "type": kind, "content": deepcopy(source["content"]),
                   "content_version": 0, "vector": vector, "tool_key": source["tool_key"],
                   "aggregate_count": 0, "utility": initial_utility, "use_count": 0,
                   "review_count": 0, "source_ids": [], "trajectory_ids": [], "history": []}
        self.data["clusters"][identifier] = cluster
        return cluster

    def stage(self, extracted, selection_candidates, traces, roles, config, seed, purpose):
        task_id = traces[0]["task_id"]
        created = set()
        for kind in (*KINDS, "selection"):
            candidates = selection_candidates if kind == "selection" else extracted[kind]
            for candidate in candidates:
                source = self._source(kind, candidate, traces, task_id)
                if source["id"] in self.data["sources"]:
                    continue
                self.data["sources"][source["id"]] = source
                if kind == "selection":
                    self.data["pending_guide"].append(source["id"])
                    continue
                vector = self.embed(roles.client, index_text(kind, source["content"]))
                clusters = [c for c in self.data["clusters"].values() if c["type"] == kind]
                if kind == "environment":
                    cluster = next((c for c in clusters if c["tool_key"] == source["tool_key"]), None)
                else:
                    clusters.sort(key=lambda c: -float(np.dot(vector, c["vector"])))
                    close = [c for c in clusters if np.dot(vector, c["vector"]) >= config["similarity_threshold"]][:3]
                    target = roles.assign(kind, source["content"], [provided(c) for c in close],
                                          seed_for(seed, source["id"], "assign"), purpose + "/assign-" + source["id"])
                    cluster = self.data["clusters"].get(target) if target else None
                if cluster is None:
                    cluster = self._new_cluster(kind, source, vector, config["utility_initial"])
                    created.add(cluster["id"])
                self.data["pending"].setdefault(cluster["id"], []).append(source["id"])
                if kind == "planner":
                    cluster["trajectory_ids"] = list(dict.fromkeys(cluster["trajectory_ids"] + source["trajectory_ids"]))
        # New clusters are immediately initialized; established content waits for the four-task boundary.
        for identifier in sorted(created):
            self._aggregate(identifier, roles, config, seed, purpose + "/initialize")

    def _aggregate(self, identifier, roles, config, seed, purpose):
        pending = self.data["pending"].get(identifier, [])
        if not pending:
            return
        cluster = self.data["clusters"][identifier]
        sources = [self.data["sources"][i] for i in pending]
        old_content = cluster["content"] if cluster["aggregate_count"] else None
        # A fully identical body needs no rewriting or utility reinitialization.
        identical = old_content is not None and all(s["content"] == old_content for s in sources)
        result = ({"content": old_content, "change_kind": "unchanged", "reason": "Identical content; new provenance only"}
                  if identical else roles.consolidate(cluster["type"], old_content, sources,
                    seed_for(seed, identifier, digest(pending)), purpose + "/" + identifier))
        content = result["content"]
        validate(content, CONTENTS[cluster["type"]])
        if roles.client.tokens(dumps(content)) > config["content_tokens"]:
            raise ValueError("Aggregated cluster exceeds its configured token budget")
        changed = old_content is None or content != old_content
        if result["change_kind"] == "unchanged" and changed:
            raise ValueError("Changed content cannot be marked unchanged")
        old_k, new_k = cluster["aggregate_count"], len(pending)
        if changed:
            if old_content is not None:
                cluster["history"].append({key: deepcopy(cluster[key]) for key in
                    ("content_version", "content", "utility", "review_count", "aggregate_count", "source_ids")})
            if old_k and result["change_kind"] == "compatible":
                cluster["utility"] = (old_k * cluster["utility"] + new_k * config["utility_initial"]) / (old_k + new_k)
            else:
                cluster["utility"] = config["utility_initial"]
            cluster["content"] = deepcopy(content)
            cluster["content_version"] += 1
            cluster["review_count"] = 0
            cluster["vector"] = self.embed(roles.client, index_text(cluster["type"], content))
        cluster["aggregate_count"] += new_k
        cluster["source_ids"].extend(pending)
        self.data["pending"].pop(identifier, None)

    def flush(self, roles, config, seed, purpose):
        changed = bool(self.data["pending"] or self.data["pending_guide"])
        for identifier in sorted(list(self.data["pending"])):
            self._aggregate(identifier, roles, config, seed, purpose)
        ids = self.data["pending_guide"]
        if ids:
            result = roles.consolidate("selection", self.data["guide"], [self.data["sources"][i] for i in ids],
                                       seed_for(seed, "guide", digest(ids)), purpose + "/guide")
            validate(result["content"], CONTENTS["selection"])
            if roles.client.tokens(dumps(result["content"])) > config["guide_tokens"]:
                raise ValueError("Full selection guide exceeds its configured budget")
            if result["content"] != self.data["guide"]:
                if self.data["guide"] is not None:
                    self.data["guide_history"].append({"version": self.data["guide_version"], "content": self.data["guide"]})
                self.data["guide"] = result["content"]
                self.data["guide_version"] += 1
            self.data["guide_sources"].extend(ids)
            self.data["pending_guide"] = []
        return changed
