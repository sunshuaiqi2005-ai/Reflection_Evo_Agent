from copy import deepcopy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

from experience_agent.cli import prepare_run, save_manifest, validate_config
from experience_agent.experiment import Experiment, metrics
from experience_agent.io import digest, dumps, read_json
from experience_agent.memory import Memory
from experience_agent.protocol import CONTENTS, SUMMARY, validate
from experience_agent.roles import Roles, empty_summary, evidence_packet
from experience_agent.sampling import group_values, weighted_sample

PROJECT = Path(__file__).resolve().parents[1]


def content(kind="environment", suffix=""):
    values = {
        "environment": {"state": "advance operation", "rule": "go advances toward target" + suffix,
                        "usage_advice": "continue until feedback confirms the goal", "exceptions": []},
        "error": {"state": "goal unfinished", "error": "stopping before target", "correction": "continue from the current position" + suffix,
                  "observed_effect": "later feedback confirms success", "exceptions": []},
        "planner": {"goal_pattern": "reach target", "conditions": [], "strategy": "advance until done" + suffix,
                    "workflow": ["advance", "confirm goal"], "exceptions": []},
        "selection": {"state": "target task", "possible_problem": "premature stop",
                      "selection_advice": ["choose continuation guidance" + suffix], "avoid": []},
    }
    return deepcopy(values[kind])


class FakeClient:
    """Synthetic task model. These tests are protocol checks, never benchmark scores."""
    def __init__(self):
        self.calls = []
        self.fail_once = None
        self.evaluation_score = 1.

    def tokens(self, text):
        return len(text) // 4 + 1

    def message_tokens(self, messages):
        return sum(self.tokens(m["content"]) + 10 for m in messages) + 64

    def embed(self, texts):
        return np.array([[0., 1., 0.] if "orthogonal" in t else [1., 0., 0.] for t in texts])

    def chat(self, role, messages, schema, seed, purpose):
        payload = json.loads(messages[1]["content"])
        self.calls.append({"role": role, "payload": deepcopy(payload), "purpose": purpose,
                           "messages": deepcopy(messages), "schema": deepcopy(schema)})
        if self.fail_once and self.fail_once in purpose:
            self.fail_once = None
            raise RuntimeError("simulated process interruption")
        if role == "selector":
            cat = payload["catalogue"]
            result = {"planner": [c["id"] for c in cat["planner"][:5]],
                      "error": [c["id"] for c in cat["error"][:5]],
                      "environment": [c["id"] for c in cat["environment"][:5]], "reason": "matching target task"}
        elif role == "planner":
            result = {"name": str(payload["branch_index"]), "strategy": "advance", "steps": ["reach target"]}
        elif role == "actor":
            result = {"action": "go to target"}
        elif role == "compressor":
            last = payload["raw_steps"][-1]
            result = empty_summary()
            result["current_state"] = [{"text": f"progress {last['step']}", "steps": [last["step"]]}]
            if last["won"]:
                result["confirmed_progress"] = [{"text": "goal confirmed", "steps": [last["step"]]}]
            else:
                result["remaining_goals"] = ["finish advancing"]
            result["failed_attempts"] = [{"text": "rejected action", "steps": [s["step"]]}
                                         for s in payload["raw_steps"] if s["invalid"]][:6]
        elif role == "reflector":
            last = payload["completed_steps"]
            result = {"diagnosis": "goal not yet reached", "guidance": ["keep current progress"],
                      "evidence_steps": [last], "revised_plan": {"name": "continue", "strategy": "advance", "steps": ["finish from current state"]}}
        elif role == "evaluator":
            result = {"reviews": [{"score": self.evaluation_score, "reason": "synthetic cluster-level effectiveness"}
                                  for _ in payload["provided_experiences"]]}
        elif role == "writer":
            branches = payload["successful_branches"]
            first = branches[0]
            refs = [{"branch_id": first["id"], "steps": [s["step"] for s in first["evidence"]]}]
            result = {"environment": [{"content": content(), "tool_key": "go", "evidence": refs}],
                      "planner": [], "error": [],
                      "selection": [{"content": content("selection"), "evidence": refs}]}
            success = [b for b in branches if b["won"]]
            if success:
                result["planner"] = [{"content": content("planner"), "evidence": [
                    {"branch_id": b["id"], "steps": [s["step"] for s in b["evidence"]]} for b in success]}]
            if first["won"] and first["reflections"]:
                result["error"] = [{"content": content("error"), "evidence": refs}]
        elif role == "manager":
            if payload["operation"] == "assign":
                result = {"cluster_id": payload["candidates"][0]["id"], "reason": "same flow/state"}
            else:
                fresh = payload["new_sources"][-1]["content"]
                old = payload["old_content"]
                result = {"content": fresh, "change_kind": "unchanged" if old == fresh else "compatible", "reason": "synthetic merge"}
        else:
            raise AssertionError(role)
        validate(result, schema)
        return result


class FakeEnvironment:
    instances = []
    success_at = 3
    always_invalid = False
    terminal_at = None

    def __init__(self, path, seed):
        self.path, self.seed = str(path), seed
        self.position, self.resets, self.closed = 0, 0, False
        self.instances.append(self)

    def reset(self):
        self.resets += 1
        self.position = 0
        return "Visible target. Your task is to: reach target.", False

    def step(self, action):
        self.position += 1
        won = self.success_at is not None and self.position >= self.success_at
        done = won or self.position == self.terminal_at
        observation = "Nothing happens." if self.always_invalid else f"At position {self.position}; goal {'complete' if won else 'unfinished'}."
        return observation, float(won), done, won

    def close(self):
        self.closed = True


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.stdout = redirect_stdout(io.StringIO())
        self.stdout.__enter__()
        self.addCleanup(self.stdout.__exit__, None, None, None)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.config = yaml.safe_load((PROJECT / "configs/default.yaml").read_text())
        self.config["episode"].update(first_steps=2, continuation_steps=1, max_reflections=2)
        self.client = FakeClient()
        self.roles = Roles(self.client, PROJECT / "prompts", self.config)
        self.exp = Experiment(self.config, PROJECT, self.directory, self.roles, FakeEnvironment)
        FakeEnvironment.instances = []
        FakeEnvironment.success_at, FakeEnvironment.always_invalid, FakeEnvironment.terminal_at = 3, False, None

    def tasks(self, count=1):
        return [{"id": f"task-{i}", "game_path": f"private/path-{i}.json"} for i in range(count)]

    def cluster(self, memory, kind="environment", utility=.5, uses=0):
        source = {"content": content(kind), "tool_key": "go" if kind == "environment" else None}
        cluster = memory._new_cluster(kind, source, [1., 0., 0.], .5)
        cluster.update(content_version=1, aggregate_count=1, utility=utility, use_count=uses)
        return cluster

    def test_group_relative_values_match_requested_cases(self):
        def values(outcomes, steps):
            return list(group_values([{"id": str(i), "won": won, "steps": [None] * n}
                                      for i, (won, n) in enumerate(zip(outcomes, steps))]).values())
        self.assertEqual(values([False] * 3, [40, 45, 50]), [0., 0., 0.])
        self.assertEqual(values([True, True, False], [40, 40, 45]), [.5, .5, -1.])
        scores = values([True] * 3, [40, 40, 45])
        self.assertAlmostEqual(scores[2], -5 / 45)
        self.assertGreater(scores[0], 0)

    def test_sampling_is_seeded_without_replacement_and_uses_cluster_frequency(self):
        pool = [{"id": str(i), "u": .8, "n": 0 if i == 0 else 8} for i in range(5)]
        args = (pool, 3, lambda c: c["u"], lambda c: c["n"], .5, 42)
        picked, draws = weighted_sample(*args)
        self.assertEqual((picked, draws), weighted_sample(*args))
        self.assertEqual(len({c["id"] for c in picked}), 3)
        self.assertAlmostEqual(draws[0]["probabilities"]["0"] / draws[0]["probabilities"]["1"], 3.)

    def test_high_value_increases_trajectory_sampling_probability(self):
        pool = [{"id": "high", "v": 1., "n": 0}, {"id": "low", "v": -1., "n": 0}]
        _, draws = weighted_sample(pool, 1, lambda t: t["v"], lambda t: t["n"], .5, 1)
        self.assertGreater(draws[0]["probabilities"]["high"], .98)

    def test_empty_memory_starts_three_independent_worlds_then_continues_in_place(self):
        result = self.exp.solve(self.tasks()[0], Memory(), "cold", "train")
        self.assertEqual(len(FakeEnvironment.instances), 3)
        self.assertTrue(all(e.resets == 1 and e.closed for e in FakeEnvironment.instances))
        self.assertTrue(all(len(t["steps"]) == 3 and len(t["reflections"]) == 1 for t in result["episodes"]))
        self.assertTrue(all([s["budget"] for s in t["segments"]] == [2, 1] for t in result["episodes"]))
        self.assertTrue(all(t["segments"][1]["start_step"] == 3 for t in result["episodes"]))

    def test_two_continuations_have_separate_thirty_step_budget_by_default(self):
        self.config["episode"].update(first_steps=50, continuation_steps=30, max_reflections=2)
        FakeEnvironment.success_at = None
        result = self.exp.solve(self.tasks()[0], Memory(), "full-budget", "train")
        self.assertTrue(all(len(t["steps"]) == 110 for t in result["episodes"]))
        self.assertTrue(all(len(t["reflections"]) == 2 for t in result["episodes"]))
        self.assertEqual(result["trajectory_values"], {t["id"]: 0. for t in result["episodes"]})
        self.assertTrue(all(e.resets == 1 for e in FakeEnvironment.instances))

    def test_invalid_streak_triggers_bounded_reflection_without_reset(self):
        self.config["episode"].update(first_steps=50, continuation_steps=30)
        FakeEnvironment.success_at, FakeEnvironment.always_invalid = None, True
        result = self.exp.solve(self.tasks()[0], Memory(), "invalid", "train")
        self.assertTrue(all(len(t["steps"]) == 9 for t in result["episodes"]))
        self.assertTrue(all(s["reason"] == "invalid_action_streak" for t in result["episodes"] for s in t["segments"]))

    def test_actual_environment_termination_does_not_attempt_continuation(self):
        FakeEnvironment.success_at, FakeEnvironment.terminal_at = None, 2
        result = self.exp.solve(self.tasks()[0], Memory(), "terminal", "train")
        self.assertTrue(all(not t["reflections"] and t["termination"] == "environment_done" for t in result["episodes"]))

    def test_interrupted_branch_replays_exact_prefix_and_resumes(self):
        self.client.fail_once = "resume-plan1/action-2"
        with self.assertRaisesRegex(RuntimeError, "interruption"):
            self.exp.solve(self.tasks()[0], Memory(), "resume", "train")
        self.assertTrue((self.directory / "solutions/resume.progress.json").exists())
        result = self.exp.solve(self.tasks()[0], Memory(), "resume", "train")
        self.assertTrue(all(t["won"] and len(t["steps"]) == 3 for t in result["episodes"]))
        calls = len(self.client.calls)
        self.exp.solve(self.tasks()[0], Memory(), "resume", "train")
        self.assertEqual(len(self.client.calls), calls)

    def test_full_training_flushes_at_four_and_uses_full_current_guide(self):
        memory = self.exp.train(self.tasks(5))
        rounds = [read_json(self.directory / "rounds" / f"{i:03d}.json") for i in range(1, 6)]
        self.assertEqual([r["aggregation_boundary"] for r in rounds], [False, False, False, True, False])
        self.assertTrue(rounds[-1]["tail_flush"])
        self.assertEqual(memory.data["task_count"], 5)
        self.assertTrue(memory.data["guide"])
        self.assertFalse(memory.data["pending"])
        self.assertEqual(len(memory.data["clusters"]), 3)
        self.assertTrue(all("member_ids" not in c and "experience_ids" not in c for c in memory.data["clusters"].values()))
        for c in memory.data["clusters"].values():
            validate(c["content"], CONTENTS[c["type"]])
            self.assertEqual(c["aggregate_count"], 5)
        first = next(call for call in self.client.calls if call["purpose"] == "train-005/selection")
        self.assertEqual(first["payload"]["selection_guide"], rounds[3]["memory_after"]["guide"])
        calls = len(self.client.calls)
        resumed = self.exp.train(self.tasks(5))
        self.assertEqual(resumed.data, memory.data)
        self.assertEqual(len(self.client.calls), calls)

    def test_representative_trace_sampling_is_within_its_own_cluster(self):
        memory = self.exp.train(self.tasks(2))
        selection = memory.select("x Your task is to: reach target.", self.roles, self.config["memory"], 20, "manual", self.directory)
        for anchor in selection["anchors"]:
            if anchor["cluster"]:
                cid, tid = anchor["cluster"]["id"], anchor["trajectory"]["id"]
                self.assertIn(tid, memory.data["clusters"][cid]["trajectory_ids"])
                self.assertTrue(memory.data["trajectories"][tid]["won"])
                self.assertTrue(anchor["draws"])

    def test_selector_only_sees_cluster_cards_and_outputs_cluster_ids(self):
        memory = self.exp.train(self.tasks(2))
        selection = memory.select("Your task is to: reach target.", self.roles, self.config["memory"],
                                  20, "cluster-only", self.directory)
        call = next(c for c in self.client.calls if c["purpose"] == "cluster-only")
        for kind in ("planner", "error", "environment"):
            self.assertTrue(all(isinstance(i, str) for i in selection["choice"][kind]))
            self.assertEqual(call["schema"]["properties"][kind]["items"]["type"], "string")
            self.assertTrue(all("trajectories" not in card and "trajectory_ids" not in card
                                for card in call["payload"]["catalogue"][kind]))
        self.assertTrue(call["payload"]["catalogue"]["planner"])
        for card in call["payload"]["catalogue"]["planner"]:
            self.assertEqual(set(card), {"id", "goal_pattern", "conditions", "strategy"})
        old_output = deepcopy(selection["choice"])
        old_output["planner"] = [{"cluster_id": selection["choice"]["planner"][0], "trajectory_ids": []}]
        with self.assertRaises(ValueError):
            validate(old_output, call["schema"])

    def test_program_samples_all_successes_in_selected_cluster_using_value_and_frequency(self):
        memory = Memory()
        cluster = self.cluster(memory, "planner")
        tids = [f"T-{i}" for i in range(10)]
        for i, tid in enumerate([*tids, "failed", "outside"]):
            memory.data["trajectories"][tid] = {
                "id": tid, "goal": "other historical goal", "goal_vector": [0., 1., 0.],
                "won": tid != "failed", "total_steps": 3, "value": .75 if i < 2 else 0.,
                "use_count": 8 if i == 1 else 0,
                "compact_trace": {"summary": empty_summary(), "key_steps": []}}
        cluster["trajectory_ids"] = [*tids, "failed"]
        selection = memory.select("Your task is to: reach target.", self.roles, self.config["memory"],
                                  20, "program-trajectory", self.directory)
        anchor = next(a for a in selection["anchors"] if a["cluster"])
        probabilities = anchor["draws"][0]["probabilities"]
        self.assertEqual(set(probabilities), set(tids))
        self.assertAlmostEqual(sum(probabilities.values()), 1.)
        self.assertAlmostEqual(probabilities[tids[0]] / probabilities[tids[1]], 3.)
        self.assertGreater(probabilities[tids[0]], probabilities[tids[2]])
        self.assertIn(anchor["trajectory"]["id"], tids)

    def test_program_excludes_planner_clusters_without_successful_trajectories(self):
        memory = Memory()
        self.cluster(memory, "planner")
        failed_cluster = self.cluster(memory, "planner")
        failed_cluster["trajectory_ids"] = ["failed"]
        memory.data["trajectories"]["failed"] = {"id": "failed", "won": False}
        self.cluster(memory, "environment")
        selection = memory.select("Your task is to: reach target.", self.roles, self.config["memory"],
                                  20, "no-planner-success", self.directory)
        self.assertEqual(selection["catalogue"]["planner"], [])
        self.assertEqual(selection["selected"]["planner"], [])
        self.assertTrue(all(a["cluster"] is None and a["trajectory"] is None for a in selection["anchors"]))

    def test_usage_is_once_per_branch_not_per_step_or_reflection(self):
        memory = self.exp.train(self.tasks(2))
        second = read_json(self.directory / "rounds/002.json")["solution"]
        env_cluster = next(c for c in memory.data["clusters"].values() if c["type"] == "environment")
        self.assertEqual(env_cluster["use_count"], 3)
        self.assertEqual(env_cluster["review_count"], 1)
        self.assertAlmostEqual(env_cluster["utility"], .6)
        before = deepcopy(memory.data)
        memory.record_uses(second["episodes"])
        self.assertEqual(memory.data, before)
        example_ids = [t["example_id"] for t in second["episodes"] if t["example_id"]]
        for tid in example_ids:
            self.assertEqual(memory.data["trajectories"][tid]["use_count"], example_ids.count(tid))

    def test_aggregate_inheritance_uses_raw_count_and_keeps_lifetime_usage(self):
        memory = Memory()
        cluster = self.cluster(memory, utility=.8, uses=20)
        cluster["aggregate_count"] = 20
        source = {"id": "R-new", "type": "environment", "content": content(suffix=" plus observed condition"),
                  "tool_key": "go", "evidence": [], "feedback": [], "trajectory_ids": []}
        memory.data["sources"][source["id"]] = source
        memory.data["pending"][cluster["id"]] = [source["id"]]
        memory.flush(self.roles, self.config["memory"], 1, "merge")
        self.assertEqual(cluster["use_count"], 20)
        self.assertAlmostEqual(cluster["utility"], (20 * .8 + .5) / 21)
        self.assertEqual(cluster["aggregate_count"], 21)
        self.assertEqual(cluster["content_version"], 2)
        self.assertEqual(cluster["review_count"], 0)
        self.assertEqual(cluster["history"][0]["utility"], .8)

    def test_duplicate_content_only_adds_provenance_without_changing_utility(self):
        memory = Memory()
        cluster = self.cluster(memory, utility=.8, uses=20)
        memory.data["sources"]["R"] = {"id": "R", "content": deepcopy(cluster["content"])}
        memory.data["pending"][cluster["id"]] = ["R"]
        memory.flush(self.roles, self.config["memory"], 1, "duplicate")
        self.assertEqual(cluster["utility"], .8)
        self.assertEqual(cluster["content_version"], 1)
        self.assertEqual(cluster["aggregate_count"], 2)

    def test_frozen_evaluation_preserves_content_utility_and_both_usage_counters(self):
        memory = self.exp.train(self.tasks(2))
        before = dumps(memory.data)
        calls = len(self.client.calls)
        result = self.exp.evaluate([{"id": "test", "game_path": "test.json"}], memory)
        self.assertEqual(dumps(memory.data), before)
        new_calls = self.client.calls[calls:]
        self.assertFalse(any(c["role"] in {"evaluator", "writer", "manager"} for c in new_calls))
        self.assertEqual(result["metrics"]["initial"]["trajectories"], 3)
        self.assertEqual(result["metrics"]["final"]["success_rate"], 1.)
        self.assertEqual(result["metrics"]["final"]["initial_segment_success_rate"], 0.)

    def test_raw_task_paths_are_not_in_model_payloads(self):
        self.exp.train(self.tasks(2))
        for call in self.client.calls:
            self.assertNotIn("private/path", dumps(call["payload"]))

    def test_evaluator_cannot_score_new_or_unprovided_experience(self):
        memory = self.exp.train(self.tasks(2))
        solution = read_json(self.directory / "rounds/002.json")["solution"]
        review = read_json(self.directory / "rounds/002.json")["review"]["reviews"]
        review[0]["cluster_id"] = "new-or-unprovided"
        with self.assertRaisesRegex(ValueError, "provided old cluster"):
            memory.apply_reviews(review, solution["episodes"], "task", .2)

    def test_cluster_utility_combines_correct_rate_and_llm_score_once(self):
        memory = Memory()
        cluster = self.cluster(memory, utility=.6)
        traces = [{"id": f"B{i}", "won": won, "provided": [{"id": cluster["id"]}]}
                  for i, won in enumerate([True, True, False])]
        review = {"cluster_id": cluster["id"], "content_version": 1, "score": .8, "reason": "helpful overall"}
        memory.apply_reviews([review], traces, "T", .2, .5)
        self.assertAlmostEqual(cluster["utility"], .8 * .6 + .2 * (.5 * (2 / 3) + .5 * .8))
        self.assertEqual(cluster["review_count"], 1)
        record = memory.data["review_history"][-1]
        self.assertAlmostEqual(record["accuracy"], 2 / 3)
        self.assertEqual(record["score"], .8)
        self.assertEqual(record["served_branches"], ["B0", "B1", "B2"])

    def test_invalid_source_and_wrong_planner_success_are_rejected(self):
        result = self.exp.solve(self.tasks()[0], Memory(), "evidence", "train")
        candidate = {"content": content("planner"), "evidence": [{"branch_id": result["episodes"][0]["id"], "steps": [999]}]}
        with self.assertRaisesRegex(ValueError, "does not exist"):
            Memory()._source("planner", candidate, result["episodes"], "task")
        result["episodes"][0]["won"] = False
        candidate["evidence"][0]["steps"] = [1]
        with self.assertRaisesRegex(ValueError, "final-success branches"):
            Memory()._source("planner", candidate, result["episodes"], "task")

    def test_resume_fingerprint_and_task_order_are_immutable(self):
        prepare_run(PROJECT, self.directory, self.config)
        prepare_run(PROJECT, self.directory, self.config)
        changed = deepcopy(self.config)
        changed["episode"]["continuation_steps"] += 1
        with self.assertRaisesRegex(ValueError, "changed"):
            prepare_run(PROJECT, self.directory, changed)
        path = self.directory / "subset.json"
        save_manifest(path, self.tasks(1))
        with self.assertRaisesRegex(ValueError, "subset/order"):
            save_manifest(path, self.tasks(2))

    def test_schema_rejects_nan_bool_scores_extra_fields_and_v2_memory(self):
        for value in (float("nan"), True, 2.):
            with self.assertRaises(ValueError):
                validate(value, {"type": "number", "minimum": 0, "maximum": 1})
        with self.assertRaises(ValueError):
            validate({**content(), "utility": .5}, CONTENTS["environment"])
        with self.assertRaisesRegex(ValueError, "V3 memory"):
            Memory({"version": 20, "experiences": []})

    def test_config_rejects_unbounded_or_negative_budgets(self):
        self.config["episode"]["max_reflections"] = 3
        with self.assertRaises(ValueError):
            validate_config(self.config)

    def test_each_kind_really_selects_five_then_samples_three(self):
        memory = Memory()
        for _ in range(8):
            for kind in ("planner", "error", "environment"):
                cluster = self.cluster(memory, kind)
                if kind == "planner":
                    tid = "T-" + cluster["id"]
                    memory.data["trajectories"][tid] = {"id": tid, "goal": "reach target", "goal_vector": [1., 0., 0.],
                        "won": True, "total_steps": 3, "value": .1, "use_count": 0,
                        "compact_trace": {"summary": empty_summary(), "key_steps": []}}
                    cluster["trajectory_ids"] = [tid]
        picked = memory.select("Visible. Your task is to: reach target.", self.roles, self.config["memory"], 1, "five", self.directory)
        self.assertTrue(all(len(ids) == 5 for ids in picked["candidates"].values()))
        self.assertTrue(all(len(items) == 3 for items in picked["selected"].values()))
        self.assertEqual(len(picked["anchors"]), 3)
        self.assertEqual(len({a["cluster"]["id"] for a in picked["anchors"]}), 3)

    def test_same_task_success_is_available_before_failed_branches_reflect(self):
        original_chat = self.client.chat
        def chat(role, messages, schema, seed, purpose):
            value = original_chat(role, messages, schema, seed, purpose)
            if role == "actor" and "reference-plan1/" in purpose:
                return {"action": "finish immediately"}
            return value
        self.client.chat = chat
        class MixedEnvironment(FakeEnvironment):
            def step(self, action):
                if action == "finish immediately":
                    self.position = 2
                return super().step(action)
        self.exp.environment = MixedEnvironment
        result = self.exp.solve(self.tasks()[0], Memory(), "reference", "train")
        self.assertEqual(len(result["episodes"][0]["steps"]), 1)
        for call in self.client.calls:
            if call["role"] == "reflector":
                self.assertEqual(call["payload"]["successful_reference"]["id"], "reference-plan1")
                self.assertTrue(call["payload"]["successful_reference"]["same_task"])

    def test_all_initial_failures_can_reference_historical_success(self):
        self.exp.train(self.tasks(2))
        refs = [c["payload"]["successful_reference"] for c in self.client.calls
                if c["role"] == "reflector" and c["purpose"].startswith("train-002-")]
        self.assertTrue(refs)
        self.assertTrue(all(r and not r["same_task"] and r["id"].startswith("train-001-") for r in refs))

    def test_rolling_compression_never_drops_unsummarized_feedback(self):
        self.config["episode"].update(first_steps=35, max_reflections=0)
        FakeEnvironment.success_at = None
        self.exp.solve(self.tasks()[0], Memory(), "rolling", "train")
        actors = [c for c in self.client.calls if c["role"] == "actor"]
        self.assertTrue(any(c["payload"]["summary_covers_through_step"] > 0 for c in actors))
        for call in actors:
            before_step = int(call["purpose"].rsplit("-", 1)[1]) - 1
            covered = call["payload"]["summary_covers_through_step"]
            raw = {json.loads(m["content"])["step"] for m in call["messages"][2:] if m["role"] == "user"}
            self.assertTrue(set(range(covered + 1, before_step + 1)).issubset(raw))
            self.assertTrue(set(range(max(1, before_step - 3), before_step + 1)).issubset(raw))

    def test_replacement_resets_utility_instead_of_count_weighted_inheritance(self):
        memory = Memory()
        cluster = self.cluster(memory, utility=.9, uses=20)
        source = {"id": "R-replace", "content": content(suffix=" corrected"), "tool_key": "go", "evidence": [], "feedback": []}
        memory.data["sources"][source["id"]] = source
        memory.data["pending"][cluster["id"]] = [source["id"]]
        original = self.roles.consolidate
        def replace(*args, **kwargs):
            value = original(*args, **kwargs)
            value["change_kind"] = "replacement"
            return value
        self.roles.consolidate = replace
        memory.flush(self.roles, self.config["memory"], 1, "replacement")
        self.assertEqual(cluster["utility"], .5)
        self.assertEqual(cluster["use_count"], 20)

    def test_recovery_refuses_a_different_environment_transition(self):
        self.client.fail_once = "diverge-plan1/action-2"
        with self.assertRaises(RuntimeError):
            self.exp.solve(self.tasks()[0], Memory(), "diverge", "train")
        class ChangedEnvironment(FakeEnvironment):
            def step(self, action):
                observation, score, done, won = super().step(action)
                return observation + " changed", score, done, won
        self.exp.environment = ChangedEnvironment
        with self.assertRaisesRegex(ValueError, "replay diverged"):
            self.exp.solve(self.tasks()[0], Memory(), "diverge", "train")

    def test_evaluator_wire_output_has_only_score_reason_and_writer_owns_all_four_types(self):
        self.exp.train(self.tasks(2))
        calls = self.client.calls
        evaluator = next(c for c in calls if c["role"] == "evaluator")
        schema = evaluator["schema"]["properties"]["reviews"]
        self.assertEqual(set(evaluator["schema"]["properties"]), {"reviews"})
        self.assertEqual(set(schema["items"]["properties"]), {"score", "reason"})
        self.assertEqual(schema["minItems"], len(evaluator["payload"]["provided_experiences"]))
        with self.assertRaises(ValueError):
            validate({"score": .8, "reason": "ok", "uncertain": False}, schema["items"])
        writers = [c for c in calls if c["role"] == "writer"]
        self.assertTrue(writers)
        for writer in writers:
            self.assertEqual(set(writer["schema"]["properties"]), {"planner", "environment", "error", "selection"})
        second = read_json(self.directory / "rounds/002.json")
        self.assertEqual(writers[-1]["payload"]["usage_evaluation"], second["review"])
        for expected, actual in zip(evaluator["payload"]["provided_experiences"], second["review"]["reviews"]):
            self.assertEqual(actual["cluster_id"], expected["id"])
            self.assertEqual(actual["content_version"], expected["content_version"])

    def test_direct_success_writes_three_types_without_error_experience(self):
        self.config["episode"]["first_steps"] = 3
        self.exp.train(self.tasks())
        saved = read_json(self.directory / "rounds/001.json")
        self.assertEqual(saved["extracted"]["error"], [])
        self.assertTrue(saved["extracted"]["planner"])
        self.assertTrue(saved["extracted"]["environment"])
        self.assertTrue(saved["selection_experiences"])
        self.assertTrue(all(not t["reflections"] for t in saved["solution"]["episodes"]))
        schema = next(c["schema"]["properties"] for c in self.client.calls if c["role"] == "writer")
        self.assertEqual(schema["error"]["maxItems"], 0)
        self.assertTrue(all(schema[k]["minItems"] == 1 for k in ("planner", "environment", "selection")))

    def test_successful_repair_writes_four_types(self):
        self.exp.train(self.tasks())
        saved = read_json(self.directory / "rounds/001.json")
        self.assertTrue(all(saved["extracted"][kind] for kind in ("error", "environment", "planner")))
        self.assertTrue(saved["selection_experiences"])
        self.assertTrue(all(t["won"] and t["reflections"] for t in saved["solution"]["episodes"]))
        schema = next(c["schema"]["properties"] for c in self.client.calls if c["role"] == "writer")
        self.assertTrue(all(schema[k]["minItems"] == 1 for k in ("error", "planner", "environment", "selection")))

    def test_failed_repairs_write_nothing_but_still_evaluate_old_clusters(self):
        class FailSecondTask(FakeEnvironment):
            def __init__(self, path, seed):
                super().__init__(path, seed)
                self.success_at = 3 if "path-0.json" in str(path) else None
        self.exp.environment = FailSecondTask
        self.client.evaluation_score = .2
        memory = self.exp.train(self.tasks(2))
        failed = read_json(self.directory / "rounds/002.json")
        self.assertFalse(any(t["won"] for t in failed["solution"]["episodes"]))
        self.assertTrue(failed["review"]["reviews"])
        self.assertTrue(all(not group for group in failed["extracted"].values()))
        self.assertEqual(failed["selection_experiences"], [])
        self.assertFalse(any(c["role"] == "writer" and c["purpose"].startswith("round-2/") for c in self.client.calls))
        for cluster in memory.data["clusters"].values():
            self.assertEqual(cluster["aggregate_count"], 1)
            self.assertAlmostEqual(cluster["utility"], .8 * .5 + .2 * (.5 * 0 + .5 * .2))

    def test_all_experience_types_reject_failed_branch_sources(self):
        FakeEnvironment.success_at = None
        result = self.exp.solve(self.tasks()[0], Memory(), "failed-source", "train")
        for kind in ("error", "environment", "planner", "selection"):
            candidate = {"content": content(kind), "evidence": [{"branch_id": result["episodes"][0]["id"], "steps": [1]}]}
            if kind == "environment":
                candidate["tool_key"] = "go"
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "final-success branches"):
                Memory()._source(kind, candidate, result["episodes"], "task")

    def test_accuracy_uses_only_the_branches_served_by_this_cluster(self):
        memory = Memory()
        cluster = self.cluster(memory)
        traces = [{"id": "served", "won": False, "provided": [{"id": cluster["id"]}]},
                  {"id": "unserved", "won": True, "provided": []}]
        memory.apply_reviews([{"cluster_id": cluster["id"], "content_version": 1, "score": .5,
                               "reason": "cannot determine contribution"}], traces, "T", .2, .5)
        self.assertEqual(memory.data["review_history"][-1]["accuracy"], 0.)
        self.assertAlmostEqual(cluster["utility"], .45)


if __name__ == "__main__":
    unittest.main()
