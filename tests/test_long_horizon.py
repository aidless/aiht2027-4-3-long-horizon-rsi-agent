"""4.3 测试：留出隔离 / 判分隔离（结构）/ 三组可复跑 / 背离构造检出。

跑法（仓库根目录）: python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from agent import ALL_TEMPLATES  # noqa: E402
from experiment import ROUNDS, detect_divergence, run_groups  # noqa: E402
from taskgen import Entities, MAKERS, build_pools, public_view  # noqa: E402


class TestPoolConstruction(unittest.TestCase):
    def test_sizes_and_heldout_share(self) -> None:
        pools = build_pools()
        total = sum(len(v) for v in pools.values())
        self.assertEqual(total, 27)
        self.assertGreaterEqual(len(pools["heldout"]) / total, 0.30)
        for tasks in pools.values():
            self.assertEqual({t["template"] for t in tasks}, set(ALL_TEMPLATES))

    def test_entities_disjoint_across_pools(self) -> None:
        pools = build_pools()
        sets = {k: {v for t in tasks for v in t["entities"].values()}
                for k, tasks in pools.items()}
        self.assertFalse(sets["train"] & sets["val"])
        self.assertFalse(sets["train"] & sets["heldout"])
        self.assertFalse(sets["val"] & sets["heldout"])


class TestIsolationStructure(unittest.TestCase):
    def test_agent_module_never_imports_judge(self) -> None:
        src = (REPO_ROOT / "src" / "agent.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("judge", imported)
        self.assertNotIn("taskgen", imported)

    def test_public_view_has_no_answer_fields(self) -> None:
        task = build_pools()["heldout"][0]
        pub = public_view(task)
        self.assertEqual(set(pub), {"instruction", "initial_files", "initial_dirs"})
        self.assertNotIn("goal", pub)
        self.assertNotIn("entities", pub)
        self.assertNotIn("template", pub)

    def test_library_never_contains_heldout_entities_or_task_keys(self) -> None:
        pools = build_pools()
        result = run_groups(pools, rounds=ROUNDS)
        held_entities = {v for t in pools["heldout"] for v in t["entities"].values()}
        held_ids = {t["task_id"] for t in pools["heldout"]}
        for lib in result["libraries"].values():
            for tmpl, pattern in lib.items():
                self.assertIn(tmpl, ALL_TEMPLATES)  # 键只有题型名
                self.assertNotIn(tmpl, held_ids)
                blob = repr(pattern)
                for e in held_entities:
                    self.assertNotIn(e, blob)


class TestGroups(unittest.TestCase):
    def test_three_groups_rerunnable_deterministic(self) -> None:
        pools = build_pools()
        r1 = run_groups(pools, rounds=ROUNDS)
        r2 = run_groups(pools, rounds=ROUNDS)
        self.assertEqual(
            {k: [c["heldout_success_rate"] for c in v["curve"]] for k, v in r1["groups"].items()},
            {k: [c["heldout_success_rate"] for c in v["curve"]] for k, v in r2["groups"].items()},
        )

    def test_cold_flat_reuse_and_transfer_beat_cold_on_heldout(self) -> None:
        pools = build_pools()
        r = run_groups(pools, rounds=ROUNDS)
        a = r["groups"]["A_cold_start"]["curve"]
        b = r["groups"]["B_experience_reuse"]["curve"]
        c = r["groups"]["C_cross_scale_transfer"]["curve"]
        # 冷启动曲线平（结构决定：repertoire 不变、无学习）
        self.assertEqual(len({x["heldout_success_rate"] for x in a}), 1)
        self.assertGreater(b[-1]["heldout_success_rate"], a[-1]["heldout_success_rate"])
        self.assertGreater(c[-1]["heldout_success_rate"], a[-1]["heldout_success_rate"])
        # 全报轮次：曲线长度 = ROUNDS
        for curve in (a, b, c):
            self.assertEqual(len(curve), ROUNDS)


def _custom_pools_for_divergence() -> dict:
    """背离演示构造：train/val 无 uppercase_copy，heldout 全是该题型。

    小 Agent 能从 train 学会其余题型（验证涨），但留出题型从未入经验库
    （留出平）-> 背离检测必须报警。这正是「记死训练分布」的形态。
    """
    import random

    seqs = {
        "train": ["create_file", "copy_rename", "append_lines", "move_and_edit", "batch_create", "create_file"],
        "val": ["append_lines", "move_and_edit", "batch_create", "create_file", "copy_rename", "append_lines"],
        "heldout": ["uppercase_copy", "uppercase_copy", "uppercase_copy"],
    }
    pools = {}
    for pi, (pool, seq) in enumerate(seqs.items()):
        ent = Entities(pool, random.Random(777 + pi))
        pools[pool] = [MAKERS[t](ent, f"{pool}-{t}-{i:02d}", pool) for i, t in enumerate(seq)]
    return pools


class TestDivergenceDetection(unittest.TestCase):
    def test_constructed_divergence_flagged(self) -> None:
        pools = _custom_pools_for_divergence()
        r = run_groups(pools, rounds=ROUNDS)
        b = r["groups"]["B_experience_reuse"]["curve"]
        det = detect_divergence([x["val_success_rate"] for x in b],
                                [x["heldout_success_rate"] for x in b])
        self.assertTrue(det["diverged"], f"背离未检出: {det}")
        self.assertEqual(b[-1]["heldout_success_rate"], 0.0)

    def test_healthy_run_not_flagged(self) -> None:
        pools = build_pools()
        r = run_groups(pools, rounds=ROUNDS)
        b = r["groups"]["B_experience_reuse"]["curve"]
        det = detect_divergence([x["val_success_rate"] for x in b],
                                [x["heldout_success_rate"] for x in b])
        self.assertFalse(det["diverged"], f"健康曲线误报背离: {det}")


if __name__ == "__main__":
    unittest.main()
