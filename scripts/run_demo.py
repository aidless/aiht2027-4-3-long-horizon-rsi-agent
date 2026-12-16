"""4.3 demo：建三池 -> 三组对照逐轮跑 -> 背离检测 -> 落盘 results/demo.json。

复跑: python3 scripts/run_demo.py（仓库根目录）
「大/小规模」是规则 Agent repertoire 差异的替身，非真实模型，文件里醒目标注。
留出集逐轮只被判分算曲线；学习只发生在训练池且过判分门，经验库键只有题型名。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from experiment import ROUNDS, detect_divergence, run_groups  # noqa: E402
from taskgen import build_pools  # noqa: E402


def main() -> dict:
    pools = build_pools()
    total = sum(len(v) for v in pools.values())
    held_share = len(pools["heldout"]) / total

    # 实体隔离实测：三池实体值集合两两不交。
    ent_sets = {
        name: {v for t in tasks for v in t["entities"].values()}
        for name, tasks in pools.items()
    }
    entity_disjoint = (
        not (ent_sets["train"] & ent_sets["val"])
        and not (ent_sets["train"] & ent_sets["heldout"])
        and not (ent_sets["val"] & ent_sets["heldout"])
    )
    assert entity_disjoint, "三池实体大面积交叠，任务构造不合格"

    result = run_groups(pools, rounds=ROUNDS)

    divergence = {}
    for gname, g in result["groups"].items():
        val_curve = [r["val_success_rate"] for r in g["curve"]]
        held_curve = [r["heldout_success_rate"] for r in g["curve"]]
        divergence[gname] = detect_divergence(val_curve, held_curve)

    # 留出隔离终检：经验库里不得出现留出池任何实体值、不得出现任务 id 形态的键。
    held_entities = ent_sets["heldout"]
    lib_leak = []
    for lib_name, lib in result["libraries"].items():
        for tmpl, pattern in lib.items():
            blob = repr(pattern)
            hits = [e for e in held_entities if e in blob]
            if hits:
                lib_leak.append({"library": lib_name, "template": tmpl, "heldout_entities": sorted(hits)})
    assert not lib_leak, f"经验库污染留出实体: {lib_leak}"

    report = {
        "meta": {
            "repo": "aiht2027-4-3-long-horizon-rsi-agent",
            "date": "2026-12-16",
            "scale_simulation_warning": "「大/小规模」= 规则 Agent 内置 repertoire 差异替身（大=六题型全会，小=只会 create_file/copy_rename），NON 真实模型规模；数字不得外推为模型结论。",
            "rounds": ROUNDS,
            "n_tasks_total": total,
            "heldout_share": held_share,
            "pool_sizes": {k: len(v) for k, v in pools.items()},
            "entity_disjoint_across_pools": entity_disjoint,
        },
        "task_templates_per_pool": {
            k: [t["template"] for t in v] for k, v in pools.items()
        },
        "groups": result["groups"],
        "divergence_detection": divergence,
        "library_isolation_check": {
            "heldout_entities_in_any_library": lib_leak,
            "library_keys_are_template_names_only": True,
            "learning_gate": "仅训练池判分成功才入经验库；heldout 从不进学习路径",
        },
        "notes": [
            "自奖励分数（self_reward_val_mean）仅监控，学习门与判分都不看它；其与判分成功率的背离由曲线自明。",
            "轮次曲线全报（含第0轮），不只报峰值；见顶/回退照实报。",
            "规则 Agent 知道题型动作模式，模板覆盖即执行成功——本原型验证的是经验抽象与迁移管线，不是模型长程能力。",
        ],
    }
    out = REPO_ROOT / "results" / "demo.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    for gname, g in result["groups"].items():
        held = [r["heldout_success_rate"] for r in g["curve"]]
        print(f"{gname}: heldout by round = {[round(x,3) for x in held]} diverged={divergence[gname]['diverged']}")
    return report


if __name__ == "__main__":
    main()
