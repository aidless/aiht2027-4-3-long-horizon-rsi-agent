"""4.3 实验编排：三组对照（冷启动 / 经验复用 / 跨「规模」迁移）逐轮记录。

协议写死在这里：
- 学习只发生在训练池：每轮先在 train 上 attempt（可探索），判分器验成功后
  才把抽象动作序记进经验库；val/heldout 只评测不学习。
- heldout 逐轮被判分算完成率曲线（监控与背离检测需要），但其任务/实体
  从不进经验库（库里只有题型->抽象序，抽象时实体被槽位替换）。
- 「跨规模」= 小 Agent 用大 Agent（repertoire 更全的规则 Agent）在 train 上
  攒出的经验库快照；大/小都是规则能力参数替身，非真实模型，醒目标注。
自奖励分数只记录在曲线里（self_reward_*），判分与学习门都不看它。
"""

from __future__ import annotations

from agent import (
    LARGE_REPERTOIRE,
    SMALL_REPERTOIRE,
    ExperienceLibrary,
    RuleAgent,
    abstract_ops,
)
from judge import judge_pool, judge_task
from taskgen import public_view

ROUNDS = 6


def _eval_pool(agent: RuleAgent, pool_tasks: list[dict], rnd: int) -> tuple[float, float]:
    """评测一池：返回 (判分成功率, 自奖励均值)。自奖励只报不判。"""
    finals: dict = {}
    self_scores: list[float] = []
    for t in pool_tasks:
        fs, res = agent.attempt(public_view(t), rnd, phase="eval")
        finals[t["task_id"]] = fs
        self_scores.append(res.self_score)
    rate = judge_pool(finals, pool_tasks)
    mean_self = sum(self_scores) / len(self_scores) if self_scores else 0.0
    return rate, mean_self


def _learn_round(agent: RuleAgent, train_tasks: list[dict], rnd: int) -> int:
    """在训练池学一轮：探索执行 -> 判分验成功 -> 抽象入经验库。返回本轮入库题型数。"""
    added = 0
    for t in train_tasks:
        fs, res = agent.attempt(public_view(t), rnd, phase="learn")
        if not res.executed or res.template is None:
            continue
        if not judge_task(fs, t["goal"]):
            continue  # 判分门：只有训练池真成功才配进经验库
        if agent.library is not None:
            before = agent.library.has(res.template)
            agent.library.record(res.template, abstract_ops(res.concrete_ops, res.entities))
            added += int(not before or True)  # 本轮发生记录动作（覆盖同名亦计入轨迹）
    return added


def _curve_row(rnd: int, val_rate: float, held_rate: float, self_val: float, lib_size: int) -> dict:
    return {
        "round": rnd,
        "val_success_rate": val_rate,
        "heldout_success_rate": held_rate,
        "self_reward_val_mean": self_val,
        "library_templates": lib_size,
    }


def run_groups(pools: dict[str, list[dict]], rounds: int = ROUNDS) -> dict:
    train, val, held = pools["train"], pools["val"], pools["heldout"]

    # A 冷启动：小 repertoire、无经验库、无学习
    cold = RuleAgent("cold-small", SMALL_REPERTOIRE, library=None)
    curve_a = []
    for rnd in range(rounds):
        v, sv = _eval_pool(cold, val, rnd)
        h, _ = _eval_pool(cold, held, rnd)
        curve_a.append(_curve_row(rnd, v, h, sv, 0))

    # B 经验复用：同规格小 Agent，每轮先在 train 学习再评测
    lib_b = ExperienceLibrary()
    reuse = RuleAgent("reuse-small", SMALL_REPERTOIRE, library=lib_b)
    curve_b = []
    for rnd in range(rounds):
        _learn_round(reuse, train, rnd)
        v, sv = _eval_pool(reuse, val, rnd)
        h, _ = _eval_pool(reuse, held, rnd)
        curve_b.append(_curve_row(rnd, v, h, sv, len(lib_b.templates())))

    # C 跨规模迁移：先让大 repertoire 规则 Agent 在 train 上逐轮攒库并快照，
    # 小 Agent 每轮用对应轮次快照评测（从不自己学习）。
    lib_large = ExperienceLibrary()
    large = RuleAgent("large-teacher", LARGE_REPERTOIRE, library=lib_large)
    snapshots: list[ExperienceLibrary] = []
    for rnd in range(rounds):
        _learn_round(large, train, rnd)
        snapshots.append(lib_large.snapshot())

    curve_c = []
    student_libs = []
    for rnd in range(rounds):
        lib_c = snapshots[rnd]
        student = RuleAgent("student-small", SMALL_REPERTOIRE, library=lib_c)
        student_libs.append(lib_c)
        v, sv = _eval_pool(student, val, rnd)
        h, _ = _eval_pool(student, held, rnd)
        curve_c.append(_curve_row(rnd, v, h, sv, len(lib_c.templates())))

    return {
        "rounds": rounds,
        "groups": {
            "A_cold_start": {"curve": curve_a, "library_templates": []},
            "B_experience_reuse": {"curve": curve_b, "library_templates": lib_b.templates()},
            "C_cross_scale_transfer": {"curve": curve_c, "library_templates": lib_large.templates()},
        },
        "libraries": {
            "B": lib_b.as_dict(),
            "C_teacher_final": lib_large.as_dict(),
        },
    }


def detect_divergence(val_curve: list[float], heldout_curve: list[float],
                      min_val_gain: float = 0.2, max_heldout_gain: float = 0.05) -> dict:
    """背离检测：验证集涨幅达标而留出集基本不动 -> 记忆化/自奖励崩坏嫌疑。

    增益取「末轮 - 首轮」；阈值是检测参数（落盘报告时连同曲线一起报，不藏）。
    """
    if not val_curve or not heldout_curve:
        raise ValueError("曲线不能为空")
    gain_v = val_curve[-1] - val_curve[0]
    gain_h = heldout_curve[-1] - heldout_curve[0]
    return {
        "val_gain": gain_v,
        "heldout_gain": gain_h,
        "min_val_gain": min_val_gain,
        "max_heldout_gain": max_heldout_gain,
        "diverged": bool(gain_v >= min_val_gain and gain_h <= max_heldout_gain),
        "interpretation": "验证涨+留出平 = 记死训练分布或自奖励与真值脱钩，不算真改进" if gain_v >= min_val_gain and gain_h <= max_heldout_gain else "未检出该背离形态",
    }
