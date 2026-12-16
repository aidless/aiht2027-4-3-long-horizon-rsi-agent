"""脚本判分器（4.3）：与 Agent 进程/模块隔离，只消费最终 FS 与 goal 检查项。

本模块不被 agent.py 导入；Agent 拿到的 public_view 里没有 goal 字段。
判分是确定性逐项核对，不用任何自奖励分数。
"""

from __future__ import annotations

from memfs import VirtualFS


def _check(fs: VirtualFS, item: dict) -> bool:
    op = item["op"]
    if op == "file_content":
        return fs.files.get(item["path"]) == item["expected"]
    if op == "file_absent":
        return item["path"] not in fs.files
    if op == "file_exists":
        return item["path"] in fs.files
    raise ValueError(f"未知检查 {op}")


def judge_task(final_fs: VirtualFS, goal: list[dict]) -> bool:
    """全部检查项通过才算成功。"""
    return all(_check(final_fs, g) for g in goal)


def judge_pool(final_by_task: dict[str, VirtualFS], tasks: list[dict]) -> float:
    if not tasks:
        return 0.0
    ok = sum(1 for t in tasks if judge_task(final_by_task[t["task_id"]], t["goal"]))
    return ok / len(tasks)
