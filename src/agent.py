"""规则 Agent（4.3）：脚本策略 + 经验库。结构上不依赖判分器（只 import memfs 与标准库）。

「规模」在本原型里是显式标注的替身：两个规则 Agent 的内置模板 repertoire
不同（大 = 六类全会，小 = 只会两类），用来模拟大小规模的能力差。
**这不是真实模型规模，任何数字不得外推为模型结论。**

执行路径：指令分类 -> 实体解析 -> 抽象动作序绑定实体 -> 在 VirtualFS 执行。
会不会做一个题型只取决于 repertoire 或经验库里有没有该题型的抽象动作序；
经验库的键是题型名、值是抽象动作序（实体被抽象成槽位），从不存任务 id。
学习（把执行成功的训练轨迹抽象进库）由 experiment 在判分器验证成功后触发，
本模块的 attempt 本身只管执行并返回轨迹，自奖励分只是自身信念、仅供监控。
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass, field

from memfs import VirtualFS, execute_ops

# 抽象动作模式：槽位 {D}/{F}/{C}... 由当前任务解析出的实体绑定。
TEMPLATE_PATTERNS: dict[str, tuple[tuple, ...]] = {
    "create_file": (("mkdir", "{D}"), ("write", "{D}/{F}", "{C}")),
    "copy_rename": (("copy", "{S}/{A}", "{D}/{B}"),),
    "append_lines": (("append", "{S}/{F}", "{L1}"), ("append", "{S}/{F}", "{L2}")),
    "move_and_edit": (("mkdir", "{D}"), ("move", "{S}/{A}", "{D}/{A}"), ("append", "{D}/{A}", "{L}")),
    "batch_create": (
        ("mkdir", "{D}"),
        ("write", "{D}/{F1}", "{C1}"),
        ("write", "{D}/{F2}", "{C2}"),
        ("write", "{D}/{F3}", "{C3}"),
    ),
    "uppercase_copy": (("copy_upper", "{S}/{A}", "{D}/{B}"),),
}

ALL_TEMPLATES = frozenset(TEMPLATE_PATTERNS)
SMALL_REPERTOIRE = frozenset({"create_file", "copy_rename"})
LARGE_REPERTOIRE = ALL_TEMPLATES
# 探索成功率（仅训练阶段，未知题型章程式试错；种子确定性，非真实模型量）
EXPLORE_P = {
    "create_file": 0.8, "copy_rename": 0.7, "append_lines": 0.4,
    "move_and_edit": 0.3, "batch_create": 0.25, "uppercase_copy": 0.2,
}


def classify_template(instruction: str) -> str | None:
    if "containing three files" in instruction:
        return "batch_create"
    if "in UPPERCASE" in instruction:
        return "uppercase_copy"
    if "Move file" in instruction:
        return "move_and_edit"
    if "append two lines" in instruction:
        return "append_lines"
    if instruction.startswith("Copy file"):
        return "copy_rename"
    if "In it, create file" in instruction:
        return "create_file"
    return None


_PATTERNS_RE = {
    "create_file": re.compile(r'Create directory (\S+)\. In it, create file (\S+) with exactly this content: "([^"]+)"'),
    "copy_rename": re.compile(r"Copy file (\S+) from directory (\S+) to file (\S+) in directory (\S+),"),
    "append_lines": re.compile(r'In directory (\S+), append two lines to file (\S+): first "([^"]+)", then "([^"]+)"'),
    "move_and_edit": re.compile(r'Create directory (\S+)\. Move file (\S+) from directory (\S+) into \S+, then append the line "([^"]+)"'),
    "batch_create": re.compile(r'Create directory (\S+) containing three files: (\S+) with content "([^"]+)", (\S+) with content "([^"]+)", (\S+) with content "([^"]+)"'),
    "uppercase_copy": re.compile(r"Read file (\S+) in directory (\S+) and create file (\S+) in directory (\S+) containing"),
}
_SLOTS = {
    "create_file": ["{D}", "{F}", "{C}"],
    "copy_rename": ["{A}", "{S}", "{B}", "{D}"],
    "append_lines": ["{S}", "{F}", "{L1}", "{L2}"],
    "move_and_edit": ["{D}", "{A}", "{S}", "{L}"],
    "batch_create": ["{D}", "{F1}", "{C1}", "{F2}", "{C2}", "{F3}", "{C3}"],
    "uppercase_copy": ["{A}", "{S}", "{B}", "{D}"],
}


def parse_entities(template: str, instruction: str) -> dict[str, str]:
    m = _PATTERNS_RE[template].search(instruction)
    if not m:
        return {}
    return dict(zip(_SLOTS[template], m.groups()))


def bind_pattern(pattern: tuple[tuple, ...], entities: dict[str, str]) -> list[tuple]:
    ops: list[tuple] = []
    for op in pattern:
        bound = [op[0]]
        for arg in op[1:]:
            v = arg
            for slot in sorted(entities, key=len, reverse=True):
                v = v.replace(slot, entities[slot])
            bound.append(v)
        ops.append(tuple(bound))
    return ops


def abstract_ops(concrete_ops: list[tuple], entities: dict[str, str]) -> tuple[tuple, ...]:
    """把具体执行轨迹里的实体值替换回槽位，得到可跨任务复用的抽象动作序。"""
    # 值长优先，避免短值先替换污染长值（实体是带池前缀的互异 token）。
    inv = sorted(entities.items(), key=lambda kv: len(kv[1]), reverse=True)
    out: list[tuple] = []
    for op in concrete_ops:
        args = [op[0]]
        for arg in op[1:]:
            v = arg
            for slot, val in inv:
                v = v.replace(val, slot)
            args.append(v)
        out.append(tuple(args))
    return tuple(out)


def _stable_seed(*parts: str) -> int:
    return int(hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:8], 16)


class ExperienceLibrary:
    """经验库：题型名 -> 抽象动作序。由设计上不存任务级键/实体（record 只收抽象序）。"""

    def __init__(self, initial: dict[str, tuple[tuple, ...]] | None = None):
        self._patterns: dict[str, tuple[tuple, ...]] = dict(initial or {})

    def has(self, template: str) -> bool:
        return template in self._patterns

    def get(self, template: str) -> tuple[tuple, ...] | None:
        return self._patterns.get(template)

    def record(self, template: str, pattern: tuple[tuple, ...]) -> None:
        if "{" not in repr(pattern):
            raise ValueError("经验库只收抽象动作序（必须含槽位），拒绝具体任务轨迹")
        self._patterns[template] = pattern

    def templates(self) -> list[str]:
        return sorted(self._patterns)

    def as_dict(self) -> dict[str, tuple[tuple, ...]]:
        return dict(self._patterns)

    def snapshot(self) -> "ExperienceLibrary":
        return ExperienceLibrary(self._patterns)


@dataclass
class AttemptResult:
    template: str | None
    executed: bool
    concrete_ops: list[tuple] = field(default_factory=list)
    entities: dict[str, str] = field(default_factory=dict)
    self_score: float = 0.0  # 自奖励：Agent 自身信念，仅监控，不参与判分


class RuleAgent:
    """脚本策略 Agent。attempt 只吃公开视图，结构上读不到判分信息。"""

    def __init__(self, label: str, repertoire, library: ExperienceLibrary | None = None):
        self.label = label
        self.repertoire = frozenset(repertoire)
        self.library = library

    def attempt(self, pub: dict, rnd: int, phase: str) -> tuple[VirtualFS, AttemptResult]:
        instruction = pub["instruction"]
        fs = VirtualFS(pub["initial_files"], pub["initial_dirs"])
        tmpl = classify_template(instruction)
        if tmpl is None:
            return fs, AttemptResult(template=None, executed=False)
        entities = parse_entities(tmpl, instruction)
        if not entities:
            return fs, AttemptResult(template=tmpl, executed=False)
        pattern = None
        if self.library is not None and self.library.has(tmpl):
            pattern = self.library.get(tmpl)
        elif tmpl in self.repertoire:
            pattern = TEMPLATE_PATTERNS[tmpl]
        if pattern is None:
            if phase != "learn":
                return fs, AttemptResult(template=tmpl, executed=False, entities=entities)
            rng = random.Random(_stable_seed(self.label, instruction, str(rnd)))
            if rng.random() >= EXPLORE_P.get(tmpl, 0.0):
                return fs, AttemptResult(template=tmpl, executed=False, entities=entities)
            pattern = TEMPLATE_PATTERNS[tmpl]  # 探索成功：章程式执行对的动作序（随后由判分门决定记不记）
        ops = bind_pattern(pattern, entities)
        execute_ops(fs, ops)
        return fs, AttemptResult(template=tmpl, executed=True, concrete_ops=ops,
                                 entities=entities, self_score=1.0)
