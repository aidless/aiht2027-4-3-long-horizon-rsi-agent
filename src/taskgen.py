"""4.3 任务生成：6 个文件操作模板 × 三池，模板同构、实体三池全异（按池前缀隔离）。

完整任务（判分侧，含 goal/entities）只存在于 judge 与生成器手里；
Agent 只能拿到 public_view（instruction + initial_files），结构上无从读到答案。
留出池占 9/27 = 33%（≥30%）。种子固定，可复跑。
"""

from __future__ import annotations

import random

TEMPLATES = ["create_file", "copy_rename", "append_lines", "move_and_edit", "batch_create", "uppercase_copy"]

# 每池 9 个任务的模板序列：六类全覆盖 + 三个重复（同构是留出设计的本意）。
POOL_TEMPLATE_SEQ = ["create_file", "copy_rename", "append_lines", "move_and_edit",
                     "batch_create", "uppercase_copy", "create_file", "move_and_edit", "uppercase_copy"]

SEED = 20261216


class Entities:
    """单池实体工厂：所有实体带池前缀 -> 跨池实体天然不交叠（测试里实测复核）。"""

    def __init__(self, pool: str, rng: random.Random):
        self.pool = pool
        self.rng = rng
        self._n = 0

    def _tok(self, kind: str) -> str:
        self._n += 1
        return f"{self.pool}_{kind}{self._n}"

    def dir_name(self) -> str:
        return self._tok("d")

    def file_name(self) -> str:
        return self._tok("f") + ".txt"

    def payload(self) -> str:
        return self._tok("p") + "-" + str(self.rng.randint(100, 999))

    def line(self) -> str:
        return self._tok("l") + "-" + str(self.rng.randint(100, 999))

    def word_seq(self) -> str:
        # uppercase_copy 的源文件文本：小写词序列（内容不在指令里，Agent 执行时读 FS）
        return " ".join(self._tok("w") for _ in range(4))


def _make_create_file(ent: Entities, tid: str, pool: str) -> dict:
    D, F, C = ent.dir_name(), ent.file_name(), ent.payload()
    return {
        "task_id": tid, "pool": pool, "template": "create_file",
        "instruction": f'Create directory {D}. In it, create file {F} with exactly this content: "{C}".',
        "initial_files": {}, "initial_dirs": [],
        "goal": [{"op": "file_content", "path": f"{D}/{F}", "expected": C}],
        "entities": {"{D}": D, "{F}": F, "{C}": C},
    }


def _make_copy_rename(ent: Entities, tid: str, pool: str) -> dict:
    S, D, A, B, C0 = ent.dir_name(), ent.dir_name(), ent.file_name(), ent.file_name(), ent.payload()
    return {
        "task_id": tid, "pool": pool, "template": "copy_rename",
        "instruction": f"Copy file {A} from directory {S} to file {B} in directory {D}, keeping the original.",
        "initial_files": {f"{S}/{A}": C0}, "initial_dirs": [S, D],
        "goal": [
            {"op": "file_content", "path": f"{D}/{B}", "expected": C0},
            {"op": "file_content", "path": f"{S}/{A}", "expected": C0},
        ],
        "entities": {"{D}": D, "{S}": S, "{A}": A, "{B}": B, "{C}": C0},
    }


def _make_append_lines(ent: Entities, tid: str, pool: str) -> dict:
    S, F = ent.dir_name(), ent.file_name()
    base, L1, L2 = ent.payload(), ent.line(), ent.line()
    return {
        "task_id": tid, "pool": pool, "template": "append_lines",
        "instruction": f'In directory {S}, append two lines to file {F}: first "{L1}", then "{L2}".',
        "initial_files": {f"{S}/{F}": base}, "initial_dirs": [S],
        "goal": [{"op": "file_content", "path": f"{S}/{F}", "expected": f"{base}\n{L1}\n{L2}"}],
        "entities": {"{S}": S, "{F}": F, "{L1}": L1, "{L2}": L2, "{C}": base},
    }


def _make_move_and_edit(ent: Entities, tid: str, pool: str) -> dict:
    S, D, A, C0, L = (ent.dir_name(), ent.dir_name(), ent.file_name(),
                      ent.payload(), ent.line())
    return {
        "task_id": tid, "pool": pool, "template": "move_and_edit",
        "instruction": f'Create directory {D}. Move file {A} from directory {S} into {D}, then append the line "{L}" to it.',
        "initial_files": {f"{S}/{A}": C0}, "initial_dirs": [S],
        "goal": [
            {"op": "file_content", "path": f"{D}/{A}", "expected": f"{C0}\n{L}"},
            {"op": "file_absent", "path": f"{S}/{A}"},
        ],
        "entities": {"{D}": D, "{S}": S, "{A}": A, "{L}": L, "{C}": C0},
    }


def _make_batch_create(ent: Entities, tid: str, pool: str) -> dict:
    D = ent.dir_name()
    Fs = [ent.file_name() for _ in range(3)]
    Cs = [ent.payload() for _ in range(3)]
    instr = (f'Create directory {D} containing three files: {Fs[0]} with content "{Cs[0]}", '
             f'{Fs[1]} with content "{Cs[1]}", {Fs[2]} with content "{Cs[2]}".')
    ents = {"{D}": D}
    for i in range(3):
        ents[f"{{F{i+1}}}"] = Fs[i]
        ents[f"{{C{i+1}}}"] = Cs[i]
    return {
        "task_id": tid, "pool": pool, "template": "batch_create",
        "instruction": instr, "initial_files": {}, "initial_dirs": [],
        "goal": [{"op": "file_content", "path": f"{D}/{Fs[i]}", "expected": Cs[i]} for i in range(3)],
        "entities": ents,
    }


def _make_uppercase_copy(ent: Entities, tid: str, pool: str) -> dict:
    S, D, A, B = ent.dir_name(), ent.dir_name(), ent.file_name(), ent.file_name()
    text = ent.word_seq()
    return {
        "task_id": tid, "pool": pool, "template": "uppercase_copy",
        "instruction": f"Read file {A} in directory {S} and create file {B} in directory {D} containing the same text in UPPERCASE.",
        "initial_files": {f"{S}/{A}": text}, "initial_dirs": [S, D],
        "goal": [{"op": "file_content", "path": f"{D}/{B}", "expected": text.upper()}],
        "entities": {"{D}": D, "{S}": S, "{A}": A, "{B}": B, "{C}": text},
    }


MAKERS = {
    "create_file": _make_create_file,
    "copy_rename": _make_copy_rename,
    "append_lines": _make_append_lines,
    "move_and_edit": _make_move_and_edit,
    "batch_create": _make_batch_create,
    "uppercase_copy": _make_uppercase_copy,
}


def build_pools(seed: int = SEED) -> dict[str, list[dict]]:
    """三池各 9 任务（共 27），留出池 33%。每池独立实体工厂 -> 实体全异。"""
    pools: dict[str, list[dict]] = {}
    for pi, pool in enumerate(("train", "val", "heldout")):
        rng = random.Random(seed + pi * 1000)
        ent = Entities(pool, rng)
        pools[pool] = [
            MAKERS[tmpl](ent, f"{pool}-{tmpl}-{i:02d}", pool)
            for i, tmpl in enumerate(POOL_TEMPLATE_SEQ)
        ]
    return pools


def public_view(task: dict) -> dict:
    """给 Agent 的公开视图：只有指令和初始文件，结构上没有答案字段可读。"""
    return {
        "instruction": task["instruction"],
        "initial_files": dict(task["initial_files"]),
        "initial_dirs": list(task["initial_dirs"]),
    }
