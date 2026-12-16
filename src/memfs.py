"""内存文件系统环境（4.3）：纯字典实现的虚拟 FS，任务在其中执行、判分在另一模块。

只提供文件操作原语；不碰真实磁盘。动作词汇（ag ent 可执行）固定为：
mkdir / write / append / copy / move / copy_upper（读源文件转大写写入目标）。
"""

from __future__ import annotations


class VirtualFS:
    def __init__(self, files: dict[str, str] | None = None, dirs: list[str] | None = None):
        self.files: dict[str, str] = dict(files or {})
        self.dirs: set[str] = set(dirs or [])

    def copy(self) -> "VirtualFS":
        return VirtualFS(self.files, sorted(self.dirs))

    def mkdir(self, path: str) -> None:
        self.dirs.add(path)

    def write(self, path: str, content: str) -> None:
        self.files[path] = content

    def append(self, path: str, line: str) -> None:
        cur = self.files.get(path, "")
        self.files[path] = f"{cur}\n{line}" if cur else line

    def copy_file(self, src: str, dst: str) -> None:
        self.files[dst] = self.files[src]

    def move(self, src: str, dst: str) -> None:
        self.files[dst] = self.files.pop(src)

    def copy_upper(self, src: str, dst: str) -> None:
        self.files[dst] = self.files[src].upper()

    def read(self, path: str) -> str:
        return self.files[path]

    def exists(self, path: str) -> bool:
        return path in self.files

    def snapshot(self) -> dict:
        return {"files": dict(self.files), "dirs": sorted(self.dirs)}


def execute_ops(fs: VirtualFS, ops: list[tuple]) -> VirtualFS:
    """按动作序在副本上执行（不改入参结构由调用方负责深拷贝语义）。"""
    for op in ops:
        kind = op[0]
        if kind == "mkdir":
            fs.mkdir(op[1])
        elif kind == "write":
            fs.write(op[1], op[2])
        elif kind == "append":
            fs.append(op[1], op[2])
        elif kind == "copy":
            fs.copy_file(op[1], op[2])
        elif kind == "move":
            fs.move(op[1], op[2])
        elif kind == "copy_upper":
            fs.copy_upper(op[1], op[2])
        else:
            raise ValueError(f"未知动作 {kind}")
    return fs
