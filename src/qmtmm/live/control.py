"""同一 Windows 用户下，两份部署共享的 MiniQMT 实盘控制。"""

from __future__ import annotations

import errno
import os
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from qmtmm.live.gateway import code_with_suffix


class TradeControl:
    """按账户和标的互斥，锁随进程退出自动释放。"""

    def __init__(self, account: str, code: str) -> None:
        """在本机用户目录里构造独立于部署路径的控制文件位置。"""
        key = sha256(f"{account.strip()}\0{code_with_suffix(code)}".encode()).hexdigest()
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home())
        self.directory = base / "qmtmm" / "live-control" / key
        self.panic = self.directory / "panic.flag"

    @contextmanager
    def acquire(self) -> Iterator[bool]:
        """非阻塞地取得交易锁，返回 False 表示已有进程持有锁。"""
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / "runner.lock").open("a+b") as lock:
            lock.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                yield False
                return
            yield True

    def request_panic(self) -> None:
        """发布仅由持锁进程处理的紧急请求。"""
        self.directory.mkdir(parents=True, exist_ok=True)
        self.panic.touch()
