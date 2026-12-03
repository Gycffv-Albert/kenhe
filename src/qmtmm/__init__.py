"""按标的启动的 MiniQMT 做市策略包。"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("qmtmm")
except PackageNotFoundError:  # 源码直跑（未 pip install 本包）时走这里
    __version__ = "0.3.0"
