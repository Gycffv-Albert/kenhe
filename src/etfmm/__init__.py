"""etfmm：JoinQuant 兼容的 ETF 做市策略 MiniQMT 运行时适配层。"""

from importlib.metadata import version

# 版本号只在 pyproject.toml 的 [project].version 中维护，这里只读取安装元数据。
__version__ = version("etfmm")

__all__ = ["__version__"]
