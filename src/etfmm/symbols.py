"""QMT 证券代码工具。"""

from __future__ import annotations


def normalize_code(code: str) -> str:
    """规范 QMT 证券代码的大小写和两端空白。"""
    return code.strip().upper()


def product_of(code: str) -> str:
    """提取期货或证券代码对应的品种代码。

    Args:
        code: 任意受支持的证券代码。

    Returns:
        代码标准化后的前两个字符。
    """
    return normalize_code(code)[:2]


def is_futures_code(code: str) -> bool:
    """判断证券代码是否为期货代码。

    Args:
        code: 待判断的证券代码。

    Returns:
        期货代码返回 ``True``，否则返回 ``False``。
    """
    value = normalize_code(code)
    return value.endswith((".SF", ".ZF", ".DF", ".IF", ".INE", ".GF"))
