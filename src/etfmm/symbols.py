"""JoinQuant 与 QMT 证券代码转换工具。"""

from __future__ import annotations

JQ_TO_QMT = {
    ".XSHE": ".SZ",
    ".XSHG": ".SH",
    ".XSGE": ".SF",
    ".XZCE": ".ZF",
    ".XDCE": ".DF",
    ".CCFX": ".IF",
    ".XINE": ".INE",
    ".XGFEX": ".GF",
}

QMT_TO_JQ = {value: key for key, value in JQ_TO_QMT.items()}


def jq_to_qmt(code: str) -> str:
    """将 JoinQuant 证券代码转换为 QMT 代码。

    Args:
        code: JoinQuant 格式的证券代码。

    Returns:
        转换后的 QMT 格式证券代码。
    """
    value = str(code).strip().upper()
    for suffix, replacement in JQ_TO_QMT.items():
        if value.endswith(suffix):
            return value[: -len(suffix)] + replacement
    return value


def qmt_to_jq(code: str) -> str:
    """将 QMT 证券代码转换为 JoinQuant 代码。

    Args:
        code: QMT 格式的证券代码。

    Returns:
        转换后的 JoinQuant 格式证券代码。
    """
    value = str(code).strip().upper()
    for suffix, replacement in QMT_TO_JQ.items():
        if value.endswith(suffix):
            return value[: -len(suffix)] + replacement
    return value


def product_of(code: str) -> str:
    """提取期货或证券代码对应的品种代码。

    Args:
        code: 任意受支持的证券代码。

    Returns:
        代码标准化后的前两个字符。
    """
    return str(code).strip().upper()[:2]


def is_futures_code(code: str) -> bool:
    """判断证券代码是否为期货代码。

    Args:
        code: 待判断的证券代码。

    Returns:
        期货代码返回 ``True``，否则返回 ``False``。
    """
    value = str(code).strip().upper()
    return value.endswith((".XSGE", ".XZCE", ".XDCE", ".CCFX", ".XINE", ".XGFEX"))
