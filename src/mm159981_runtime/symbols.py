"""JoinQuant and QMT security-code conversion."""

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
    value = str(code).strip().upper()
    for suffix, replacement in JQ_TO_QMT.items():
        if value.endswith(suffix):
            return value[: -len(suffix)] + replacement
    return value


def qmt_to_jq(code: str) -> str:
    value = str(code).strip().upper()
    for suffix, replacement in QMT_TO_JQ.items():
        if value.endswith(suffix):
            return value[: -len(suffix)] + replacement
    return value


def product_of(code: str) -> str:
    return str(code).strip().upper()[:2]


def is_futures_code(code: str) -> bool:
    value = str(code).strip().upper()
    return value.endswith(
        (".XSGE", ".XZCE", ".XDCE", ".CCFX", ".XINE", ".XGFEX")
    )
