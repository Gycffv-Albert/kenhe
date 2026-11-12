"""Runtime configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = PROJECT_ROOT / "src" / "159981_聚宽Tick做市策略.py"
DEFAULT_NO_HEDGE_SOURCE = PROJECT_ROOT / "src" / "159981_nohedge_qmt.py"
DEFAULT_PCF = PROJECT_ROOT / "data" / "159981_pcf.csv"
DEFAULT_METADATA = PROJECT_ROOT / "data" / "159981_contract_metadata.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "runtime_output"


@dataclass
class RuntimeConfig:
    strategy_path: Path = DEFAULT_SOURCE
    pcf_path: Path = DEFAULT_PCF
    metadata_path: Path = DEFAULT_METADATA
    output_dir: Path = DEFAULT_OUTPUT
    starting_cash: float = 10_000_000.0
    execution_mode: str = "queue"
    qmt_path: str = ""
    stock_account_id: str = ""
    futures_account_id: str = ""
    qmt_ip: str = "127.0.0.1"
    qmt_port: int = 58610
    log_enabled: bool = True
    feed_stall_seconds: float = 5.0
    feed_stall_cancel_retry_seconds: float = 1.0
    require_pcf: bool = True
    require_metadata: bool = True

    def validate(self) -> None:
        if self.execution_mode not in ("touch", "immediate", "queue"):
            raise ValueError("execution_mode must be touch, immediate, or queue")
        if self.starting_cash <= 0:
            raise ValueError("starting_cash must be positive")
        required = [(self.strategy_path, "strategy")]
        if self.require_pcf:
            required.append((self.pcf_path, "pcf"))
        if self.require_metadata:
            required.append((self.metadata_path, "metadata"))
        for path, label in required:
            if not Path(path).is_file():
                raise FileNotFoundError(f"{label} file not found: {path}")
