"""PnL dashboard HTTP server tests."""

from __future__ import annotations

import json
from urllib.request import urlopen

from etfmm.dashboard import PnLDashboardServer


def _snapshot() -> dict[str, object]:
    return {
        "status": "running",
        "pnl": {"day": 128.5, "total": 321.0},
        "account": {"equity": 100_321.0},
    }


def test_dashboard_serves_page_assets_and_snapshot() -> None:
    """Serve the HTML page, static assets, and JSON snapshot."""
    server = PnLDashboardServer(_snapshot, host="127.0.0.1", port=0)
    server.start()
    try:
        with urlopen(f"{server.url}api/snapshot", timeout=3) as response:
            payload = json.loads(response.read().decode("utf-8"))
        with urlopen(server.url, timeout=3) as response:
            html = response.read().decode("utf-8")
        with urlopen(f"{server.url}assets/dashboard.js", timeout=3) as response:
            script = response.read().decode("utf-8")
    finally:
        server.stop()

    assert payload["status"] == "running"
    assert payload["dashboard_refresh_seconds"] == 1.0
    assert "PnL 监控台" in html
    assert "poll" in script


def test_dashboard_stop_releases_server() -> None:
    """Stop the dashboard cleanly and release its listener."""
    server = PnLDashboardServer(_snapshot, host="127.0.0.1", port=0)
    server.start()
    url = server.url

    server.stop()

    assert url.startswith("http://127.0.0.1:")
    assert not server.running
