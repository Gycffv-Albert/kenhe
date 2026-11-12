"""实时盈亏监控页面的本地 HTTP 服务。"""

from __future__ import annotations

import json
import threading
import webbrowser
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from typing import Any, cast, override
from urllib.parse import urlsplit

SnapshotProvider = Callable[[], dict[str, Any]]
MessageCallback = Callable[[str], None]

_STATIC_ROUTES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/assets/dashboard.css": ("dashboard.css", "text/css; charset=utf-8"),
    "/assets/dashboard.js": ("dashboard.js", "text/javascript; charset=utf-8"),
}


class _DashboardRequestHandler(BaseHTTPRequestHandler):
    server_version = "etfmm-dashboard"
    sys_version = ""

    @property
    def dashboard_server(self) -> _DashboardHTTPServer:
        """返回提供监控快照和静态资源的 HTTP 服务。"""
        return cast(_DashboardHTTPServer, self.server)

    def do_GET(self) -> None:  # noqa: N802
        """响应监控页面静态资源和 JSON 快照请求。"""
        self._handle_request(send_body=True)

    def do_HEAD(self) -> None:  # noqa: N802
        """仅响应监控页面请求头，不返回响应正文。"""
        self._handle_request(send_body=False)

    def _handle_request(self, *, send_body: bool) -> None:
        path = urlsplit(self.path).path
        if path == "/api/snapshot":
            self._send_snapshot(send_body=send_body)
            return
        if path == "/api/health":
            self._send_json(
                HTTPStatus.OK,
                {"ok": True},
                send_body=send_body,
            )
            return
        if path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
            return
        route = _STATIC_ROUTES.get(path)
        if route is None:
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "请求的资源不存在"},
                send_body=send_body,
            )
            return
        asset_name, content_type = route
        body = self.dashboard_server.assets[asset_name]
        self._send_bytes(
            HTTPStatus.OK,
            body,
            content_type=content_type,
            send_body=send_body,
        )

    def _send_snapshot(self, *, send_body: bool) -> None:
        try:
            snapshot = self.dashboard_server.snapshot_provider()
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": f"监控快照不可用：{exc}"},
                send_body=send_body,
            )
            return
        payload = dict(snapshot)
        payload["dashboard_refresh_seconds"] = self.dashboard_server.refresh_seconds
        self._send_json(HTTPStatus.OK, payload, send_body=send_body)

    def _send_json(
        self,
        status: HTTPStatus,
        payload: dict[str, Any],
        *,
        send_body: bool,
    ) -> None:
        body = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        self._send_bytes(
            status,
            body,
            content_type="application/json; charset=utf-8",
            send_body=send_body,
        )

    def _send_bytes(
        self,
        status: HTTPStatus,
        body: bytes,
        *,
        content_type: str,
        send_body: bool,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'",
        )
        self.end_headers()
        if send_body:
            self.wfile.write(body)

    @override
    def log_message(self, format: str, *args: Any) -> None:
        return


class _DashboardHTTPServer(ThreadingHTTPServer):
    """保存监控快照提供器和静态资源的 HTTP 服务。"""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        snapshot_provider: SnapshotProvider,
        assets: dict[str, bytes],
        refresh_seconds: float,
    ):
        """初始化监控 HTTP 服务。

        Args:
            server_address: 监听地址和端口。
            snapshot_provider: 返回监控快照的回调。
            assets: 静态资源内容映射。
            refresh_seconds: 前端刷新周期。
        """
        self.snapshot_provider = snapshot_provider
        self.assets = assets
        self.refresh_seconds = float(refresh_seconds)
        super().__init__(server_address, _DashboardRequestHandler)


class PnLDashboardServer:
    """在后台守护线程中提供盈亏监控页面。"""

    def __init__(
        self,
        snapshot_provider: SnapshotProvider,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        refresh_seconds: float = 1.0,
        open_browser: bool = False,
        message_callback: MessageCallback | None = None,
    ):
        """初始化监控服务。

        Args:
            snapshot_provider: 返回监控快照的回调。
            host: 监听地址。
            port: 监听端口。
            refresh_seconds: 前端刷新周期。
            open_browser: 启动后是否自动打开浏览器。
            message_callback: 接收服务状态提示的回调。
        """
        self.snapshot_provider = snapshot_provider
        self.host = str(host)
        self.port = int(port)
        self.refresh_seconds = float(refresh_seconds)
        self.open_browser = bool(open_browser)
        self.message_callback = message_callback
        self._server: _DashboardHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._browser_timer: threading.Timer | None = None
        self._lock = threading.RLock()

    @property
    def running(self) -> bool:
        """返回监控服务是否正在运行。"""
        with self._lock:
            return self._server is not None

    @property
    def url(self) -> str:
        """返回监控页面 URL。"""
        with self._lock:
            server = self._server
        if server is None:
            host = self.host
            port = self.port
        else:
            host, port = server.server_address[:2]
        display_host = f"[{host}]" if ":" in str(host) else str(host)
        return f"http://{display_host}:{port}/"

    def start(self) -> str:
        """绑定端口并启动监控服务。

        Returns:
            监控页面 URL。
        """
        with self._lock:
            if self._server is not None:
                return self.url
            assets = {
                name: files("etfmm").joinpath("web", name).read_bytes()
                for name in {asset for asset, _ in _STATIC_ROUTES.values()}
            }
            server = _DashboardHTTPServer(
                (self.host, self.port),
                self.snapshot_provider,
                assets,
                self.refresh_seconds,
            )
            thread = threading.Thread(
                target=server.serve_forever,
                name="etfmm-dashboard",
                daemon=True,
            )
            thread.start()
            self._server = server
            self._thread = thread
        self._message(f"DASHBOARD_READY 监控面板已就绪 url={self.url}")
        if self.open_browser:
            timer = threading.Timer(0.4, self._open_browser)
            timer.daemon = True
            timer.start()
            self._browser_timer = timer
        return self.url

    def stop(self) -> None:
        """停止后台服务并释放监听端口。"""
        with self._lock:
            timer, self._browser_timer = self._browser_timer, None
            server, self._server = self._server, None
            thread, self._thread = self._thread, None
        if timer is not None:
            timer.cancel()
        if server is None:
            return
        server.shutdown()
        server.server_close()
        if thread is not None:
            thread.join(timeout=2.0)
        self._message("DASHBOARD_STOPPED 监控面板已停止")

    def _open_browser(self) -> None:
        try:
            webbrowser.open(self.url)
        except Exception as exc:
            self._message(f"DASHBOARD_BROWSER_OPEN_FAILED 无法打开浏览器 error={exc}")

    def _message(self, message: str) -> None:
        if self.message_callback is not None:
            self.message_callback(message)

    def __enter__(self) -> PnLDashboardServer:
        """启动监控服务并返回上下文对象。"""
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        """退出上下文时停止监控服务。"""
        self.stop()
