"""定位随 wheel 安装的参数和交易日志的工作目录。"""

from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent
PROFILE_DIR = _PACKAGE / "profiles"
# 可编辑安装沿用项目目录。独立 wheel 将本机配置和日志放在启动目录。
PROJECT_ROOT = (
    _PACKAGE.parents[1]
    if _PACKAGE.parent.name == "src" and (_PACKAGE.parents[1] / "pyproject.toml").is_file()
    else Path.cwd()
)
