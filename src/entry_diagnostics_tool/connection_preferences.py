import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

FIELDS = ("terminal", "account", "server", "USTEC", "JP225", "clock")


def preferences_path() -> Path:
    local = os.environ.get("LOCALAPPDATA")
    root = Path(local) if local else Path.home() / "AppData" / "Local"
    return root / "entry_diagnostics_tool" / "connection.json"


def load_preferences(path: Path) -> dict[str, str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict) or any(
        not isinstance(data.get(key), str) for key in FIELDS
    ):
        raise ValueError("保存済みのMT5接続設定の形式が不正です。")
    return {key: data[key] for key in FIELDS}


def save_preferences(path: Path, values: dict[str, str], clock: str) -> None:
    data = {key: values[key].strip() for key in FIELDS if key != "clock"}
    data["clock"] = clock.strip()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
