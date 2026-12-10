import json
import os
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def write_text(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(content, encoding="utf-8")
    try:
        for retry in range(9):
            try:
                os.replace(temp, path)
                return
            except PermissionError:
                # On Windows a short-lived read handle can exclude rename.
                if retry == 8:
                    raise
                time.sleep(0.008 * (retry+1))
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, obj):
    write_text(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default
