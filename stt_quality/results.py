"""Dashboard results contract: metrics.main / metrics.secondary / metrics.additional."""
from __future__ import annotations

import json
import math
import os
from typing import Any


def _finite_number(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def write_results(
    path: str,
    main_name: str,
    main_value: float,
    secondary: dict[str, Any],
    additional: dict[str, Any],
) -> None:
    payload = {
        "metrics": {
            "main": {"name": main_name, "value": round(_finite_number(main_value), 2)},
            "secondary": secondary,
            "additional": additional,
        }
    }
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def write_failed(path: str, run_id: str, error: str) -> None:
    """Emit a schema-valid zero-metric result so the dashboard marks FAILED cleanly."""
    write_results(
        path,
        "STT Quality Score (100 - macro WER)",
        0.0,
        {"failed_utterances": 0},
        {
            "status": "failed",
            "run_id": run_id,
            "error": (error or "unknown error")[:2000],
        },
    )
