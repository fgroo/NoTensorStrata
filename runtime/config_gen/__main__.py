"""CLI entry point for ``python3 -m runtime.config_gen``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from runtime.config_gen.generator import (
    format_doctor_report,
    generate_config,
    serialize_config,
)


def _load_user_config(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"user config must be a JSON object: {path}")
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python3 -m runtime.config_gen",
        description="Generate deterministic canonical Strata configuration JSON.",
    )
    ap.add_argument("--family", required=True, help="Model family (e.g. qwen4)")
    ap.add_argument("--os", dest="os_name", required=True, help="Target OS (e.g. linux, windows)")
    ap.add_argument("--arch", required=True, help="Target GPU arch (e.g. gfx1030)")
    ap.add_argument("--user-config", type=Path, default=None, help="Optional saved user JSON config")
    ap.add_argument("--out", type=Path, default=None, help="Optional output file path")
    ap.add_argument("--doctor", action="store_true", help="Print winning layer per env key")
    args = ap.parse_args(argv)

    user_saved = _load_user_config(args.user_config)
    cfg = generate_config(
        family=args.family,
        hw_probe={"os": args.os_name, "arch": args.arch},
        user_saved=user_saved,
    )
    rendered = serialize_config(cfg)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")

    if args.doctor:
        sys.stdout.write(format_doctor_report(cfg))
    elif args.out is None:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
