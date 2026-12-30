#!/usr/bin/env python
"""阶段三十二修订 01（P32-FIX）重算入口：生成 comparison_p32fix.{md,json}（原 comparison.{md,json} 不动）。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.joint import p32fix  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    built = p32fix.build_p32fix(args.root)
    out = args.root / p32fix.OUT_FIX_DIR
    (out / p32fix.FIX_MD).write_text(built["markdown"], encoding="utf-8", newline="\n")
    (out / p32fix.FIX_JSON).write_text(__import__("json").dumps(built["data"], ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(out / p32fix.FIX_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
