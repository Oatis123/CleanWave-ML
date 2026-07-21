from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import CleanWaveConfig
from .pipeline import Pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cleanwave",
        description="CleanWave-ML: automated audio dataset preparation pipeline",
    )
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        type=Path,
        help="Path to an audio file or directory with audio files",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=Path("output_dataset"),
        type=Path,
        help="Path to the output dataset directory (default: output_dataset)",
    )
    parser.add_argument(
        "-c",
        "--config",
        default=Path("config.yaml"),
        type=Path,
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--tmp",
        default=None,
        type=Path,
        help="Path to the temporary directory (default: <parent>/.tmp)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.input.exists():
        print(f"[CleanWave] Input not found: {args.input}", file=sys.stderr)
        return 1

    config = CleanWaveConfig.from_file(args.config)
    pipeline = Pipeline(config, output_dir=args.output, tmp_root=args.tmp)
    pipeline.run(args.input)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
