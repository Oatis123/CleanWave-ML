from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

from .config import CleanWaveConfig
from .modules.youtube import YouTubeError, download_youtube_audio, is_youtube_url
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
        type=str,
        help=(
            "Path to an audio/video file or directory, "
            "or a YouTube / Shorts URL"
        ),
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
    raw = (args.input or "").strip()
    if not raw:
        print("[CleanWave] Input is required", file=sys.stderr)
        return 1

    input_path: Path
    yt_session: Path | None = None
    if is_youtube_url(raw):
        yt_session = Path(tempfile.gettempdir()) / "cleanwave_youtube" / uuid.uuid4().hex
        yt_session.mkdir(parents=True, exist_ok=True)
        print("[CleanWave] YouTube URL detected — downloading audio…")
        try:
            input_path = download_youtube_audio(raw, yt_session)
        except YouTubeError as exc:
            shutil.rmtree(yt_session, ignore_errors=True)
            print(f"[CleanWave] YouTube error: {exc}", file=sys.stderr)
            return 1
        print(f"[CleanWave] Downloaded: {input_path}")
    else:
        input_path = Path(raw)
        if not input_path.exists():
            print(f"[CleanWave] Input not found: {input_path}", file=sys.stderr)
            return 1

    try:
        config = CleanWaveConfig.from_file(args.config)
        pipeline = Pipeline(config, output_dir=args.output, tmp_root=args.tmp)
        pipeline.run(input_path)
    finally:
        if yt_session is not None:
            shutil.rmtree(yt_session, ignore_errors=True)
            print(f"[YouTube] temp cleaned: {yt_session.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
