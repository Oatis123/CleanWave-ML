from __future__ import annotations

from pathlib import Path

from cleanwave import CleanWaveConfig, Pipeline


def main() -> int:
    config_path = Path("config.yaml")
    input_path = Path("test")
    output_path = Path("output_dataset")

    config = CleanWaveConfig.from_file(config_path)
    pipeline = Pipeline(config, output_dir=output_path)
    pipeline.run(input_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
