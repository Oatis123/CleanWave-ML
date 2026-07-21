from __future__ import annotations

import gc
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from ..config import CleanWaveConfig


class Isolator:
    def __init__(self, config: CleanWaveConfig):
        self.config = config
        self.iso = config.isolator
        self.model_file_dir = Path(self.iso.model_file_dir)

    def _prepare_stereo(self, audio_path: Path, work_dir: Path) -> Path:
        data, sr = sf.read(str(audio_path), always_2d=True)
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        stereo_path = work_dir / "stereo_input.wav"
        sf.write(str(stereo_path), data, sr)
        return stereo_path

    def _find_vocals(self, outputs: list[str]) -> str:
        for path in outputs:
            if "(vocals)" in Path(path).stem.lower():
                return path
        for path in outputs:
            if "vocal" in Path(path).stem.lower():
                return path
        return outputs[0]

    def isolate(self, audio_path: Path, output_path: Path) -> Path:
        from audio_separator.separator import Separator

        output_path.parent.mkdir(parents=True, exist_ok=True)
        work_dir = audio_path.parent / "sep_tmp"
        work_dir.mkdir(parents=True, exist_ok=True)

        stereo_path = self._prepare_stereo(audio_path, work_dir)

        separator = Separator(
            output_dir=str(work_dir),
            model_file_dir=str(self.model_file_dir),
            output_format=self.iso.output_format,
            sample_rate=self.config.general.process_sample_rate,
            mdx_params={
                "segment_size": self.iso.mdx_segment_size,
                "overlap": self.iso.mdx_overlap,
                "batch_size": self.iso.mdx_batch_size,
                "hop_length": self.iso.mdx_hop_length,
                "enable_denoise": self.iso.mdx_enable_denoise,
            },
        )
        separator.load_model(model_filename=self.iso.model_file)
        outputs = separator.separate(str(stereo_path))

        vocals_name = self._find_vocals(outputs)
        vocals_path = Path(vocals_name)
        if not vocals_path.is_file():
            vocals_path = work_dir / vocals_name
        if not vocals_path.is_file():
            raise FileNotFoundError(
                f"Vocals stem not found: {vocals_name!r} (looked in {work_dir})"
            )

        data, sr = sf.read(str(vocals_path), always_2d=True)
        if data.shape[1] > 1:
            left = data[:, 0]
            mid = data.mean(axis=1)
            peak_left = float(np.max(np.abs(left)) + 1e-12)
            peak_mid = float(np.max(np.abs(mid)) + 1e-12)
            data = mid if peak_mid >= 0.45 * peak_left else left
        sf.write(str(output_path), data.astype(np.float32), sr)

        del separator
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        shutil.rmtree(work_dir, ignore_errors=True)

        return output_path
