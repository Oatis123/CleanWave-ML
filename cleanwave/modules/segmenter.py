from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from ..config import CleanWaveConfig


class Segmenter:
    def __init__(self, config: CleanWaveConfig):
        self.config = config
        self.vad = config.vad
        self.model = None
        self._get_timestamps = None

    def _load_model(self) -> None:
        if self.model is None:
            try:
                from silero_vad import load_silero_vad, get_speech_timestamps

                self.model = load_silero_vad()
                self._get_timestamps = get_speech_timestamps
            except ImportError:
                self.model, _ = torch.hub.load(
                    repo_or_dir="snakers4/silero-vad",
                    model="silero_vad",
                    trust_repo=True,
                )
                from silero_vad.utils_vad import get_speech_timestamps

                self._get_timestamps = get_speech_timestamps

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        self._get_timestamps = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def segment(self, audio_path: Path, output_dir: Path) -> list[Path]:
        self._load_model()
        output_dir.mkdir(parents=True, exist_ok=True)
        data, sr = sf.read(str(audio_path), always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)

        vad_sr = 16000
        if sr != vad_sr:
            vad_data = torchaudio.functional.resample(
                torch.from_numpy(data.astype(np.float32)), sr, vad_sr
            ).numpy()
        else:
            vad_data = data

        speech_ts = self._get_timestamps(
            vad_data,
            self.model,
            sampling_rate=vad_sr,
            threshold=self.vad.threshold,
            min_speech_duration_ms=self.vad.min_speech_duration_ms,
            max_speech_duration_s=self.vad.max_speech_duration_ms / 1000.0,
            speech_pad_ms=self.vad.speech_pad_ms,
        )

        segments: list[Path] = []
        for i, ts in enumerate(speech_ts):
            start = int(ts["start"] * sr / vad_sr)
            end = int(ts["end"] * sr / vad_sr)
            seg = data[start:end]
            seg_path = output_dir / f"seg_{i:05d}.wav"
            sf.write(str(seg_path), seg, sr)
            segments.append(seg_path)
        return segments
