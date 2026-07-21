from __future__ import annotations

import gc
import re
from pathlib import Path

import torch
from faster_whisper import WhisperModel

from ..config import CleanWaveConfig


class Transcriber:
    def __init__(self, config: CleanWaveConfig):
        self.config = config
        self.whisper = config.whisper
        self.device = config.resolve_device()
        self.model = None

    def _load_model(self) -> None:
        if self.model is None:
            self.model = WhisperModel(
                self.whisper.model_size,
                device=self.device,
                compute_type=self.whisper.compute_type,
            )

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def is_hallucination(self, text: str, duration: float) -> bool:
        if not text:
            return True
        words = text.split()
        if len(words) < 2:
            return True
        if duration > 0:
            rate = len(words) / duration
            if rate > 8:
                return True
        normalized = re.sub(r"\W+", " ", text.lower()).strip()
        tokens = normalized.split()
        if not tokens:
            return True
        if len(set(tokens)) / len(tokens) < 0.25:
            return True
        return False

    def transcribe(self, audio_path: Path) -> str:
        self._load_model()
        segments, _ = self.model.transcribe(
            str(audio_path), language=self.whisper.language
        )
        text = " ".join(seg.text for seg in segments).strip()
        return text
