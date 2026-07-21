from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, field_validator

SUPPORTED_AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".m4a", ".ogg")
SUPPORTED_VIDEO_EXTENSIONS = (".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".flv")
SUPPORTED_EXTENSIONS = SUPPORTED_AUDIO_EXTENSIONS + SUPPORTED_VIDEO_EXTENSIONS


class GeneralConfig(BaseModel):
    device: str = "cuda"
    sample_rate: int = 22050
    process_sample_rate: int = 44100
    channels: int = 1
    bit_depth: int = 16

    @field_validator("device")
    @classmethod
    def _normalize_device(cls, v: str) -> str:
        return v.lower()

    @field_validator("sample_rate", "process_sample_rate")
    @classmethod
    def _check_sample_rate(cls, v: int) -> int:
        if v not in (16000, 22050, 44100, 48000):
            raise ValueError("sample_rate must be 16000, 22050, 44100 or 48000")
        return v

    @field_validator("channels")
    @classmethod
    def _check_channels(cls, v: int) -> int:
        if v not in (1, 2):
            raise ValueError("channels must be 1 or 2")
        return v

    @field_validator("bit_depth")
    @classmethod
    def _check_bit_depth(cls, v: int) -> int:
        if v not in (16, 24, 32):
            raise ValueError("bit_depth must be 16, 24 or 32")
        return v


class IsolatorConfig(BaseModel):
    model_file: str = "Kim_Vocal_2.onnx"
    model_file_dir: str = "models"
    output_format: str = "WAV"
    mdx_segment_size: int = 320
    mdx_overlap: float = 0.25
    mdx_batch_size: int = 1
    mdx_hop_length: int = 1024
    mdx_enable_denoise: bool = False

    @field_validator("output_format")
    @classmethod
    def _check_output_format(cls, v: str) -> str:
        allowed = ("WAV", "FLAC", "MP3", "OGG", "WAV_24", "FLAC_24")
        if v.upper() not in allowed:
            raise ValueError(f"output_format must be one of {allowed}")
        return v.upper()


class VADConfig(BaseModel):
    min_speech_duration_ms: int = 1500
    max_speech_duration_ms: int = 10000
    speech_pad_ms: int = 150
    threshold: float = 0.5

    @field_validator("min_speech_duration_ms", "max_speech_duration_ms", "speech_pad_ms")
    @classmethod
    def _check_non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("durations must be non-negative")
        return v

    @field_validator("threshold")
    @classmethod
    def _check_threshold(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0")
        return v


class DenoiserConfig(BaseModel):
    enabled: bool = True
    prop_decrease: float = 0.55
    stationary: bool = True
    wet_mix: float = 0.75
    highpass_hz: float = 80.0
    presence_gain_db: float = 2.5
    presence_hz: float = 4500.0
    mud_cut_db: float = -2.0
    mud_hz: float = 280.0
    peak_db: float = -1.0

    @field_validator("prop_decrease", "wet_mix")
    @classmethod
    def _check_unit_interval(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("value must be between 0.0 and 1.0")
        return v

    @field_validator("highpass_hz", "presence_hz", "mud_hz")
    @classmethod
    def _check_positive_hz(cls, v: float) -> float:
        if v < 0:
            raise ValueError("frequency must be non-negative")
        return v


class EnhancerConfig(BaseModel):
    enabled: bool = True
    model: str = "DeepFilterNet3"
    atten_lim_db: float | None = 12.0
    post_filter: bool = False
    wet_mix: float = 0.9
    peak_db: float = -1.0

    @field_validator("model")
    @classmethod
    def _check_model(cls, v: str) -> str:
        allowed = ("DeepFilterNet", "DeepFilterNet2", "DeepFilterNet3")
        if v not in allowed:
            raise ValueError(f"model must be one of {allowed}")
        return v

    @field_validator("wet_mix")
    @classmethod
    def _check_wet_mix(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("wet_mix must be between 0.0 and 1.0")
        return v

    @field_validator("atten_lim_db")
    @classmethod
    def _check_atten(cls, v: float | None) -> float | None:
        if v is None:
            return None
        if v <= 0:
            raise ValueError("atten_lim_db must be > 0 or null")
        return v


class WhisperConfig(BaseModel):
    model_size: str = "medium"
    compute_type: str = "float16"
    language: str | None = None

    @field_validator("compute_type")
    @classmethod
    def _check_compute_type(cls, v: str) -> str:
        allowed = ("float16", "float32", "int8", "int8_float16")
        if v not in allowed:
            raise ValueError(f"compute_type must be one of {allowed}")
        return v

    @field_validator("language", mode="before")
    @classmethod
    def _normalize_language(cls, v: object) -> str | None:
        if v is None:
            return None
        if isinstance(v, str):
            cleaned = v.strip().lower()
            if cleaned in ("", "auto", "none", "null"):
                return None
            return cleaned
        raise ValueError("language must be a string code (e.g. 'ru') or null/auto")


class CleanWaveConfig(BaseModel):
    general: GeneralConfig = GeneralConfig()
    isolator: IsolatorConfig = IsolatorConfig()
    denoiser: DenoiserConfig = DenoiserConfig()
    enhancer: EnhancerConfig = EnhancerConfig()
    vad: VADConfig = VADConfig()
    whisper: WhisperConfig = WhisperConfig()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CleanWaveConfig":
        return cls(**data)

    @classmethod
    def from_file(cls, path: Path) -> "CleanWaveConfig":
        path = Path(path)
        if not path.exists():
            return cls()
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return cls.from_dict(data)

    def resolve_device(self) -> str:
        import torch

        if self.general.device == "cuda" and not torch.cuda.is_available():
            return "cpu"
        return self.general.device


CleanWaveConfig.model_rebuild()
