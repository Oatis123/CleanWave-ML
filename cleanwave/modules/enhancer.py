from __future__ import annotations

import gc
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import soundfile as sf
import torch

from ..config import CleanWaveConfig


def _ensure_df_torchaudio_compat() -> None:
    try:
        import torchaudio.backend.common  # noqa: F401
        return
    except Exception:
        pass

    import torchaudio as ta

    backend = ModuleType("torchaudio.backend")
    common = ModuleType("torchaudio.backend.common")

    class AudioMetaData:
        def __init__(
            self,
            sample_rate: int = 0,
            num_frames: int = 0,
            num_channels: int = 0,
            bits_per_sample: int = 0,
            encoding: str = "",
        ):
            self.sample_rate = sample_rate
            self.num_frames = num_frames
            self.num_channels = num_channels
            self.bits_per_sample = bits_per_sample
            self.encoding = encoding

    common.AudioMetaData = AudioMetaData
    backend.common = common
    sys.modules.setdefault("torchaudio.backend", backend)
    sys.modules.setdefault("torchaudio.backend.common", common)

    if not hasattr(ta, "info"):
        def _info(path: str, **_kwargs):
            audio, sr = ta.load(path)
            ch = int(audio.shape[0]) if audio.ndim > 1 else 1
            frames = int(audio.shape[-1])
            return AudioMetaData(sample_rate=int(sr), num_frames=frames, num_channels=ch)

        ta.info = _info  # type: ignore[attr-defined]


class Enhancer:
    def __init__(self, config: CleanWaveConfig):
        self.config = config
        self.cfg = config.enhancer
        self.model = None
        self.df_state = None
        self._enhance_fn = None
        self._model_sr: int | None = None

    def _load_model(self) -> None:
        if self.model is not None:
            return

        _ensure_df_torchaudio_compat()
        from df.enhance import enhance, init_df

        print(f"[CleanWave] Loading enhancer model: {self.cfg.model}")
        self.model, self.df_state, _ = init_df(
            model_base_dir=None,
            post_filter=self.cfg.post_filter,
            log_level="WARNING",
            log_file=None,
            config_allow_defaults=True,
            default_model=self.cfg.model,
        )
        self._enhance_fn = enhance
        self._model_sr = int(self.df_state.sr())

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        self.df_state = None
        self._enhance_fn = None
        self._model_sr = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def enhance_file(self, audio_path: Path, output_path: Path | None = None) -> Path:
        if not self.cfg.enabled:
            return audio_path

        output_path = Path(output_path) if output_path else Path(audio_path)
        data, sr = sf.read(str(audio_path), always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        enhanced = self.enhance_array(data.astype(np.float32), int(sr))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), enhanced, sr)
        return output_path

    def enhance_array(self, data: np.ndarray, sr: int) -> np.ndarray:
        if not self.cfg.enabled:
            return data.astype(np.float32, copy=False)

        self._load_model()
        assert self.model is not None and self.df_state is not None
        assert self._enhance_fn is not None and self._model_sr is not None

        y = np.asarray(data, dtype=np.float32).reshape(-1)

        audio = torch.from_numpy(y).float().unsqueeze(0)
        if sr != self._model_sr:
            import torchaudio

            audio = torchaudio.functional.resample(audio, sr, self._model_sr)

        with torch.inference_mode():
            out = self._enhance_fn(
                self.model,
                self.df_state,
                audio,
                pad=True,
                atten_lim_db=self.cfg.atten_lim_db,
            )

        if isinstance(out, torch.Tensor):
            out_t = out.detach().float().cpu()
        else:
            out_t = torch.from_numpy(np.asarray(out, dtype=np.float32))

        if out_t.ndim == 2:
            out_t = out_t.mean(dim=0)
        else:
            out_t = out_t.reshape(-1)

        if self._model_sr != sr:
            import torchaudio

            out_t = torchaudio.functional.resample(
                out_t.unsqueeze(0), self._model_sr, sr
            ).squeeze(0)

        y_out = out_t.numpy().astype(np.float32)

        mix = float(self.cfg.wet_mix)
        if 0.0 < mix < 1.0:
            n = min(len(y), len(y_out))
            y_out = mix * y_out[:n] + (1.0 - mix) * y[:n]
        elif mix <= 0.0:
            y_out = y

        peak = float(np.max(np.abs(y_out)) + 1e-12)
        target = 10.0 ** (self.cfg.peak_db / 20.0)
        y_out = np.clip(y_out * (target / peak), -1.0, 1.0)
        return y_out.astype(np.float32)
