from __future__ import annotations

from pathlib import Path

import numpy as np
import noisereduce as nr
import soundfile as sf
import torch
import torchaudio.functional as AF

from ..config import CleanWaveConfig


class Denoiser:
    def __init__(self, config: CleanWaveConfig):
        self.config = config
        self.cfg = config.denoiser

    def _to_mono(self, data: np.ndarray) -> np.ndarray:
        if data.ndim == 1:
            return data.astype(np.float32, copy=False)
        left = data[:, 0]
        mid = data.mean(axis=1)
        peak_left = float(np.max(np.abs(left)) + 1e-12)
        peak_mid = float(np.max(np.abs(mid)) + 1e-12)
        if peak_mid < 0.45 * peak_left:
            return left.astype(np.float32, copy=False)
        return mid.astype(np.float32, copy=False)

    def _tone_shape(self, y: np.ndarray, sr: int) -> np.ndarray:
        wave = torch.from_numpy(y.astype(np.float32)).unsqueeze(0)
        nyquist = sr / 2.0

        if self.cfg.highpass_hz > 0 and self.cfg.highpass_hz < nyquist:
            wave = AF.highpass_biquad(wave, sr, cutoff_freq=self.cfg.highpass_hz)

        if self.cfg.mud_cut_db != 0.0 and 0 < self.cfg.mud_hz < nyquist:
            wave = AF.equalizer_biquad(
                wave,
                sr,
                center_freq=self.cfg.mud_hz,
                gain=self.cfg.mud_cut_db,
                Q=0.8,
            )

        if self.cfg.presence_gain_db != 0.0 and 0 < self.cfg.presence_hz < nyquist:
            wave = AF.treble_biquad(
                wave,
                sr,
                gain=self.cfg.presence_gain_db,
                central_freq=self.cfg.presence_hz,
                Q=0.707,
            )

        return wave.squeeze(0).numpy()

    def _peak_normalize(self, y: np.ndarray) -> np.ndarray:
        peak = float(np.max(np.abs(y)) + 1e-12)
        target = 10.0 ** (self.cfg.peak_db / 20.0)
        if peak > 0:
            y = y * (target / peak)
        return np.clip(y, -1.0, 1.0)

    def denoise(self, audio_path: Path, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        data, sr = sf.read(str(audio_path), always_2d=True)
        dry = self._to_mono(data)

        if not self.cfg.enabled or self.cfg.prop_decrease <= 0.0:
            wet = dry
        else:
            reduced = nr.reduce_noise(
                y=dry,
                sr=sr,
                stationary=self.cfg.stationary,
                prop_decrease=self.cfg.prop_decrease,
                n_fft=2048,
                hop_length=512,
            ).astype(np.float32)
            mix = float(self.cfg.wet_mix)
            wet = mix * reduced + (1.0 - mix) * dry

        shaped = self._tone_shape(wet, sr)
        out = self._peak_normalize(shaped)
        sf.write(str(output_path), out.astype(np.float32), sr)
        return output_path
