from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from ..config import CleanWaveConfig


class Converter:
    def __init__(self, config: CleanWaveConfig):
        self.config = config
        self.general = config.general

    def is_ffmpeg_available(self) -> bool:
        return shutil.which("ffmpeg") is not None

    def _ffmpeg_convert(self, input_path: Path, output_path: Path) -> Path:
        sample_rate = self.general.process_sample_rate
        channels = self.general.channels
        sample_fmt = {16: "s16", 24: "s24", 32: "s32"}.get(self.general.bit_depth, "s16")
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            "-sample_fmt",
            sample_fmt,
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=11",
            str(output_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return output_path

    def _pydub_convert(self, input_path: Path, output_path: Path) -> Path:
        from pydub import AudioSegment

        sample_rate = self.general.process_sample_rate
        audio = AudioSegment.from_file(str(input_path))
        audio = audio.set_channels(self.general.channels)
        audio = audio.set_frame_rate(sample_rate)
        audio = audio.set_sample_width(self.general.bit_depth // 8)
        audio = audio.normalize()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        audio.export(str(output_path), format="wav")
        return output_path

    def extract_audio(self, input_path: Path, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sample_rate = self.general.process_sample_rate
        channels = self.general.channels
        sample_fmt = {16: "s16", 24: "s24", 32: "s32"}.get(self.general.bit_depth, "s16")
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-vn",
            "-acodec",
            "pcm_s16le" if sample_fmt == "s16" else "pcm_s32le",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            str(output_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return output_path

    def convert(self, input_path: Path, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if self.is_ffmpeg_available():
            try:
                return self._ffmpeg_convert(input_path, output_path)
            except (subprocess.CalledProcessError, FileNotFoundError):
                pass
        return self._pydub_convert(input_path, output_path)
