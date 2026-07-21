from __future__ import annotations

import csv
import gc
import shutil
import tempfile
from pathlib import Path

import soundfile as sf
import torch
import torchaudio

from .config import CleanWaveConfig, SUPPORTED_VIDEO_EXTENSIONS, SUPPORTED_EXTENSIONS
from .modules.converter import Converter
from .modules.denoiser import Denoiser
from .modules.enhancer import Enhancer
from .modules.isolator import Isolator
from .modules.segmenter import Segmenter
from .modules.transcriber import Transcriber


class Pipeline:
    def __init__(self, config: CleanWaveConfig, output_dir: Path, tmp_root: Path | None = None):
        self.config = config
        self.output_dir = Path(output_dir)
        self.tmp_root = Path(tmp_root) if tmp_root else self.output_dir.parent / ".tmp"
        self.converter = Converter(config)
        self.isolator = Isolator(config)
        self.denoiser = Denoiser(config)
        self.enhancer = Enhancer(config)
        self.segmenter = Segmenter(config)
        self.transcriber = Transcriber(config)

    def _collect_inputs(self, input_path: Path) -> list[Path]:
        input_path = Path(input_path)
        if input_path.is_dir():
            return sorted(
                p
                for p in input_path.rglob("*")
                if p.suffix.lower() in SUPPORTED_EXTENSIONS
            )
        if input_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            return [input_path]
        raise ValueError(f"Unsupported input: {input_path}")

    def _resample(self, data: "torch.Tensor", sr: int, target_sr: int) -> tuple["torch.Tensor", int]:
        if sr != target_sr:
            data = torchaudio.functional.resample(data, sr, target_sr)
        return data, target_sr

    def _normalize_text(self, text: str) -> str:
        return " ".join(text.strip().split())

    def _unload_models(self) -> None:
        print("[CleanWave] Unloading models from memory...")
        self.transcriber.unload()
        self.enhancer.unload()
        self.segmenter.unload()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _process_file(self, input_path: Path, wavs_dir: Path, index: list[int], meta_rows: list[list[str]]) -> None:
        file_tmp = Path(tempfile.mkdtemp(dir=str(self.tmp_root)))

        source = input_path
        if input_path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS:
            source = self.converter.extract_audio(input_path, file_tmp / "raw_audio.wav")

        converted = self.converter.convert(source, file_tmp / "converted.wav")
        vocals = self.isolator.isolate(converted, file_tmp / "vocals.wav")
        denoised = self.denoiser.denoise(vocals, file_tmp / "denoised.wav")
        segments = self.segmenter.segment(denoised, file_tmp / "segments")

        target_sr = self.config.general.sample_rate
        enhanced_dir = file_tmp / "enhanced"
        enhanced_dir.mkdir(parents=True, exist_ok=True)

        for seg_path in segments:
            enh_path = enhanced_dir / seg_path.name
            self.enhancer.enhance_file(seg_path, enh_path)

            data, sr = sf.read(str(enh_path), always_2d=False)
            if data.ndim > 1:
                data = data.mean(axis=1)
            duration = len(data) / float(sr)
            text = self.transcriber.transcribe(enh_path)
            if self.transcriber.is_hallucination(text, duration):
                continue
            text = self._normalize_text(text)
            if not text:
                continue
            data_t = torch.from_numpy(data.astype("float32"))
            data_t, out_sr = self._resample(data_t, sr, target_sr)
            if data_t.dim() == 1:
                data_t = data_t.unsqueeze(0)
            idx = index[0]
            index[0] += 1
            out_name = f"sample_{idx:05d}.wav"
            sf.write(str(wavs_dir / out_name), data_t.squeeze(0).numpy(), out_sr)
            meta_rows.append([f"wavs/{out_name}", text, text, f"{duration:.2f}"])

    def run(self, input_path: Path) -> Path:
        input_path = Path(input_path)
        wavs_dir = self.output_dir / "wavs"
        wavs_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_root.mkdir(parents=True, exist_ok=True)

        inputs = self._collect_inputs(input_path)
        if not inputs:
            raise ValueError("No supported audio files found in input")

        index = [1]
        meta_rows: list[list[str]] = []
        try:
            for path in inputs:
                print(f"[CleanWave] Processing: {path.name}")
                self._process_file(path, wavs_dir, index, meta_rows)

            meta_path = self.output_dir / "metadata.csv"
            with meta_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh, delimiter="|", quoting=csv.QUOTE_MINIMAL)
                writer.writerow(["audio_file", "text", "normalized_text", "duration"])
                writer.writerows(meta_rows)
        finally:
            self._unload_models()
            shutil.rmtree(self.tmp_root, ignore_errors=True)

        print(f"[CleanWave] Done. {len(meta_rows)} samples -> {self.output_dir}")
        return self.output_dir
