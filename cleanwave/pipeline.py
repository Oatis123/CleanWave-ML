from __future__ import annotations

import csv
import gc
import re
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

_SAMPLE_RE = re.compile(r"^sample_(\d+)$", re.IGNORECASE)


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

    @staticmethod
    def _sample_index_from_name(name: str) -> int | None:
        """Parse ``sample_00012`` / ``wavs/sample_00012.wav`` → 12."""
        stem = Path(str(name).replace("\\", "/")).stem
        m = _SAMPLE_RE.match(stem)
        if not m:
            return None
        try:
            return int(m.group(1))
        except ValueError:
            return None

    def _load_existing_metadata(self, meta_path: Path) -> list[list[str]]:
        """Load prior dataset rows (without header) so a new run can append."""
        if not meta_path.is_file():
            return []
        rows: list[list[str]] = []
        try:
            with meta_path.open(encoding="utf-8", newline="") as fh:
                reader = csv.reader(fh, delimiter="|")
                for i, row in enumerate(reader):
                    if not row:
                        continue
                    # Skip header
                    if i == 0 and row[0].strip().lower() in ("audio_file", "file", "path"):
                        continue
                    # Normalize to [audio_file, text, duration]
                    audio = row[0].strip() if len(row) > 0 else ""
                    text = row[1] if len(row) > 1 else ""
                    duration = row[2] if len(row) > 2 else ""
                    if not audio:
                        continue
                    rows.append([audio, text, duration])
        except OSError as exc:
            print(f"[CleanWave] WARNING: could not read existing metadata: {exc}")
            return []
        return rows

    def _next_sample_index(self, wavs_dir: Path, existing_meta: list[list[str]]) -> int:
        """
        Next free sample_NNNNN index.

        Takes the max of indices present in ``wavs/`` and in metadata.csv so
        re-runs never overwrite previous clips.
        """
        max_idx = 0
        if wavs_dir.is_dir():
            for p in wavs_dir.iterdir():
                if not p.is_file():
                    continue
                n = self._sample_index_from_name(p.name)
                if n is not None:
                    max_idx = max(max_idx, n)
        for row in existing_meta:
            n = self._sample_index_from_name(row[0] if row else "")
            if n is not None:
                max_idx = max(max_idx, n)
        return max_idx + 1

    def _resample(self, data: "torch.Tensor", sr: int, target_sr: int) -> tuple["torch.Tensor", int]:
        if sr != target_sr:
            data = torchaudio.functional.resample(data, sr, target_sr)
        return data, target_sr

    def _clean_text(self, text: str) -> str:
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
            print("[CleanWave]   stage: extract audio (ffmpeg)")
            source = self.converter.extract_audio(input_path, file_tmp / "raw_audio.wav")

        print("[CleanWave]   stage: convert / loudnorm")
        converted = self.converter.convert(source, file_tmp / "converted.wav")
        print("[CleanWave]   stage: isolate vocals (MDX)")
        vocals = self.isolator.isolate(converted, file_tmp / "vocals.wav")
        print("[CleanWave]   stage: denoise + EQ")
        denoised = self.denoiser.denoise(vocals, file_tmp / "denoised.wav")
        print("[CleanWave]   stage: segment (Silero VAD)")
        segments = self.segmenter.segment(denoised, file_tmp / "segments")
        print(f"[CleanWave]   stage: enhance + transcribe ({len(segments)} segment(s))")

        target_sr = self.config.general.sample_rate
        enhanced_dir = file_tmp / "enhanced"
        enhanced_dir.mkdir(parents=True, exist_ok=True)

        kept = 0
        for i, seg_path in enumerate(segments, start=1):
            if i == 1 or i == len(segments) or i % 5 == 0:
                print(f"[CleanWave]   segment {i}/{len(segments)}")
            enh_path = enhanced_dir / seg_path.name
            self.enhancer.enhance_file(seg_path, enh_path)

            data, sr = sf.read(str(enh_path), always_2d=False)
            if data.ndim > 1:
                data = data.mean(axis=1)
            duration = len(data) / float(sr)
            text = self.transcriber.transcribe(enh_path)
            if self.transcriber.is_hallucination(text, duration):
                continue
            text = self._clean_text(text)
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
            meta_rows.append([f"wavs/{out_name}", text, f"{duration:.2f}"])
            kept += 1
        print(f"[CleanWave]   kept {kept}/{len(segments)} segment(s)")

    def run(self, input_path: Path) -> Path:
        input_path = Path(input_path)
        wavs_dir = self.output_dir / "wavs"
        wavs_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_root.mkdir(parents=True, exist_ok=True)

        inputs = self._collect_inputs(input_path)
        if not inputs:
            raise ValueError("No supported audio files found in input")

        meta_path = self.output_dir / "metadata.csv"
        existing_meta = self._load_existing_metadata(meta_path)
        start_idx = self._next_sample_index(wavs_dir, existing_meta)
        index = [start_idx]
        # New rows only; we rewrite metadata as existing + new at the end
        new_rows: list[list[str]] = []

        if existing_meta:
            print(
                f"[CleanWave] Appending to existing dataset "
                f"({len(existing_meta)} sample(s) already in {self.output_dir.name}) "
                f"— next file sample_{start_idx:05d}.wav"
            )
        else:
            print(f"[CleanWave] New dataset at {self.output_dir} — starting sample_{start_idx:05d}.wav")

        try:
            for path in inputs:
                print(f"[CleanWave] Processing: {path.name}")
                self._process_file(path, wavs_dir, index, new_rows)

            all_rows = existing_meta + new_rows
            with meta_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh, delimiter="|", quoting=csv.QUOTE_MINIMAL)
                writer.writerow(["audio_file", "text", "duration"])
                writer.writerows(all_rows)
        finally:
            self._unload_models()
            shutil.rmtree(self.tmp_root, ignore_errors=True)

        total = len(existing_meta) + len(new_rows)
        if existing_meta:
            print(
                f"[CleanWave] Done. +{len(new_rows)} new "
                f"(total {total}) samples -> {self.output_dir}"
            )
        else:
            print(f"[CleanWave] Done. {total} samples -> {self.output_dir}")
        return self.output_dir
