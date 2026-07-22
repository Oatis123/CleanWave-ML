from __future__ import annotations

import csv
import io
import shutil
import sys
import tempfile
import threading
from pathlib import Path

import gradio as gr
import yaml

from cleanwave.config import (
    CleanWaveConfig,
    SUPPORTED_EXTENSIONS,
)
from cleanwave.pipeline import Pipeline

CONFIG_PATH = Path("config.yaml")

_AUDIO_TMP = Path(tempfile.gettempdir()) / "cleanwave_gradio_audio"
_AUDIO_TMP.mkdir(parents=True, exist_ok=True)

_LOG: list[str] = []


class _LogProxy(io.TextIOBase):
    def __init__(self, real: "io.TextIOWrapper | io.StringIO") -> None:
        self.real = real

    def write(self, s: str) -> int:
        _LOG.append(s)
        return self.real.write(s)

    def flush(self) -> None:
        return self.real.flush()


def _default_yaml() -> str:
    if CONFIG_PATH.exists():
        return CONFIG_PATH.read_text(encoding="utf-8")
    return yaml.safe_dump(
        CleanWaveConfig().model_dump(), sort_keys=False, allow_unicode=True
    )


def _count_inputs(input_path: Path) -> int:
    input_path = Path(input_path)
    if input_path.is_dir():
        return sum(
            1
            for p in input_path.rglob("*")
            if p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    if input_path.suffix.lower() in SUPPORTED_EXTENSIONS:
        return 1
    return 0


def _load_results(output: str) -> tuple[list[list[str]], list[str]]:
    meta = Path(output) / "metadata.csv"
    if not meta.exists():
        return [], []
    with meta.open(encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="|")
        rows = [r for r in reader]
    if not rows:
        return [], []
    data = [r for r in rows[1:] if r]
    wavs = [r[0] for r in data if r]
    return data, wavs


def _audio_for(selection: str | None, output: str) -> str | None:
    if not selection:
        return None
    src = Path(output) / selection
    if not src.exists():
        return None
    dst = _AUDIO_TMP / Path(selection).name
    try:
        shutil.copyfile(src, dst)
    except OSError:
        return str(src)
    return str(dst).replace("\\", "/")


def _empty_state(output: str = "output_dataset") -> dict:
    return {
        "running": False,
        "total": 0,
        "output": output,
        "loaded": False,
        "log": "",
        "done": 0,
        "data": [],
        "wavs": [],
        "selected": None,
        "audio": None,
    }


def run(input_path: str, output_path: str, tmp_path: str, yaml_text: str, state: dict):
    input_path = (input_path or "").strip()
    output_path = (output_path or "output_dataset").strip() or "output_dataset"
    tmp_path = (tmp_path or "").strip()

    if not input_path or not Path(input_path).exists():
        err = _empty_state(output_path)
        return (
            err,
            "[CleanWave] ERROR: input path not found",
            0,
            "Input path not found",
            [],
            [],
            None,
        )

    try:
        cfg = CleanWaveConfig.from_dict(yaml.safe_load(yaml_text) or {})
    except Exception as exc:  # noqa: BLE001
        err = _empty_state(output_path)
        return (
            err,
            f"[CleanWave] ERROR: invalid config YAML: {exc}",
            0,
            "Invalid config",
            [],
            [],
            None,
        )

    total = _count_inputs(input_path)
    if total == 0:
        err = _empty_state(output_path)
        return (
            err,
            "[CleanWave] ERROR: no supported audio/video files in input",
            0,
            "No input files",
            [],
            [],
            None,
        )

    _LOG.clear()
    new_state = _empty_state(output_path)
    new_state.update({"running": True, "total": total, "log": f"[CleanWave] Queued {total} file(s)...\n"})

    def worker() -> None:
        old = sys.stdout
        sys.stdout = _LogProxy(old)
        try:
            pipeline = Pipeline(
                cfg,
                output_dir=Path(output_path),
                tmp_root=(Path(tmp_path) if tmp_path else None),
            )
            pipeline.run(Path(input_path))
        except Exception as exc:  # noqa: BLE001
            print(f"[CleanWave] ERROR: {exc}")
        finally:
            sys.stdout = old

    threading.Thread(target=worker, daemon=True).start()

    return (
        new_state,
        new_state["log"],
        0,
        f"Running ({total} files)...",
        [],
        gr.update(choices=[], value=None),
        None,
    )


def poll(state: dict):
    full = "".join(_LOG)
    done = full.count("[CleanWave] Processing:")
    total = state.get("total", 0) or 1
    progress = min(1.0, done / total)
    finished = ("[CleanWave] Done." in full) or ("[CleanWave] ERROR" in full)

    dropdown_update = gr.update(choices=state["wavs"], value=state["selected"])

    if finished and not state.get("loaded"):
        data, wavs = _load_results(state.get("output", "output_dataset"))
        selected = wavs[0] if wavs else None
        audio = _audio_for(selected, state.get("output", "output_dataset"))
        state = {
            **state,
            "running": False,
            "loaded": True,
            "log": full,
            "data": data,
            "wavs": wavs,
            "selected": selected,
            "audio": audio,
        }
        return (
            state,
            full,
            1.0,
            "Done" if "[CleanWave] Done." in full else "Finished with errors",
            data,
            gr.update(choices=wavs, value=selected),
            audio,
        )

    if finished:
        state = {**state, "running": False, "loaded": True, "log": full}
        return (
            state,
            full,
            1.0,
            "Done" if "[CleanWave] Done." in full else "Finished with errors",
            state["data"],
            dropdown_update,
            state["audio"],
        )

    state = {**state, "log": full, "done": done}
    return (
        state,
        full,
        progress,
        f"Processing... ({done}/{total})",
        state["data"],
        dropdown_update,
        state["audio"],
    )


def load_config_file() -> str:
    return _default_yaml()


def save_config_file(yaml_text: str):
    try:
        CleanWaveConfig.from_dict(yaml.safe_load(yaml_text) or {})
    except Exception as exc:  # noqa: BLE001
        return f"[CleanWave] Config NOT saved (invalid): {exc}"
    CONFIG_PATH.write_text(yaml_text, encoding="utf-8")
    return f"[CleanWave] Saved config to {CONFIG_PATH}"


def on_select_wav(selection: str | None, state: dict):
    if not isinstance(state, dict):
        state = _empty_state()
    output = state.get("output", "output_dataset")
    audio = _audio_for(selection, output)
    state = {**state, "selected": selection, "audio": audio}
    return state, audio


def on_upload(f) -> str:
    if not f:
        return ""
    if isinstance(f, str):
        return f
    if isinstance(f, dict):
        return f.get("path") or f.get("name") or ""
    if isinstance(f, list):
        item = f[0]
        if isinstance(item, dict):
            return item.get("path") or item.get("name") or ""
        return str(item)
    return str(f)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="CleanWave-ML") as demo:
        gr.Markdown(
            "# CleanWave-ML\n"
            "Local voice dataset preparation pipeline — GUI wrapper over the CLI.\n\n"
            "Provide input/output paths, edit `config.yaml` below, then **Run**."
        )

        state = gr.State(_empty_state())

        with gr.Row():
            input_box = gr.Textbox(
                label="Input (-i)",
                placeholder="Path to audio/video file or folder",
                scale=4,
            )
            file_upload = gr.File(
                label="…or upload", file_count="multiple", scale=1
            )

        with gr.Row():
            output_box = gr.Textbox(
                label="Output (-o)", value="output_dataset", scale=2
            )
            tmp_box = gr.Textbox(
                label="Temp (--tmp, optional)", placeholder="<parent>/.tmp", scale=2
            )

        config_box = gr.Code(
            value=_default_yaml(), language="yaml", label="Config (config.yaml)"
        )

        with gr.Row():
            load_btn = gr.Button("Load config.yaml", variant="secondary")
            save_btn = gr.Button("Save config.yaml", variant="secondary")
            run_btn = gr.Button("Run", variant="primary")
            config_status = gr.Textbox(label="Config status", interactive=False, scale=2)

        status_box = gr.Textbox(label="Status", interactive=False)
        progress = gr.Slider(
            minimum=0, maximum=1, value=0, label="Progress", interactive=False
        )
        log_box = gr.Textbox(label="Log", lines=14, interactive=False)

        with gr.Row():
            with gr.Column():
                meta_df = gr.Dataframe(
                    label="metadata.csv",
                    headers=["audio_file", "text", "duration"],
                    interactive=False,
                )
            with gr.Column():
                wav_dropdown = gr.Dropdown(label="Preview sample", choices=[], value=None)
                audio_player = gr.Audio(label="Playback", type="filepath")

        # wiring
        file_upload.change(on_upload, file_upload, input_box)
        load_btn.click(load_config_file, None, config_box)
        save_btn.click(save_config_file, config_box, config_status)

        run_btn.click(
            run,
            inputs=[input_box, output_box, tmp_box, config_box, state],
            outputs=[state, log_box, progress, status_box, meta_df, wav_dropdown, audio_player],
        )
        wav_dropdown.change(
            on_select_wav,
            inputs=[wav_dropdown, state],
            outputs=[state, audio_player],
        )

        demo.timer = gr.Timer(value=0.5)
        demo.timer.tick(
            poll,
            inputs=[state],
            outputs=[state, log_box, progress, status_box, meta_df, wav_dropdown, audio_player],
        )

    return demo


def main() -> None:
    build_ui().launch(inbrowser=True)


if __name__ == "__main__":
    main()
