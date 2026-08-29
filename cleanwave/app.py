from __future__ import annotations

import csv
import io
import json
import logging
import shutil
import sys
import tempfile
import threading
import uuid
import webbrowser
from pathlib import Path
from typing import Any

import uvicorn
import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from cleanwave.config import CleanWaveConfig, SUPPORTED_EXTENSIONS
from cleanwave.modules.youtube import (
    YouTubeError,
    download_youtube_audio,
    is_youtube_url,
)
from cleanwave.pipeline import Pipeline

CONFIG_PATH = Path("config.yaml")
STATIC_DIR = Path(__file__).resolve().parent / "static"
_UPLOAD_DIR = Path(tempfile.gettempdir()) / "cleanwave_uploads"
_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
_YT_DIR = Path(tempfile.gettempdir()) / "cleanwave_youtube"
_YT_DIR.mkdir(parents=True, exist_ok=True)

_LOG: list[str] = []
_LOCK = threading.Lock()
_JOB: dict[str, Any] = {
    "running": False,
    "downloading": False,  # YouTube fetch in progress — blocks pipeline start
    "total": 0,
    "done": 0,
    "output": "output_dataset",
    "status": "idle",
    "error": None,
}


def _is_youtube_temp(path: Path) -> bool:
    """True if *path* lives under the CleanWave YouTube download cache."""
    try:
        path.resolve().relative_to(_YT_DIR.resolve())
        return True
    except (ValueError, OSError):
        return False


def _cleanup_youtube_temp(path: Path | str | None) -> None:
    """
    Remove the yt-dlp session folder (or file) after the pipeline has consumed it.

    Layout: ``%TEMP%/cleanwave_youtube/<session_id>/yt_<id>.ext``
    """
    if path is None:
        return
    try:
        p = Path(path).resolve()
    except OSError:
        return
    if not _is_youtube_temp(p):
        return

    yt_root = _YT_DIR.resolve()
    # Prefer deleting the whole session dir so partial .part / info json go away too
    session = p.parent if p.is_file() else p
    try:
        if session != yt_root and session.parent == yt_root and session.is_dir():
            shutil.rmtree(session, ignore_errors=True)
            print(f"[YouTube] temp cleaned: {session.name}")
            return
        if p.is_file():
            p.unlink(missing_ok=True)
            print(f"[YouTube] temp file removed: {p.name}")
    except OSError as exc:
        print(f"[YouTube] temp cleanup warning: {exc}")

# Noisy HTTP access lines drown the pipeline log when mirrored to the UI.
_UI_LOG_SKIP_PREFIXES = (
    "INFO:     127.0.0.1:",
    "INFO:     192.168.",
    "INFO:     ::1:",
)


def _append_log(text: str) -> None:
    if not text:
        return
    # Drop pure whitespace-only chunks except newlines that already pair with content
    if text in ("\r",):
        return
    # Filter uvicorn access log noise if it ever hits our buffer
    stripped = text.lstrip()
    if any(stripped.startswith(p) for p in _UI_LOG_SKIP_PREFIXES):
        return
    with _LOCK:
        _LOG.append(text)


class _LogProxy(io.TextIOBase):
    """Mirror writes to the real stream and the UI log buffer."""

    def __init__(self, real: io.TextIOBase) -> None:
        self.real = real

    def write(self, s: str) -> int:
        if not isinstance(s, str):
            s = str(s)
        _append_log(s)
        try:
            return self.real.write(s)
        except Exception:  # noqa: BLE001
            return len(s)

    def flush(self) -> None:
        try:
            return self.real.flush()
        except Exception:  # noqa: BLE001
            return None

    @property
    def encoding(self) -> str | None:
        return getattr(self.real, "encoding", "utf-8")

    def isatty(self) -> bool:
        return False


class _UiLogHandler(logging.Handler):
    """Capture stdlib logging (audio-separator, etc.) into the UI log."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            if not msg.endswith("\n"):
                msg += "\n"
            _append_log(msg)
        except Exception:  # noqa: BLE001
            self.handleError(record)


def _install_log_capture() -> tuple[Any, _UiLogHandler]:
    """Mirror print() and stdlib logging into the UI buffer (no stderr proxy — avoids doubles)."""
    old_out = sys.stdout
    sys.stdout = _LogProxy(old_out)  # type: ignore[assignment]

    handler = _UiLogHandler()
    handler.setLevel(logging.INFO)
    handler.setFormatter(
        logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    )
    root = logging.getLogger()
    root.addHandler(handler)
    for name in (
        "separator",
        "mdx_separator",
        "common_separator",
        "audio_separator",
        "uvr",
    ):
        logging.getLogger(name).setLevel(logging.INFO)

    return old_out, handler


def _uninstall_log_capture(old_out: Any, handler: _UiLogHandler) -> None:
    sys.stdout = old_out
    logging.getLogger().removeHandler(handler)
    handler.close()


class RunRequest(BaseModel):
    input_path: str = Field(..., min_length=1)
    output_path: str = "output_dataset"
    tmp_path: str = ""
    config_yaml: str = ""


class ConfigBody(BaseModel):
    yaml_text: str


class YouTubeRequest(BaseModel):
    url: str = Field(..., min_length=8)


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


def _load_results(output: str) -> list[dict[str, Any]]:
    meta = Path(output) / "metadata.csv"
    if not meta.exists():
        return []
    with meta.open(encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="|")
        rows = [r for r in reader]
    if not rows:
        return []
    header = rows[0]
    data_rows = [r for r in rows[1:] if r]
    root = Path(output)
    results: list[dict[str, Any]] = []
    for row in data_rows:
        item: dict[str, Any] = {}
        for i, key in enumerate(header):
            item[key] = row[i] if i < len(row) else ""
        # ensure common keys even if header varies
        if "audio_file" not in item and row:
            item["audio_file"] = row[0]
        if "text" not in item and len(row) > 1:
            item["text"] = row[1]
        if "duration" not in item and len(row) > 2:
            item["duration"] = row[2]
        # mtime used by UI to bust <audio> browser cache after re-runs
        audio_rel = str(item.get("audio_file") or "")
        wav = root / audio_rel if audio_rel else None
        if wav is not None and wav.is_file():
            item["mtime"] = int(wav.stat().st_mtime)
            item["size"] = int(wav.stat().st_size)
        else:
            item["mtime"] = 0
            item["size"] = 0
        results.append(item)
    return results


def _log_text() -> str:
    with _LOCK:
        return "".join(_LOG)


def create_app() -> FastAPI:
    app = FastAPI(title="CleanWave-ML", docs_url=None, redoc_url=None)

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=500, detail="UI assets missing")
        return HTMLResponse(
            index_path.read_text(encoding="utf-8"),
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Pragma": "no-cache",
            },
        )

    @app.get("/api/config")
    def get_config() -> dict[str, str]:
        return {"yaml_text": _default_yaml()}

    @app.post("/api/config")
    def save_config(body: ConfigBody) -> dict[str, str]:
        try:
            CleanWaveConfig.from_dict(yaml.safe_load(body.yaml_text) or {})
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=400, detail=f"Invalid config YAML: {exc}"
            ) from exc
        CONFIG_PATH.write_text(body.yaml_text, encoding="utf-8")
        return {"status": "ok", "message": f"Saved config to {CONFIG_PATH}"}

    @app.post("/api/upload")
    async def upload(files: list[UploadFile] = File(...)) -> dict[str, Any]:
        if not files:
            raise HTTPException(status_code=400, detail="No files uploaded")
        session = _UPLOAD_DIR / uuid.uuid4().hex
        session.mkdir(parents=True, exist_ok=True)
        saved: list[str] = []
        for f in files:
            name = Path(f.filename or "upload.bin").name
            dest = session / name
            data = await f.read()
            dest.write_bytes(data)
            saved.append(str(dest))
        # single file → path to file; multiple → folder
        path = str(session) if len(saved) > 1 else saved[0]
        return {"path": path, "files": saved, "count": len(saved)}

    @app.post("/api/youtube")
    def youtube_download(req: YouTubeRequest) -> dict[str, Any]:
        """Download audio from a YouTube / Shorts URL into a temp session folder."""
        with _LOCK:
            if _JOB["running"]:
                raise HTTPException(
                    status_code=409,
                    detail="Pipeline is running — wait before downloading",
                )
            if _JOB.get("downloading"):
                raise HTTPException(
                    status_code=409,
                    detail="YouTube download already in progress",
                )
            _JOB["downloading"] = True
            _JOB["status"] = "downloading"
            _LOG.clear()
            _LOG.append("[YouTube] Starting download…\n")

        url = (req.url or "").strip()
        if not is_youtube_url(url):
            with _LOCK:
                _JOB["downloading"] = False
                if not _JOB["running"]:
                    _JOB["status"] = "idle"
            raise HTTPException(
                status_code=400,
                detail="Not a valid YouTube URL (watch, Shorts, youtu.be, …)",
            )

        session = _YT_DIR / uuid.uuid4().hex
        session.mkdir(parents=True, exist_ok=True)

        def _progress(msg: str) -> None:
            line = msg if msg.endswith("\n") else msg + "\n"
            _append_log(line)
            try:
                print(msg)
            except Exception:  # noqa: BLE001
                pass

        try:
            path = download_youtube_audio(url, session, progress_callback=_progress)
        except YouTubeError as exc:
            shutil.rmtree(session, ignore_errors=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            shutil.rmtree(session, ignore_errors=True)
            raise HTTPException(
                status_code=500, detail=f"YouTube download failed: {exc}"
            ) from exc
        finally:
            with _LOCK:
                _JOB["downloading"] = False
                if not _JOB["running"]:
                    _JOB["status"] = "idle"

        return {
            "path": str(path),
            "filename": path.name,
            "url": url,
            "message": f"Downloaded {path.name}",
        }

    @app.post("/api/run")
    def run_pipeline(req: RunRequest) -> dict[str, Any]:
        with _LOCK:
            if _JOB.get("downloading"):
                raise HTTPException(
                    status_code=409,
                    detail="YouTube download in progress — wait until it finishes",
                )
            if _JOB["running"]:
                raise HTTPException(status_code=409, detail="Pipeline already running")

        input_raw = (req.input_path or "").strip()
        output_path = (req.output_path or "output_dataset").strip() or "output_dataset"
        tmp_path = (req.tmp_path or "").strip()
        yaml_text = req.config_yaml or _default_yaml()

        if not input_raw:
            raise HTTPException(status_code=400, detail="Input path or YouTube URL required")

        youtube_source = is_youtube_url(input_raw)
        if not youtube_source and not Path(input_raw).exists():
            raise HTTPException(status_code=400, detail="Input path not found")

        try:
            cfg = CleanWaveConfig.from_dict(yaml.safe_load(yaml_text) or {})
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=400, detail=f"Invalid config YAML: {exc}"
            ) from exc

        # For local paths we know the file count up front; YouTube is always 1 stream.
        if youtube_source:
            total = 1
        else:
            total = _count_inputs(Path(input_raw))
            if total == 0:
                raise HTTPException(
                    status_code=400,
                    detail="No supported audio/video files in input",
                )

        # Pre-fetched YouTube file under temp cache → clean after pipeline
        prefetched_yt = (
            (not youtube_source)
            and Path(input_raw).exists()
            and _is_youtube_temp(Path(input_raw))
        )

        with _LOCK:
            _LOG.clear()
            _JOB.update(
                {
                    "running": True,
                    "downloading": False,
                    "total": total,
                    "done": 0,
                    "output": output_path,
                    "status": "running",
                    "error": None,
                }
            )
            if youtube_source:
                _LOG.append("[CleanWave] YouTube source → download then process…\n")
            else:
                _LOG.append(f"[CleanWave] Queued {total} file(s)...\n")

        def worker() -> None:
            old_out, handler = _install_log_capture()
            yt_temp: Path | None = Path(input_raw) if prefetched_yt else None
            try:
                resolved = input_raw
                if youtube_source:
                    with _LOCK:
                        _JOB["downloading"] = True
                        _JOB["status"] = "downloading"
                    session = _YT_DIR / uuid.uuid4().hex
                    session.mkdir(parents=True, exist_ok=True)
                    try:
                        print("[CleanWave] Downloading YouTube audio…")
                        path = download_youtube_audio(
                            input_raw,
                            session,
                            progress_callback=lambda m: print(m),
                        )
                        resolved = str(path)
                        yt_temp = path
                        print(f"[CleanWave] YouTube file ready: {path.name}")
                    finally:
                        with _LOCK:
                            _JOB["downloading"] = False
                            if _JOB["running"]:
                                _JOB["status"] = "running"

                pipeline = Pipeline(
                    cfg,
                    output_dir=Path(output_path),
                    tmp_root=(Path(tmp_path) if tmp_path else None),
                )
                pipeline.run(Path(resolved))
            except Exception as exc:  # noqa: BLE001
                print(f"[CleanWave] ERROR: {exc}")
                with _LOCK:
                    _JOB["error"] = str(exc)
            finally:
                # Drop YouTube download after it has been sliced into the dataset
                if yt_temp is not None:
                    _cleanup_youtube_temp(yt_temp)
                _uninstall_log_capture(old_out, handler)
                with _LOCK:
                    _JOB["running"] = False
                    _JOB["downloading"] = False
                    full = "".join(_LOG)
                    if _JOB.get("error") or "[CleanWave] ERROR" in full:
                        _JOB["status"] = "error"
                    else:
                        _JOB["status"] = "done"

        threading.Thread(target=worker, daemon=True).start()
        return {
            "status": "started",
            "total": total,
            "output": output_path,
            "youtube": youtube_source or prefetched_yt,
        }

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        full = _log_text()
        with _LOCK:
            total = int(_JOB.get("total") or 0) or 1
            done = full.count("[CleanWave] Processing:")
            running = bool(_JOB.get("running"))
            downloading = bool(_JOB.get("downloading"))
            job_status = _JOB.get("status", "idle")
            output = _JOB.get("output", "output_dataset")
            error = _JOB.get("error")

        progress = min(1.0, done / total)
        if job_status == "done":
            progress = 1.0
        elif job_status == "error" and not running:
            progress = min(1.0, progress)

        job_total = int(_JOB.get("total") or 0)
        return {
            "running": running,
            "downloading": downloading,
            "status": job_status,
            "total": job_total,
            "done": done,
            "progress": progress,
            "log": full,
            "output": output,
            "error": error,
        }

    @app.get("/api/results")
    def results(output: str = "output_dataset") -> Response:
        rows = _load_results(output)
        wavs = [r.get("audio_file", "") for r in rows if r.get("audio_file")]
        body = json.dumps({"rows": rows, "wavs": wavs, "count": len(rows)})
        return Response(
            content=body,
            media_type="application/json",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Pragma": "no-cache",
            },
        )

    @app.get("/api/audio")
    def audio(path: str, output: str = "output_dataset") -> FileResponse:
        # path is relative like wavs/sample_00001.wav
        rel = Path(path)
        if rel.is_absolute() or ".." in rel.parts:
            raise HTTPException(status_code=400, detail="Invalid audio path")
        root = Path(output).resolve()
        full = (root / rel).resolve()
        try:
            full.relative_to(root)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Path outside output") from exc
        if not full.exists() or not full.is_file():
            raise HTTPException(status_code=404, detail="Audio file not found")
        # No browser cache: mtime/query bust so <audio> picks up fresh bytes if a
        # path is ever rewritten; append mode normally uses new sample_NNNNN names.
        return FileResponse(
            str(full),
            media_type="audio/wav",
            filename=full.name,
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )

    return app


def main(host: str = "127.0.0.1", port: int = 7860, open_browser: bool = True) -> None:
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    app = create_app()
    # access log off: browser polls /api/status every 500ms and floods the console
    uvicorn.run(app, host=host, port=port, log_level="info", access_log=False)


if __name__ == "__main__":
    main()
