"""Download audio from YouTube (long-form + Shorts) via yt-dlp."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse

# youtube.com/watch, youtu.be, shorts, embed, live, music.youtube.com, m.youtube.com
_YT_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


class YouTubeError(Exception):
    """Raised when a YouTube URL is invalid or download fails."""


def is_youtube_url(value: str) -> bool:
    """Return True if *value* looks like a YouTube watch / Shorts / share URL."""
    text = (value or "").strip()
    if not text or " " in text:
        return False
    try:
        return extract_video_id(text) is not None
    except YouTubeError:
        return False


def extract_video_id(url: str) -> str | None:
    """Parse a video id from a YouTube URL, or None if not recognized."""
    raw = (url or "").strip()
    if not raw:
        return None
    if not re.match(r"^https?://", raw, re.I):
        raw = "https://" + raw

    try:
        parsed = urlparse(raw)
    except Exception:  # noqa: BLE001
        return None

    host = (parsed.hostname or "").lower()
    if host not in _YT_HOSTS:
        return None

    path = parsed.path or ""
    parts = [p for p in path.split("/") if p]

    # youtu.be/<id>
    if host.endswith("youtu.be") and parts:
        candidate = parts[0]
        return candidate if _ID_RE.match(candidate) else None

    # /watch?v=<id>
    qs = parse_qs(parsed.query)
    if "v" in qs and qs["v"]:
        candidate = qs["v"][0]
        return candidate if _ID_RE.match(candidate) else None

    # /shorts/<id>, /embed/<id>, /live/<id>, /v/<id>
    if len(parts) >= 2 and parts[0] in ("shorts", "embed", "live", "v"):
        candidate = parts[1]
        return candidate if _ID_RE.match(candidate) else None

    # /<id> on youtube.com (rare share form)
    if len(parts) == 1 and _ID_RE.match(parts[0]):
        return parts[0]

    return None


def normalize_youtube_url(url: str) -> str:
    """Return a canonical watch URL so yt-dlp treats Shorts and long form the same."""
    vid = extract_video_id(url)
    if not vid:
        raise YouTubeError(f"Not a valid YouTube URL: {url!r}")
    return f"https://www.youtube.com/watch?v={vid}"


def download_youtube_audio(
    url: str,
    output_dir: Path,
    *,
    progress_callback: Callable[[str], None] | None = None,
) -> Path:
    """
    Download best available audio from a YouTube (or Shorts) URL.

    Uses yt-dlp + FFmpeg to produce a single audio file under *output_dir*.
    Returns the path to the downloaded file (typically .m4a / .webm / .opus / .mp3).
    """
    try:
        import yt_dlp
    except ImportError as exc:
        raise YouTubeError(
            "yt-dlp is not installed. Run: pip install yt-dlp"
        ) from exc

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    canonical = normalize_youtube_url(url)
    video_id = extract_video_id(canonical)
    assert video_id is not None

    def _log(msg: str) -> None:
        if progress_callback:
            progress_callback(msg)
        else:
            print(msg)

    class _Logger:
        def debug(self, msg: str) -> None:
            # yt-dlp spam; keep quiet unless useful
            if msg.startswith("[download]"):
                _log(f"[YouTube] {msg}")

        def info(self, msg: str) -> None:
            _log(f"[YouTube] {msg}")

        def warning(self, msg: str) -> None:
            _log(f"[YouTube] WARNING: {msg}")

        def error(self, msg: str) -> None:
            _log(f"[YouTube] ERROR: {msg}")

    def _hook(d: dict) -> None:
        status = d.get("status")
        if status == "downloading":
            pct = d.get("_percent_str") or ""
            speed = d.get("_speed_str") or ""
            eta = d.get("_eta_str") or ""
            parts = [p for p in (pct.strip(), speed.strip(), f"ETA {eta}" if eta else "") if p]
            if parts:
                _log(f"[YouTube] download {' · '.join(parts)}")
        elif status == "finished":
            name = Path(d.get("filename") or "").name
            _log(f"[YouTube] downloaded: {name or 'done'} — post-processing…")

    outtmpl = str(output_dir / f"yt_{video_id}.%(ext)s")

    # Prefer pure audio; fall back to best stream if audio-only is missing (rare).
    # FFmpeg is used to remux when needed — same requirement as the rest of CleanWave.
    ydl_opts: dict = {
        "format": "bestaudio/best",
        "outtmpl": outtmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": False,
        "logger": _Logger(),
        "progress_hooks": [_hook],
        "retries": 5,
        "fragment_retries": 5,
        "socket_timeout": 30,
        # Keep original container when possible; converter stage normalizes later.
        "postprocessors": [],
        # Shorts + long-form share the same watch endpoint after normalize.
        "extractor_args": {"youtube": {"player_client": ["android", "web"]}},
    }

    _log(f"[YouTube] Fetching {canonical}")
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(canonical, download=True)
            if info is None:
                raise YouTubeError("yt-dlp returned no metadata")
            # Resolve final path (after any post-processing)
            prepared = ydl.prepare_filename(info)
            path = Path(prepared)
            if not path.is_file():
                # Sometimes extension changes; scan for yt_<id>.*
                matches = sorted(output_dir.glob(f"yt_{video_id}.*"))
                matches = [p for p in matches if p.is_file() and p.suffix.lower() != ".part"]
                if not matches:
                    raise YouTubeError("Download finished but no file was written")
                path = matches[0]
    except YouTubeError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise YouTubeError(f"YouTube download failed: {exc}") from exc

    title = ""
    if isinstance(info, dict):
        title = str(info.get("title") or "")
        duration = info.get("duration")
        if duration is not None:
            try:
                mins, secs = divmod(int(duration), 60)
                _log(f"[YouTube] title: {title} · duration: {mins}:{secs:02d}")
            except (TypeError, ValueError):
                _log(f"[YouTube] title: {title}")
        elif title:
            _log(f"[YouTube] title: {title}")

    _log(f"[YouTube] ready: {path}")
    return path.resolve()
