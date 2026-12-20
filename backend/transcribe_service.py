from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import uuid
import wave
from pathlib import Path
from typing import Any

import boto3
import numpy as np
from dotenv import load_dotenv
from faster_whisper import WhisperModel

_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH if _ENV_PATH.exists() else None, override=True)

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

DEFAULT_REGION = "ap-southeast-2"
DEFAULT_WHISPER_MODEL = "small"

_whisper_model: WhisperModel | None = None


def _get_aws_region() -> str:
    return os.getenv("AWS_DEFAULT_REGION") or DEFAULT_REGION


def _get_s3_bucket() -> str:
    bucket = os.getenv("S3_BUCKET_NAME")
    if not bucket:
        raise ValueError("S3_BUCKET_NAME environment variable is not set.")
    return bucket


def _find_ffmpeg_binary() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in (
        "/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg",
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
    ):
        if Path(candidate).is_file():
            return candidate
    raise FileNotFoundError(
        "ffmpeg binary not found on PATH or standard Homebrew locations."
    )


def _get_whisper_model() -> WhisperModel:
    global _whisper_model
    if _whisper_model is None:
        model_size = os.getenv("WHISPER_MODEL_SIZE") or DEFAULT_WHISPER_MODEL
        logger.info("Loading faster-whisper model '%s' (cpu, int8)...", model_size)
        _whisper_model = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _whisper_model


def upload_video_to_s3(video_path: str | Path, s3_prefix: str = "videos") -> tuple[str, str]:
    """Upload a local video file to S3 under `videos/` and return (bucket, s3_key)."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    bucket = _get_s3_bucket()
    region = _get_aws_region()
    unique_id = uuid.uuid4().hex[:8]
    s3_key = f"{s3_prefix.strip('/')}/{path.stem}_{unique_id}{path.suffix}"

    logger.info("Uploading '%s' to s3://%s/%s (region=%s)", path, bucket, s3_key, region)
    s3_client = boto3.client("s3", region_name=region)
    s3_client.upload_file(str(path), bucket, s3_key)
    return bucket, s3_key


def _extract_audio_array(video_path: Path, sample_rate: int = 16000) -> np.ndarray:
    """Extract audio with ffmpeg (-vn -acodec pcm_s16le -ar 16000 -ac 1) into float32 numpy array."""
    ffmpeg_bin = _find_ffmpeg_binary()
    wav_fd, wav_name = tempfile.mkstemp(prefix="andaaz_audio_", suffix=".wav")
    os.close(wav_fd)
    wav_path = Path(wav_name)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        str(wav_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed (exit {proc.returncode}) extracting audio from '{video_path}': {proc.stderr.strip()}"
            )
        if not wav_path.is_file() or wav_path.stat().st_size <= 44:
            raise RuntimeError(f"Extracted WAV audio is empty for '{video_path}'.")

        with wave.open(str(wav_path), "rb") as wf:
            raw_pcm = wf.readframes(wf.getnframes())
        if not raw_pcm:
            raise RuntimeError(f"No PCM audio frames found in '{video_path}'.")

        audio = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
        duration = len(audio) / float(sample_rate)
        logger.info("Extracted %.2fs mono 16kHz audio from '%s'", duration, video_path.name)
        return audio
    finally:
        if wav_path.exists():
            try:
                wav_path.unlink()
            except OSError:
                pass


def transcribe_video(video_path: str | Path) -> list[dict[str, Any]]:
    """Upload video to S3 (videos/) and transcribe locally via faster-whisper with word timestamps."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    upload_video_to_s3(path, s3_prefix="videos")

    audio = _extract_audio_array(path)
    model = _get_whisper_model()
    segments, info = model.transcribe(
        audio,
        task="transcribe",
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=False,
        beam_size=5,
        temperature=0.0,
    )

    words: list[dict[str, Any]] = []
    for segment in segments:
        for word_info in segment.words or []:
            text = (word_info.word or "").replace("\ufffd", "").strip()
            if not text:
                continue
            words.append(
                {
                    "word": text,
                    "start_time": round(float(word_info.start), 3),
                    "end_time": round(float(word_info.end), 3),
                }
            )

    logger.info(
        "Transcribed '%s': %d words (lang=%s, prob=%.2f)",
        path.name,
        len(words),
        getattr(info, "language", "unknown"),
        getattr(info, "language_probability", 0.0),
    )
    return words
