from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

import boto3
import ffmpeg
import numpy as np
from dotenv import load_dotenv
from faster_whisper import WhisperModel

_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH if _ENV_PATH.exists() else None, override=True)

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


def _get_whisper_model() -> WhisperModel:
    global _whisper_model
    if _whisper_model is None:
        model_size = os.getenv("WHISPER_MODEL_SIZE") or DEFAULT_WHISPER_MODEL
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

    s3_client = boto3.client("s3", region_name=region)
    s3_client.upload_file(str(path), bucket, s3_key)
    return bucket, s3_key


def _extract_audio_array(video_path: Path, sample_rate: int = 16000) -> np.ndarray:
    """Decode audio from a video file into a 16 kHz mono float32 numpy array."""
    try:
        out, _ = (
            ffmpeg.input(str(video_path))
            .output("pipe:", format="f32le", acodec="pcm_f32le", ac=1, ar=sample_rate)
            .run(capture_stdout=True, capture_stderr=True)
        )
    except ffmpeg.Error as exc:
        stderr = exc.stderr.decode("utf-8", errors="replace") if exc.stderr else str(exc)
        raise RuntimeError(f"Failed to decode audio from '{video_path}': {stderr}") from exc
    return np.frombuffer(out, np.float32)


def transcribe_video(video_path: str | Path) -> list[dict[str, Any]]:
    """Upload video to S3 (videos/) and transcribe locally via faster-whisper with word timestamps."""
    path = Path(video_path)
    upload_video_to_s3(path, s3_prefix="videos")

    audio = _extract_audio_array(path)
    model = _get_whisper_model()
    segments, _info = model.transcribe(
        audio,
        task="transcribe",
        word_timestamps=True,
        vad_filter=True,
    )

    words: list[dict[str, Any]] = []
    for segment in segments:
        for word_info in segment.words or []:
            text = (word_info.word or "").strip()
            if not text:
                continue
            words.append(
                {
                    "word": text,
                    "start_time": round(float(word_info.start), 3),
                    "end_time": round(float(word_info.end), 3),
                }
            )
    return words
