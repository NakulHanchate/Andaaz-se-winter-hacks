from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

import boto3
import ffmpeg
from dotenv import load_dotenv

_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH if _ENV_PATH.exists() else None, override=True)

DEFAULT_REGION = "ap-southeast-2"
FRAME_OFFSETS = (("t-2", -2.0), ("t", 0.0), ("t+2", 2.0))


def _get_aws_region() -> str:
    return os.getenv("AWS_DEFAULT_REGION") or DEFAULT_REGION


def _get_s3_bucket() -> str:
    bucket = os.getenv("S3_BUCKET_NAME")
    if not bucket:
        raise ValueError("S3_BUCKET_NAME environment variable is not set.")
    return bucket


def _probe_duration(video_path: Path) -> float | None:
    """Return video duration in seconds via ffprobe, or None if unavailable."""
    try:
        probe = ffmpeg.probe(str(video_path))
        duration_str = probe.get("format", {}).get("duration")
        return float(duration_str) if duration_str is not None else None
    except Exception:
        return None


def _clamp_timestamp(ts: float, duration: float | None) -> float:
    clamped = max(0.0, float(ts))
    if duration is not None and duration > 0.05:
        clamped = min(clamped, duration - 0.05)
    return round(clamped, 3)


def extract_and_upload_frames(
    video_path: str | Path,
    t: float,
    s3_prefix: str = "frames",
    output_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Extract .jpg frames at t-2, t, and t+2 seconds, keep local copies, and upload to S3 under `frames/`."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    bucket = _get_s3_bucket()
    region = _get_aws_region()
    duration = _probe_duration(path)
    s3_client = boto3.client("s3", region_name=region)
    run_id = uuid.uuid4().hex[:8]
    prefix = s3_prefix.strip("/")

    frames_dir = Path(output_dir) if output_dir is not None else Path(tempfile.gettempdir()) / "andaaz_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    uploaded_frames: list[dict[str, Any]] = []
    for label, offset in FRAME_OFFSETS:
        target_ts = _clamp_timestamp(float(t) + offset, duration)
        safe_label = label.replace("+", "plus").replace("-", "minus")
        local_jpg = frames_dir / f"{path.stem}_{safe_label}_{run_id}.jpg"

        try:
            (
                ffmpeg.input(str(path), ss=target_ts)
                .output(
                    str(local_jpg),
                    vframes=1,
                    format="image2",
                    vcodec="mjpeg",
                    **{"q:v": 2},
                )
                .overwrite_output()
                .run(capture_stdout=True, capture_stderr=True)
            )
        except ffmpeg.Error as exc:
            stderr = exc.stderr.decode("utf-8", errors="replace") if exc.stderr else str(exc)
            raise RuntimeError(
                f"Failed to extract frame '{label}' at {target_ts}s: {stderr}"
            ) from exc

        s3_key = f"{prefix}/{local_jpg.name}"
        s3_client.upload_file(
            str(local_jpg),
            bucket,
            s3_key,
            ExtraArgs={"ContentType": "image/jpeg"},
        )
        s3_url = f"https://{bucket}.s3.{region}.amazonaws.com/{s3_key}"
        uploaded_frames.append(
            {
                "label": label,
                "timestamp": target_ts,
                "local_path": str(local_jpg),
                "s3_key": s3_key,
                "s3_url": s3_url,
            }
        )

    return uploaded_frames
