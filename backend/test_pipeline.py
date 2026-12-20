from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ENV_PATH = _PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=_ENV_PATH if _ENV_PATH.exists() else None, override=True)

_BACKEND_DIR = Path(__file__).resolve().parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from transcribe_service import transcribe_video  # noqa: E402
from video_service import extract_and_upload_frames  # noqa: E402


def _resolve_video_path(raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.is_file():
        return candidate
    root_candidate = _PROJECT_ROOT / raw_path
    if root_candidate.is_file():
        return root_candidate
    return candidate


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Milestone 1 pipeline: Amazon Transcribe + ffmpeg frame extraction to S3."
    )
    parser.add_argument(
        "--video",
        default="samples/test_clip.mp4",
        help="Path to local .mp4 video (default: samples/test_clip.mp4)",
    )
    parser.add_argument(
        "--timestamp",
        "-t",
        type=float,
        default=None,
        help="Timestamp (in seconds) for frame extraction (default: first word timestamp or 2.0s)",
    )
    args = parser.parse_args()

    video_path = _resolve_video_path(args.video)
    if not video_path.is_file():
        print(f"Error: video file not found at '{video_path}'.", file=sys.stderr)
        print("Place a test clip at 'samples/test_clip.mp4' or pass --video <path>.", file=sys.stderr)
        return 1

    print(f"Running transcription on: {video_path}")
    words = transcribe_video(video_path)

    print("\n=== Timestamped Transcript ===")
    if not words:
        print("(No pronunciation words returned.)")
    else:
        for entry in words:
            print(f"[{entry['start_time']:.2f}s - {entry['end_time']:.2f}s] {entry['word']}")

    target_t = args.timestamp
    if target_t is None:
        target_t = words[0]["start_time"] if words else 2.0

    print(f"\nExtracting frames at t={target_t:.2f}s (t-2, t, t+2)...")
    frames = extract_and_upload_frames(video_path, t=target_t)

    print("\n=== Test Frame S3 URL ===")
    if frames:
        center_frame = next((f for f in frames if f["label"] == "t"), frames[0])
        print(center_frame["s3_url"])
    else:
        print("(No frames uploaded.)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
