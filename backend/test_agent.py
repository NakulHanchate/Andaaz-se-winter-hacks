from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

_BACKEND_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _BACKEND_DIR.parent
_ENV_PATH = _PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=_ENV_PATH if _ENV_PATH.exists() else None, override=True)

if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from agent import standardize_recipe  # noqa: E402


def _resolve_path(raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.is_file():
        return candidate
    root_candidate = _PROJECT_ROOT / raw_path
    if root_candidate.is_file():
        return root_candidate
    return candidate


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the Milestone 2 Andaaz-Se Strands Agent on a cooking video."
    )
    parser.add_argument(
        "--video",
        default="samples/test_clip.mp4",
        help="Path to local .mp4 video (default: samples/test_clip.mp4)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Output JSON path (default: samples/output_recipe.json for test_clip.mp4, "
            "or samples/<video_stem>_recipe.json for other clips)"
        ),
    )
    args = parser.parse_args()

    video_path = _resolve_path(args.video)
    if not video_path.is_file():
        print(f"Error: video file not found at '{video_path}'.", file=sys.stderr)
        return 1

    if args.output is not None:
        output_path = Path(args.output)
    elif video_path.name == "test_clip.mp4":
        output_path = Path("samples/output_recipe.json")
    else:
        output_path = Path("samples") / f"{video_path.stem}_recipe.json"

    if not output_path.is_absolute():
        output_path = _PROJECT_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Running Andaaz-Se Strands Agent on: {video_path}")
    recipe = standardize_recipe(video_path)

    formatted_json = json.dumps(recipe, indent=2, ensure_ascii=False)
    output_path.write_text(formatted_json + "\n", encoding="utf-8")

    print("\n=== Standardized Recipe JSON ===")
    print(formatted_json)
    print(f"\nSaved recipe JSON to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
