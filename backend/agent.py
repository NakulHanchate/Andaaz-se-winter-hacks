from __future__ import annotations

import json
import logging
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import boto3
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from strands import Agent, tool
from strands.models import BedrockModel

_BACKEND_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _BACKEND_DIR.parent
_ENV_PATH = _PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=_ENV_PATH if _ENV_PATH.exists() else None, override=True)

if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from transcribe_service import transcribe_video as _transcribe_video  # noqa: E402
from video_service import extract_and_upload_frames as _extract_and_upload_frames  # noqa: E402
from vision_service import estimate_measurement as _estimate_measurement  # noqa: E402

BEDROCK_REGION = "us-east-1"
BEDROCK_MODEL_ID = "us.amazon.nova-pro-v1:0"

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

_S3_URL_TO_LOCAL_PATH: dict[str, str] = {}
_PROGRESS_CALLBACK: Callable[[str, str], None] | None = None
_RUN_TRACE: dict[str, Any] | None = None


def _new_trace() -> dict[str, Any]:
    return {
        "transcribe_video": {"status": "pending", "word_count": 0, "duration_seconds": 0.0},
        "detect_vague_cues": {"status": "pending", "cue_count": 0, "timestamps": [], "cues": []},
        "extract_and_upload_frames": {"status": "pending", "frame_count": 0, "timestamps": []},
        "estimate_measurement_from_frames": {"status": "pending", "estimate_count": 0, "confidences": [], "avg_confidence": 0},
    }


def _emit_progress(stage: str, message: str) -> None:
    if _PROGRESS_CALLBACK is not None:
        try:
            _PROGRESS_CALLBACK(stage, message)
        except Exception:
            logger.debug("Progress callback failed for stage '%s'", stage, exc_info=True)


class IngredientItem(BaseModel):
    name: str = Field(description="Standardized English ingredient name (e.g., cooking oil, salt)")
    vague_cue: str = Field(description="Exact vague measurement cue from the transcript")
    timestamp: float = Field(description="Timestamp in seconds where the cue occurs")
    estimated_quantity: str = Field(description="Standardized measurement estimate (e.g., 1 tbsp, 1/2 tsp, 15 ml)")
    confidence: int = Field(ge=0, le=100, description="Visual estimation confidence score (0-100)")
    reasoning: str = Field(description="Short visual reasoning note explaining the estimate")
    frame_urls: list[str] = Field(description="S3 URLs for the extracted t-2, t, t+2 frames")


class RecipeOutput(BaseModel):
    title: str = Field(description="Concise, appetizing English recipe title")
    ingredients: list[IngredientItem] = Field(description="List of standardized ingredients with visual estimates")
    steps: list[str] = Field(description="Clear, numbered-style cooking steps using the standardized measurements")


def _extract_json_value(text: str) -> Any:
    """Parse a JSON array or object from model output, tolerating markdown code fences."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    for pattern in (r"\[[\s\S]*\]", r"\{[\s\S]*\}"):
        match = re.search(pattern, cleaned)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                continue

    raise ValueError(f"Could not parse JSON from model response: {text!r}")


def _format_transcript_lines(transcript: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for item in transcript:
        word = str(item.get("word", "")).strip()
        if not word:
            continue
        start = float(item.get("start_time", 0.0))
        end = float(item.get("end_time", start))
        lines.append(f"[{start:.2f}s - {end:.2f}s] {word}")
    return "\n".join(lines)


@tool
def transcribe_video(video_path: str) -> list[dict[str, Any]]:
    """Upload a local video to S3 and transcribe it into timestamped words.

    Args:
        video_path: Path to the local .mp4 video file.

    Returns:
        List of dicts with keys 'word', 'start_time', and 'end_time'.
    """
    _emit_progress("transcribing", "Uploading video to S3 and transcribing audio with word timestamps...")
    try:
        words = _transcribe_video(video_path)
    except Exception as exc:
        logger.exception("transcribe_video tool failed for '%s'", video_path)
        if _RUN_TRACE is not None:
            _RUN_TRACE["transcribe_video"] = {
                "status": "error",
                "word_count": 0,
                "duration_seconds": 0.0,
                "error": str(exc),
            }
        raise
    if _RUN_TRACE is not None:
        max_end = max((float(w.get("end_time", 0.0)) for w in words), default=0.0)
        _RUN_TRACE["transcribe_video"] = {
            "status": "completed",
            "word_count": len(words),
            "duration_seconds": round(max_end, 2),
        }
    return words


@tool
def detect_vague_cues(transcript: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Use Amazon Bedrock Nova Pro to find vague cooking measurement cues in a timestamped transcript.

    Handles Devanagari Hindi, Hinglish, English, and minor Whisper transcription typos
    (such as 'तोड़ा सा' for 'थोड़ा सा' or 'आन्दास से' for 'अंदाज़ से').

    Args:
        transcript: List of timestamped word dicts with 'word', 'start_time', and 'end_time'.

    Returns:
        List of dicts, each with 'vague_cue', 'ingredient', 'timestamp', and 'context'.
    """
    if isinstance(transcript, str):
        transcript = json.loads(transcript)

    _emit_progress("detecting", "Detecting vague Hindi/Hinglish/English cooking cues with Bedrock Nova Pro...")
    formatted = _format_transcript_lines(transcript)
    if not formatted:
        return []

    prompt = (
        "You are an expert multilingual Indian cooking transcript analyzer.\n"
        "Analyze the timestamped word-by-word transcript below. It may contain Devanagari Hindi, Hinglish, "
        "English, or minor speech-to-text typos (for example, 'तोड़ा सा' instead of 'थोड़ा सा', or 'आन्दास से' "
        "instead of 'अंदाज़ से').\n\n"
        "Identify every vague/unstandardized ingredient measurement cue (examples: 'थोड़ा सा / thoda sa / a little', "
        "'अंदाज़ से / andaaz se / eyeball it', 'स्वादानुसार / to taste', 'एक चुटकी / a pinch', 'mutthi bhar', "
        "'splash of', 'some', 'as needed').\n\n"
        "For each cue, determine:\n"
        "- vague_cue: the exact phrase from the transcript (preserving original script)\n"
        "- ingredient: the ingredient being added (clean English name)\n"
        "- timestamp: the float start_time (in seconds) of the cue or the action/pouring moment\n"
        "- context: the full surrounding phrase/clause from the transcript\n\n"
        "Respond ONLY with a valid JSON array (no extra text). Example format:\n"
        '[{"vague_cue": "तोड़ा सा", "ingredient": "cooking oil", "timestamp": 1.3, '
        '"context": "सब से पहले, तोड़ा सा तेल डाल देते हैं"}]\n\n'
        f"Transcript:\n{formatted}"
    )

    client = boto3.client("bedrock-runtime", region_name=BEDROCK_REGION)
    response = client.converse(
        modelId=BEDROCK_MODEL_ID,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"temperature": 0.1, "maxTokens": 800},
    )

    output_blocks = response.get("output", {}).get("message", {}).get("content", [])
    raw_text = "".join(block.get("text", "") for block in output_blocks if "text" in block)
    parsed = _extract_json_value(raw_text)
    if not isinstance(parsed, list):
        raise ValueError(f"Expected a JSON array of vague cues, got: {parsed!r}")

    cues: list[dict[str, Any]] = []
    for entry in parsed:
        if not isinstance(entry, dict):
            continue
        cues.append(
            {
                "vague_cue": str(entry.get("vague_cue", "")).strip(),
                "ingredient": str(entry.get("ingredient", "")).strip(),
                "timestamp": round(float(entry.get("timestamp", 0.0)), 3),
                "context": str(entry.get("context", "")).strip(),
            }
        )
    if _RUN_TRACE is not None:
        _RUN_TRACE["detect_vague_cues"] = {
            "status": "completed",
            "cue_count": len(cues),
            "timestamps": [c["timestamp"] for c in cues],
            "cues": [c["vague_cue"] for c in cues],
        }
    return cues


@tool
def extract_and_upload_frames(video_path: str, timestamp: float) -> dict[str, Any]:
    """Extract .jpg frames at t-2, t, and t+2 seconds from a local video and upload them to S3.

    Args:
        video_path: Path to the local .mp4 video file.
        timestamp: Cue timestamp t in seconds.

    Returns:
        Dict with:
          - 'local_frame_paths_for_vision': local .jpg file paths in (t-2, t, t+2) order to pass to estimate_measurement_from_frames
          - 's3_frame_urls_for_recipe_output': S3 URLs to put in the final recipe JSON's frame_urls field
          - 'frames': full list of frame dicts ('label', 'timestamp', 'local_path', 's3_key', 's3_url')
    """
    _emit_progress(
        "extracting",
        f"Extracting & uploading frames at t={float(timestamp):.2f}s (t-2, t, t+2)...",
    )
    frames = _extract_and_upload_frames(video_path, t=float(timestamp))
    for frame in frames:
        _S3_URL_TO_LOCAL_PATH[frame["s3_url"]] = frame["local_path"]
    if _RUN_TRACE is not None:
        entry = _RUN_TRACE["extract_and_upload_frames"]
        entry["status"] = "completed"
        entry["frame_count"] += len(frames)
        entry["timestamps"].append(round(float(timestamp), 3))
    return {
        "local_frame_paths_for_vision": [f["local_path"] for f in frames],
        "s3_frame_urls_for_recipe_output": [f["s3_url"] for f in frames],
        "frames": frames,
    }


@tool
def estimate_measurement_from_frames(
    frame_paths: list[str],
    vague_phrase: str,
    transcript_context: str = "",
) -> dict[str, Any]:
    """Use Amazon Bedrock Nova Pro vision to estimate the standardized quantity from local frames.

    Args:
        frame_paths: Local file paths (from 'local_frame_paths_for_vision') for the extracted frames (t-2, t, t+2).
        vague_phrase: The vague measurement cue spoken by the cook.
        transcript_context: Surrounding transcript context for the cue.

    Returns:
        Dict containing 'ingredient', 'estimated_quantity', 'confidence', and 'reasoning'.
    """
    if isinstance(frame_paths, str):
        frame_paths = json.loads(frame_paths)
    _emit_progress(
        "estimating",
        f'Estimating measurement for "{vague_phrase}" with Bedrock Nova Pro vision...',
    )
    resolved_paths = [_S3_URL_TO_LOCAL_PATH.get(p, p) for p in frame_paths]
    estimate = _estimate_measurement(
        frame_paths=resolved_paths,
        vague_phrase=vague_phrase,
        transcript_context=transcript_context,
    )
    if _RUN_TRACE is not None:
        entry = _RUN_TRACE["estimate_measurement_from_frames"]
        entry["status"] = "completed"
        entry["estimate_count"] += 1
        entry["confidences"].append(int(estimate.get("confidence", 0)))
        entry["avg_confidence"] = round(sum(entry["confidences"]) / len(entry["confidences"]))
    return estimate


SYSTEM_PROMPT = """You are Andaaz-Se, an expert culinary AI agent that converts cooking videos with vague Indian/Hinglish/English measurements into standardized, precise recipes.

Follow this exact workflow using your tools:
1. Call `transcribe_video` with the provided local video path to get the timestamped word list.
2. Call `detect_vague_cues` with that exact timestamped transcript to find every vague measurement cue, its ingredient, timestamp, and surrounding context.
3. For EACH detected vague cue:
   a. Call `extract_and_upload_frames` using the local video path and that cue's `timestamp`.
   b. Call `estimate_measurement_from_frames` using `local_frame_paths_for_vision` (NOT S3 URLs!), the `vague_cue` as `vague_phrase`, and the cue's `context` as `transcript_context`.
4. After processing ALL vague cues, produce the final structured recipe JSON matching the required schema:
   - `title`: concise English title describing the dish/technique shown
   - `ingredients`: one entry per detected ingredient with:
     - `name`: standardized ingredient name from the vision estimate
     - `vague_cue`: exact vague phrase from the transcript
     - `timestamp`: numeric timestamp in seconds
     - `estimated_quantity`: exact standardized measurement from the vision estimate
     - `confidence`: integer 0-100 from the vision estimate
     - `reasoning`: concise visual reasoning note from the vision estimate
     - `frame_urls`: `s3_frame_urls_for_recipe_output` returned by `extract_and_upload_frames` (NEVER local paths)
   - `steps`: clear, actionable English cooking steps incorporating the exact standardized measurements.

Never fabricate frame URLs or measurements—only use the exact values returned by your tools."""


def build_agent() -> Agent:
    model = BedrockModel(
        model_id=BEDROCK_MODEL_ID,
        region_name=BEDROCK_REGION,
        temperature=0.1,
    )
    return Agent(
        model=model,
        system_prompt=SYSTEM_PROMPT,
        tools=[
            transcribe_video,
            detect_vague_cues,
            extract_and_upload_frames,
            estimate_measurement_from_frames,
        ],
        structured_output_model=RecipeOutput,
    )


def standardize_recipe_with_trace(
    video_path: str | Path,
    on_progress: Callable[[str, str], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the Strands Agent pipeline and return (structured_recipe_dict, execution_trace)."""
    global _PROGRESS_CALLBACK, _RUN_TRACE
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    _S3_URL_TO_LOCAL_PATH.clear()
    prev_callback = _PROGRESS_CALLBACK
    prev_trace = _RUN_TRACE
    trace = _new_trace()
    _PROGRESS_CALLBACK = on_progress
    _RUN_TRACE = trace
    try:
        agent = build_agent()
        prompt = f"Standardize the recipe in this cooking video: {path}"
        result = agent(prompt)
    finally:
        _PROGRESS_CALLBACK = prev_callback
        _RUN_TRACE = prev_trace

    if getattr(result, "structured_output", None) is not None:
        recipe_dict = result.structured_output.model_dump()
    else:
        parsed = _extract_json_value(str(result))
        recipe_dict = RecipeOutput.model_validate(parsed).model_dump()

    return recipe_dict, trace


def standardize_recipe(
    video_path: str | Path,
    on_progress: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    """Run the Strands Agent pipeline on a local cooking video and return structured recipe JSON."""
    recipe_dict, _ = standardize_recipe_with_trace(video_path, on_progress=on_progress)
    return recipe_dict
