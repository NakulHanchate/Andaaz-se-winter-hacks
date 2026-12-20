from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import boto3
from dotenv import load_dotenv

_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH if _ENV_PATH.exists() else None, override=True)

BEDROCK_REGION = "us-east-1"
BEDROCK_MODEL_ID = "us.amazon.nova-pro-v1:0"


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating markdown code fences."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    brace_match = re.search(r"\{[\s\S]*\}", cleaned)
    if brace_match:
        parsed = json.loads(brace_match.group(0))
        if isinstance(parsed, dict):
            return parsed

    raise ValueError(f"Could not parse JSON object from Bedrock response: {text!r}")


def _clamp_confidence(value: Any) -> int:
    try:
        score = int(round(float(value)))
    except (TypeError, ValueError):
        return 50
    return max(0, min(100, score))


def estimate_measurement(
    frame_paths: list[str | Path],
    vague_phrase: str,
    transcript_context: str = "",
) -> dict[str, Any]:
    """Analyze local t-2, t, t+2 frames with Bedrock Nova Pro to estimate exact measurement."""
    valid_paths = [Path(p) for p in frame_paths]
    if not valid_paths:
        raise ValueError("At least one local frame path is required.")
    for path in valid_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Frame image not found: {path}")

    labels = ["t-2s (before)", "t (at cue)", "t+2s (after)"]
    content: list[dict[str, Any]] = []
    for idx, path in enumerate(valid_paths):
        label = labels[idx] if idx < len(labels) else f"frame {idx + 1}"
        content.append({"text": f"Frame {idx + 1} [{label}]:"})
        content.append(
            {
                "image": {
                    "format": "jpeg",
                    "source": {"bytes": path.read_bytes()},
                }
            }
        )

    prompt = (
        "You are an expert culinary computer-vision assistant standardizing Indian/Hinglish/English cooking videos.\n"
        f'The cook used a vague measurement phrase: "{vague_phrase}".\n'
    )
    if transcript_context.strip():
        prompt += f'Surrounding transcript context: "{transcript_context.strip()}".\n'

    prompt += (
        "Compare the frames (before, during, and after the cue) to visually inspect the utensil, stream/pour, "
        "pinch/spoonful, or amount added into the pan/bowl.\n"
        "Respond ONLY with a valid JSON object (no extra commentary) containing exactly these keys:\n"
        "{\n"
        '  "ingredient": "standardized English ingredient name (e.g., cooking oil, salt)",\n'
        '  "estimated_quantity": "exact standardized measurement (e.g., 1 tbsp, 1/2 tsp, 15 ml)",\n'
        '  "confidence": 75,\n'
        '  "reasoning": "one concise sentence describing the visual cue across the frames"\n'
        "}\n"
        "Confidence must be an integer between 0 and 100."
    )
    content.append({"text": prompt})

    client = boto3.client("bedrock-runtime", region_name=BEDROCK_REGION)
    response = client.converse(
        modelId=BEDROCK_MODEL_ID,
        messages=[{"role": "user", "content": content}],
        inferenceConfig={"temperature": 0.2, "maxTokens": 300},
    )

    output_blocks = response.get("output", {}).get("message", {}).get("content", [])
    raw_text = "".join(block.get("text", "") for block in output_blocks if "text" in block)
    parsed = _extract_json_object(raw_text)

    return {
        "ingredient": str(parsed.get("ingredient", "")).strip() or "unknown ingredient",
        "estimated_quantity": str(parsed.get("estimated_quantity", "")).strip() or "unknown",
        "confidence": _clamp_confidence(parsed.get("confidence", 50)),
        "reasoning": str(parsed.get("reasoning", "")).strip(),
    }
