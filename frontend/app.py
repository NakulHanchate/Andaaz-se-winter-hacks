from __future__ import annotations

import html
import json
import os
import queue
import re
import sys
import tempfile
import threading
import time
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import boto3
import streamlit as st
from dotenv import load_dotenv

_FRONTEND_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _FRONTEND_DIR.parent
_BACKEND_DIR = _PROJECT_ROOT / "backend"
_ENV_PATH = _PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=_ENV_PATH if _ENV_PATH.exists() else None, override=True)

if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))


def _inject_streamlit_secrets_to_env() -> None:
    """Populate AWS/app env vars from st.secrets when running on Streamlit Community Cloud."""
    secret_keys = (
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_DEFAULT_REGION",
        "S3_BUCKET_NAME",
        "WHISPER_MODEL_SIZE",
    )
    try:
        secrets_obj = st.secrets
        aws_section = secrets_obj.get("aws") if hasattr(secrets_obj, "get") else None
        for key in secret_keys:
            if os.getenv(key):
                continue
            val = None
            if hasattr(secrets_obj, "get"):
                val = secrets_obj.get(key)
            if val is None and key == "S3_BUCKET_NAME" and hasattr(secrets_obj, "get"):
                val = secrets_obj.get("S3_BUCKET")
            if val is None and isinstance(aws_section, dict):
                val = aws_section.get(key)
                if val is None and key == "S3_BUCKET_NAME":
                    val = aws_section.get("S3_BUCKET")
            if val:
                os.environ[key] = str(val)
    except Exception:
        # Local runs without .streamlit/secrets.toml safely fall back to .env / env vars.
        pass


def _has_aws_credentials() -> bool:
    return bool(os.getenv("AWS_ACCESS_KEY_ID") and os.getenv("AWS_SECRET_ACCESS_KEY"))


_inject_streamlit_secrets_to_env()

SAMPLES_DIR = _PROJECT_ROOT / "samples"
DEMO_VIDEO_PATH = SAMPLES_DIR / "test_clip.mp4"
DEMO_RECIPE_PATH = SAMPLES_DIR / "output_recipe.json"
LOCAL_FRAMES_DIR = Path(tempfile.gettempdir()) / "andaaz_frames"
DEFAULT_S3_REGION = os.getenv("AWS_DEFAULT_REGION") or "ap-southeast-2"

PIPELINE_STAGES = [
    ("transcribing", "1. Transcribing"),
    ("detecting", "2. Detecting vague cues"),
    ("extracting", "3. Extracting frames"),
    ("estimating", "4. Estimating measurements with Nova Pro"),
]


st.set_page_config(
    page_title="Andaaz-se",
    page_icon="🍳",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.hero-wrap {
    padding: 1.5rem 1.8rem;
    border-radius: 16px;
    border: 1px solid rgba(245, 124, 0, 0.28);
    background: linear-gradient(135deg, rgba(255, 152, 0, 0.14) 0%, rgba(230, 81, 0, 0.06) 55%, rgba(255, 248, 225, 0.03) 100%);
    margin-bottom: 1.4rem;
}
.hero-title {
    font-size: 2.35rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0 0 0.35rem 0;
    line-height: 1.15;
}
.hero-subtitle {
    font-size: 1.05rem;
    opacity: 0.88;
    margin: 0 0 0.85rem 0;
    line-height: 1.45;
}
.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
}
.tech-pill {
    display: inline-block;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    border: 1px solid rgba(245, 124, 0, 0.32);
    background: rgba(245, 124, 0, 0.10);
}
.section-heading {
    font-size: 1.28rem;
    font-weight: 700;
    margin: 1.35rem 0 0.65rem 0;
    letter-spacing: -0.01em;
}
.metric-card {
    padding: 0.9rem 1.1rem;
    border-radius: 12px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: rgba(128, 128, 128, 0.05);
}
.metric-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    opacity: 0.7;
    margin-bottom: 0.2rem;
}
.metric-value {
    font-size: 1.55rem;
    font-weight: 800;
    line-height: 1.1;
}
.ingredients-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid rgba(128, 128, 128, 0.24);
    margin: 0.4rem 0 1.2rem 0;
    font-size: 0.95rem;
}
.ingredients-table th {
    text-align: left;
    padding: 0.75rem 0.95rem;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    background: rgba(245, 124, 0, 0.12);
    border-bottom: 1px solid rgba(128, 128, 128, 0.24);
}
.ingredients-table td {
    padding: 0.8rem 0.95rem;
    border-bottom: 1px solid rgba(128, 128, 128, 0.16);
    vertical-align: middle;
}
.ingredients-table tr:last-child td {
    border-bottom: none;
}
.qty-pill {
    display: inline-block;
    padding: 0.24rem 0.7rem;
    border-radius: 999px;
    font-weight: 700;
    color: #fff;
    background: linear-gradient(135deg, #F57C00, #E65100);
    font-size: 0.9rem;
    white-space: nowrap;
}
.conf-badge {
    display: inline-block;
    padding: 0.22rem 0.62rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.82rem;
    white-space: nowrap;
}
.conf-high {
    background: rgba(46, 125, 50, 0.16);
    color: #2E7D32;
    border: 1px solid rgba(46, 125, 50, 0.35);
}
.conf-med {
    background: rgba(239, 108, 0, 0.16);
    color: #EF6C00;
    border: 1px solid rgba(239, 108, 0, 0.35);
}
.conf-low {
    background: rgba(198, 40, 40, 0.16);
    color: #C62828;
    border: 1px solid rgba(198, 40, 40, 0.35);
}
.cue-chip {
    display: inline-block;
    padding: 0.18rem 0.55rem;
    border-radius: 6px;
    background: rgba(128, 128, 128, 0.12);
    font-weight: 600;
}
.reasoning-box {
    margin-top: 0.65rem;
    padding: 0.75rem 0.95rem;
    border-radius: 10px;
    border-left: 3px solid #F57C00;
    background: rgba(245, 124, 0, 0.07);
    font-size: 0.92rem;
    line-height: 1.45;
}
.step-card {
    display: flex;
    gap: 0.85rem;
    align-items: flex-start;
    padding: 0.8rem 1rem;
    border-radius: 12px;
    border: 1px solid rgba(128, 128, 128, 0.2);
    background: rgba(128, 128, 128, 0.04);
    margin-bottom: 0.55rem;
}
.step-num {
    min-width: 28px;
    height: 28px;
    border-radius: 50%;
    background: linear-gradient(135deg, #F57C00, #E65100);
    color: #fff;
    font-weight: 700;
    font-size: 0.85rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.step-text {
    font-size: 0.98rem;
    line-height: 1.5;
    padding-top: 0.15rem;
}
.recipe-title-bar {
    padding: 1rem 1.25rem;
    border-radius: 14px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: rgba(128, 128, 128, 0.05);
    margin-bottom: 0.9rem;
}
.recipe-title-text {
    font-size: 1.65rem;
    font-weight: 800;
    margin: 0;
}
.recipe-badge {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #F57C00;
    margin-bottom: 0.2rem;
}
.bva-panel-before {
    padding: 0.95rem 1.1rem;
    border-radius: 12px;
    border: 1px solid rgba(230, 81, 0, 0.28);
    background: rgba(239, 83, 80, 0.06);
    height: 100%;
}
.bva-panel-after {
    padding: 0.95rem 1.1rem;
    border-radius: 12px;
    border: 1px solid rgba(46, 125, 50, 0.30);
    background: rgba(46, 125, 50, 0.06);
    height: 100%;
}
.bva-header {
    font-size: 0.92rem;
    font-weight: 700;
    margin-bottom: 0.7rem;
}
.bva-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.6rem;
    padding: 0.42rem 0;
    border-bottom: 1px dashed rgba(128, 128, 128, 0.2);
}
.bva-row:last-child {
    border-bottom: none;
    padding-bottom: 0;
}
.bva-pill-before {
    display: inline-block;
    padding: 0.25rem 0.72rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.9rem;
    color: #fff;
    background: linear-gradient(135deg, #FF7043, #D84315);
}
.bva-pill-after {
    display: inline-block;
    padding: 0.25rem 0.72rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.9rem;
    color: #fff;
    background: linear-gradient(135deg, #43A047, #2E7D32);
}
.bva-ts {
    font-size: 0.82rem;
    opacity: 0.78;
    font-family: monospace;
    white-space: nowrap;
}
.trace-step {
    display: flex;
    align-items: flex-start;
    gap: 0.75rem;
    padding: 0.7rem 0.9rem;
    border-radius: 10px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: rgba(128, 128, 128, 0.04);
    margin-bottom: 0.55rem;
}
.trace-step:last-child {
    margin-bottom: 0;
}
.trace-check {
    width: 24px;
    height: 24px;
    border-radius: 50%;
    background: rgba(46, 125, 50, 0.16);
    color: #2E7D32;
    border: 1px solid rgba(46, 125, 50, 0.35);
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 0.85rem;
    flex-shrink: 0;
}
.trace-title {
    font-weight: 700;
    font-size: 0.95rem;
    margin-bottom: 0.18rem;
}
.trace-detail {
    font-size: 0.88rem;
    opacity: 0.86;
    line-height: 1.4;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _confidence_badge_html(score: int) -> str:
    safe_score = max(0, min(100, int(score)))
    if safe_score >= 75:
        css_cls = "conf-high"
        label = "High"
    elif safe_score >= 50:
        css_cls = "conf-med"
        label = "Medium"
    else:
        css_cls = "conf-low"
        label = "Low"
    return f'<span class="conf-badge {css_cls}">{safe_score}% · {label}</span>'


def _parse_s3_location(url_or_uri: str) -> tuple[str, str, str] | None:
    """Return (bucket, key, region) for S3 HTTPS URLs or s3:// URIs."""
    if url_or_uri.startswith("s3://"):
        parsed = urlparse(url_or_uri)
        bucket = parsed.netloc
        key = unquote(parsed.path.lstrip("/"))
        if bucket and key:
            return bucket, key, DEFAULT_S3_REGION
        return None

    parsed = urlparse(url_or_uri)
    host = parsed.netloc
    key = unquote(parsed.path.lstrip("/"))
    if not host or not key:
        return None

    regional_match = re.match(r"^([^.]+)\.s3[.-]([a-z0-9-]+)\.amazonaws\.com$", host)
    if regional_match:
        return regional_match.group(1), key, regional_match.group(2)

    global_match = re.match(r"^([^.]+)\.s3\.amazonaws\.com$", host)
    if global_match:
        return global_match.group(1), key, DEFAULT_S3_REGION

    return None


@st.cache_data(ttl=1800, show_spinner=False)
def _generate_presigned_url(bucket: str, key: str, region: str) -> str | None:
    if not _has_aws_credentials():
        return None
    try:
        s3_client = boto3.client("s3", region_name=region)
        return s3_client.generate_presigned_url(
            "get_object",
            Params={"Bucket": bucket, "Key": key},
            ExpiresIn=3600,
        )
    except Exception:
        return None


def _resolve_frame_source(frame_ref: str) -> tuple[str | None, str]:
    """Resolve a frame URL/path to a renderable source (presigned S3 URL or local path)."""
    candidate = Path(frame_ref)
    if candidate.is_file():
        return str(candidate), "local"

    s3_info = _parse_s3_location(frame_ref)
    if s3_info:
        bucket, key, region = s3_info
        presigned = _generate_presigned_url(bucket, key, region)
        if presigned:
            return presigned, "s3"

        for fallback_dir in (LOCAL_FRAMES_DIR, SAMPLES_DIR / "frames"):
            local_fallback = fallback_dir / Path(key).name
            if local_fallback.is_file():
                return str(local_fallback), "local"

    return None, "missing"


_DRY_INGREDIENT_KEYWORDS = (
    "salt",
    "namak",
    "sugar",
    "cheeni",
    "jaggery",
    "gur",
    "spice",
    "spices",
    "masala",
    "powder",
    "turmeric",
    "haldi",
    "chili",
    "chilli",
    "mirch",
    "cumin",
    "jeera",
    "coriander",
    "dhaniya",
    "pepper",
    "flour",
    "atta",
    "maida",
    "besan",
    "cardamom",
    "elaichi",
    "cinnamon",
    "clove",
    "mustard",
    "rai",
    "hing",
    "asafoetida",
    "baking",
    "cornstarch",
    "seasoning",
    "paprika",
    "oregano",
    "herb",
    "seeds",
    "rice",
    "dal",
    "lentil",
)

_UNICODE_FRACTIONS = {
    "½": "1/2",
    "⅓": "1/3",
    "⅔": "2/3",
    "¼": "1/4",
    "¾": "3/4",
    "⅛": "1/8",
    "⅜": "3/8",
    "⅝": "5/8",
    "⅞": "7/8",
}

_METRIC_CONVERSIONS: dict[str, tuple[float, str, str]] = {
    "tbsp": (15.0, "ml", "g"),
    "tbs": (15.0, "ml", "g"),
    "tablespoon": (15.0, "ml", "g"),
    "tablespoons": (15.0, "ml", "g"),
    "tsp": (5.0, "ml", "g"),
    "teaspoon": (5.0, "ml", "g"),
    "teaspoons": (5.0, "ml", "g"),
    "cup": (240.0, "ml", "g"),
    "cups": (240.0, "ml", "g"),
    "fl oz": (30.0, "ml", "ml"),
    "oz": (28.35, "g", "g"),
    "ounce": (28.35, "g", "g"),
    "ounces": (28.35, "g", "g"),
    "lb": (454.0, "g", "g"),
    "lbs": (454.0, "g", "g"),
    "pound": (454.0, "g", "g"),
    "pounds": (454.0, "g", "g"),
    "ml": (1.0, "ml", "ml"),
    "milliliter": (1.0, "ml", "ml"),
    "milliliters": (1.0, "ml", "ml"),
    "millilitre": (1.0, "ml", "ml"),
    "millilitres": (1.0, "ml", "ml"),
    "l": (1000.0, "ml", "ml"),
    "liter": (1000.0, "ml", "ml"),
    "liters": (1000.0, "ml", "ml"),
    "litre": (1000.0, "ml", "ml"),
    "litres": (1000.0, "ml", "ml"),
    "g": (1.0, "g", "g"),
    "gram": (1.0, "g", "g"),
    "grams": (1.0, "g", "g"),
    "kg": (1000.0, "g", "g"),
    "kilogram": (1000.0, "g", "g"),
    "kilograms": (1000.0, "g", "g"),
}


def _is_dry_ingredient(ingredient_name: str) -> bool:
    lowered = ingredient_name.lower()
    return any(kw in lowered for kw in _DRY_INGREDIENT_KEYWORDS)


def _parse_number_token(token: str) -> float | None:
    cleaned = token.strip()
    if not cleaned:
        return None
    try:
        if " " in cleaned and "/" in cleaned:
            whole_part, frac_part = cleaned.split(None, 1)
            return float(whole_part) + float(Fraction(frac_part))
        if "/" in cleaned:
            return float(Fraction(cleaned))
        return float(cleaned)
    except (ValueError, ZeroDivisionError):
        return None


def _format_scaled_number(value: float) -> str:
    if abs(value - round(value)) < 1e-6:
        return str(int(round(value)))
    rounded = round(value, 2)
    text = f"{rounded:.2f}".rstrip("0").rstrip(".")
    return text


def _scale_and_convert_quantity(
    raw_qty: str,
    ingredient_name: str,
    multiplier: int | float,
    unit_system: str,
) -> str:
    """Scale numeric or range quantities and optionally convert to Metric (ml/g)."""
    original = str(raw_qty or "").strip()
    if not original:
        return ""

    normalized = original
    for uni, ascii_frac in _UNICODE_FRACTIONS.items():
        normalized = normalized.replace(uni, f" {ascii_frac}" if normalized[0] != uni else ascii_frac)
    normalized = re.sub(r"\s+", " ", normalized).strip()

    num_pat = r"(?:\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?)"
    range_match = re.match(
        rf"^\s*({num_pat})\s*([-–—]|to)\s*({num_pat})(?:\s+(.*))?$",
        normalized,
        flags=re.IGNORECASE,
    )
    single_match = re.match(
        rf"^\s*({num_pat})(?:\s+(.*))?$",
        normalized,
        flags=re.IGNORECASE,
    )

    if range_match:
        low = _parse_number_token(range_match.group(1))
        sep = range_match.group(2)
        high = _parse_number_token(range_match.group(3))
        unit_rest = (range_match.group(4) or "").strip()
        if low is None or high is None:
            return original
        values = [low * float(multiplier), high * float(multiplier)]
        sep_str = " to " if sep.lower() == "to" else sep
    elif single_match:
        val = _parse_number_token(single_match.group(1))
        unit_rest = (single_match.group(2) or "").strip()
        if val is None:
            return original
        values = [val * float(multiplier)]
        sep_str = ""
    else:
        return original

    out_unit = unit_rest
    if unit_system == "Metric" and unit_rest:
        unit_parts = unit_rest.split(None, 1)
        first_token = unit_parts[0].lower().rstrip(".")
        two_token = unit_rest.lower().rstrip(".")
        conv = _METRIC_CONVERSIONS.get(two_token) or _METRIC_CONVERSIONS.get(first_token)
        if conv is not None:
            factor, liquid_unit, dry_unit = conv
            target_unit = dry_unit if _is_dry_ingredient(ingredient_name) else liquid_unit
            values = [v * factor for v in values]
            remainder = "" if two_token in _METRIC_CONVERSIONS else (unit_parts[1] if len(unit_parts) > 1 else "")
            out_unit = f"{target_unit} {remainder}".strip() if remainder else target_unit

    formatted_nums = [_format_scaled_number(v) for v in values]
    num_str = sep_str.join(formatted_nums) if len(formatted_nums) == 2 else formatted_nums[0]
    return f"{num_str} {out_unit}".strip() if out_unit else num_str


def _format_recipe_markdown(
    recipe: dict[str, Any],
    multiplier: int = 1,
    unit_system: str = "Kitchen Units",
) -> str:
    title = recipe.get("title", "Standardized Recipe")
    ingredients = recipe.get("ingredients", [])
    steps = recipe.get("steps", [])

    scale_note = f" · Servings: {multiplier}x · Units: {unit_system}"
    lines = [
        f"# {title}",
        "",
        f"*Standardized with Andaaz-se (AWS Bedrock Nova Pro & Strands Agents){scale_note}*",
        "",
        "## Standardized Ingredients",
        "",
        "| Ingredient | Original Vague Cue | Timestamp | Estimated Quantity | Confidence | Visual Reasoning |",
        "| :--- | :--- | :---: | :--- | :---: | :--- |",
    ]
    for ing in ingredients:
        name = str(ing.get("name", "")).title()
        cue = str(ing.get("vague_cue", ""))
        ts = float(ing.get("timestamp", 0.0))
        qty = _scale_and_convert_quantity(
            str(ing.get("estimated_quantity", "")),
            str(ing.get("name", "")),
            multiplier,
            unit_system,
        )
        conf = int(ing.get("confidence", 0))
        reasoning = str(ing.get("reasoning", "")).replace("|", "\\|")
        lines.append(f"| **{name}** | `{cue}` | {ts:.2f}s | **{qty}** | {conf}% | {reasoning} |")

    lines.extend(["", "## Instructions", ""])
    for idx, step in enumerate(steps, start=1):
        lines.append(f"{idx}. {step}")

    lines.append("")
    return "\n".join(lines)


def _render_hero() -> None:
    st.markdown(
        """
        <div class="hero-wrap">
            <div class="hero-title">🍳 Andaaz-se</div>
            <div class="hero-subtitle">
                Turn vague Hindi/Hinglish cooking cues into exact, standardized recipes using
                <strong>AWS Bedrock Nova Pro</strong> &amp; <strong>Strands Agents</strong>.
            </div>
            <div class="pill-row">
                <span class="tech-pill">faster-whisper</span>
                <span class="tech-pill">Amazon S3</span>
                <span class="tech-pill">Bedrock Nova Pro (us-east-1)</span>
                <span class="tech-pill">Strands Agents</span>
                <span class="tech-pill">ffmpeg-python</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _build_fallback_trace(recipe: dict[str, Any]) -> dict[str, Any]:
    """Derive a clean Strands execution trace when loading static demo JSON."""
    ingredients: list[dict[str, Any]] = recipe.get("ingredients") or []
    timestamps = [round(float(i.get("timestamp", 0.0)), 2) for i in ingredients]
    cues = [str(i.get("vague_cue", "")) for i in ingredients if i.get("vague_cue")]
    frame_count = sum(len(i.get("frame_urls") or []) for i in ingredients)
    confidences = [int(i.get("confidence", 0)) for i in ingredients]
    avg_conf = round(sum(confidences) / len(confidences)) if confidences else 0
    return {
        "transcribe_video": {"status": "completed", "word_count": None, "duration_seconds": None},
        "detect_vague_cues": {
            "status": "completed",
            "cue_count": len(ingredients),
            "timestamps": timestamps,
            "cues": cues,
        },
        "extract_and_upload_frames": {
            "status": "completed",
            "frame_count": frame_count,
            "timestamps": timestamps,
        },
        "estimate_measurement_from_frames": {
            "status": "completed",
            "estimate_count": len(ingredients),
            "confidences": confidences,
            "avg_confidence": avg_conf,
        },
    }


def _render_execution_trace(recipe: dict[str, Any], trace: dict[str, Any] | None) -> None:
    resolved_trace = trace or _build_fallback_trace(recipe)
    t_info = resolved_trace.get("transcribe_video") or {}
    d_info = resolved_trace.get("detect_vague_cues") or {}
    f_info = resolved_trace.get("extract_and_upload_frames") or {}
    e_info = resolved_trace.get("estimate_measurement_from_frames") or {}

    word_count = t_info.get("word_count")
    dur = t_info.get("duration_seconds")
    t_status = t_info.get("status", "completed")
    t_error = t_info.get("error")
    t_extra = (
        f" ({word_count} words across {dur:.2f}s)"
        if word_count is not None and dur is not None
        else ""
    )
    if t_status == "error" and t_error:
        t_detail = f"Failed: {html.escape(str(t_error))}"
    else:
        t_detail = (
            f"Audio uploaded to S3 &amp; transcribed with word-level timestamps "
            f"(faster-whisper){html.escape(t_extra)}"
        )

    cue_count = int(d_info.get("cue_count", 0))
    ts_list = d_info.get("timestamps") or []
    ts_text = ", ".join(f"{float(t):.2f}s" for t in ts_list) if ts_list else "none"

    frame_count = int(f_info.get("frame_count", 0))
    avg_conf = int(e_info.get("avg_confidence", 0))
    est_count = int(e_info.get("estimate_count", cue_count))

    trace_items = [
        (
            "transcribe_video",
            t_detail,
            t_status,
        ),
        (
            "detect_vague_cues",
            f"Semantic Devanagari/Hinglish cue detection via Bedrock Nova Pro — "
            f"<strong>{cue_count} cue(s) detected</strong> at <code>{html.escape(ts_text)}</code>",
            d_info.get("status", "completed"),
        ),
        (
            "extract_and_upload_frames",
            f"FFmpeg t-2 / t / t+2 frame extraction &amp; S3 upload — "
            f"<strong>{frame_count} frame(s)</strong> captured across {len(ts_list)} cue timestamp(s)",
            f_info.get("status", "completed"),
        ),
        (
            "estimate_measurement_from_frames",
            f"Multimodal quantity estimation via <code>us.amazon.nova-pro-v1:0</code> in <code>us-east-1</code> — "
            f"<strong>{avg_conf}% average confidence</strong> across {est_count} ingredient(s)",
            e_info.get("status", "completed"),
        ),
    ]

    with st.expander("Strands Agent Execution Trace", expanded=False):
        for tool_name, detail_html, item_status in trace_items:
            if item_status == "error":
                badge_html = (
                    '<div class="trace-check" style="background:rgba(198,40,40,0.16);'
                    'color:#C62828;border-color:rgba(198,40,40,0.35);">✗</div>'
                )
            elif item_status == "pending":
                badge_html = (
                    '<div class="trace-check" style="background:rgba(128,128,128,0.16);'
                    'color:#666;border-color:rgba(128,128,128,0.35);">–</div>'
                )
            else:
                badge_html = '<div class="trace-check">✓</div>'
            st.markdown(
                f'<div class="trace-step">'
                f"{badge_html}"
                f"<div>"
                f'<div class="trace-title"><code>{html.escape(tool_name)}</code></div>'
                f'<div class="trace-detail">{detail_html}</div>'
                f"</div>"
                f"</div>",
                unsafe_allow_html=True,
            )


def _render_results_dashboard(
    recipe: dict[str, Any],
    video_path: str | None,
    trace: dict[str, Any] | None = None,
) -> None:
    if "servings_multiplier" not in st.session_state:
        st.session_state["servings_multiplier"] = 1
    if "unit_system" not in st.session_state:
        st.session_state["unit_system"] = "Kitchen Units"

    multiplier = int(st.session_state["servings_multiplier"])
    unit_system = str(st.session_state["unit_system"])

    title = str(recipe.get("title") or "Standardized Recipe")
    ingredients: list[dict[str, Any]] = recipe.get("ingredients") or []
    steps: list[str] = recipe.get("steps") or []
    avg_conf = (
        round(sum(int(i.get("confidence", 0)) for i in ingredients) / len(ingredients))
        if ingredients
        else 0
    )

    st.markdown(
        f"""
        <div class="recipe-title-bar">
            <div class="recipe-badge">Standardized Recipe Result</div>
            <div class="recipe-title-text">{html.escape(title)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Standardized Ingredients</div>'
            f'<div class="metric-value">{len(ingredients)}</div></div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Avg. Confidence</div>'
            f'<div class="metric-value">{avg_conf}%</div></div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Cooking Steps</div>'
            f'<div class="metric-value">{len(steps)}</div></div>',
            unsafe_allow_html=True,
        )

    if ingredients:
        st.markdown('<div class="section-heading">Before vs. After</div>', unsafe_allow_html=True)
        with st.container(border=True):
            before_rows = []
            after_rows = []
            for ing in ingredients:
                cue = html.escape(str(ing.get("vague_cue", "")))
                ts = f"{float(ing.get('timestamp', 0.0)):.2f}s"
                raw_name = str(ing.get("name", ""))
                scaled_qty = _scale_and_convert_quantity(
                    str(ing.get("estimated_quantity", "")),
                    raw_name,
                    multiplier,
                    unit_system,
                )
                qty = html.escape(scaled_qty)
                name_lower = html.escape(raw_name.strip().lower())
                conf = int(ing.get("confidence", 0))

                before_rows.append(
                    f'<div class="bva-row">'
                    f'<span class="bva-pill-before">{cue}</span>'
                    f'<span class="bva-ts">@ {ts}</span>'
                    f"</div>"
                )
                after_rows.append(
                    f'<div class="bva-row">'
                    f'<span class="bva-pill-after">{qty} {name_lower}</span>'
                    f'<span class="bva-ts">{conf}% conf</span>'
                    f"</div>"
                )

            col_before, col_after = st.columns(2)
            with col_before:
                st.markdown(
                    '<div class="bva-panel-before">'
                    '<div class="bva-header">Before — Raw Vague Cues</div>'
                    f"{''.join(before_rows)}"
                    "</div>",
                    unsafe_allow_html=True,
                )
            with col_after:
                st.markdown(
                    '<div class="bva-panel-after">'
                    '<div class="bva-header">After — Standardized Measurements</div>'
                    f"{''.join(after_rows)}"
                    "</div>",
                    unsafe_allow_html=True,
                )

    if video_path and Path(video_path).is_file():
        with st.expander("Preview Source Cooking Video", expanded=False):
            vid_col, _ = st.columns([2, 1])
            with vid_col:
                st.video(video_path)

    st.markdown('<div class="section-heading">Standardized Ingredients</div>', unsafe_allow_html=True)
    if ingredients:
        with st.container(border=True):
            ctrl_left, ctrl_right = st.columns([2, 1.4])
            with ctrl_left:
                st.slider(
                    "Servings Multiplier",
                    min_value=1,
                    max_value=6,
                    step=1,
                    format="%dx",
                    key="servings_multiplier",
                )
            with ctrl_right:
                st.radio(
                    "Unit System",
                    options=["Kitchen Units", "Metric"],
                    horizontal=True,
                    key="unit_system",
                )

        multiplier = int(st.session_state["servings_multiplier"])
        unit_system = str(st.session_state["unit_system"])

        rows_html = []
        for ing in ingredients:
            raw_name = str(ing.get("name", ""))
            name = html.escape(raw_name.title())
            cue = html.escape(str(ing.get("vague_cue", "")))
            ts = f"{float(ing.get('timestamp', 0.0)):.2f}s"
            scaled_qty = _scale_and_convert_quantity(
                str(ing.get("estimated_quantity", "")),
                raw_name,
                multiplier,
                unit_system,
            )
            qty = html.escape(scaled_qty)
            conf_badge = _confidence_badge_html(int(ing.get("confidence", 0)))
            rows_html.append(
                f"<tr>"
                f"<td><strong>{name}</strong></td>"
                f'<td><span class="cue-chip">{cue}</span></td>'
                f"<td><code>{ts}</code></td>"
                f'<td><span class="qty-pill">{qty}</span></td>'
                f"<td>{conf_badge}</td>"
                f"</tr>"
            )
        table_html = (
            '<table class="ingredients-table">'
            "<thead><tr>"
            "<th>Ingredient</th>"
            "<th>Original Vague Cue</th>"
            "<th>Timestamp</th>"
            "<th>Estimated Quantity</th>"
            "<th>Confidence</th>"
            "</tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody>"
            "</table>"
        )
        st.markdown(table_html, unsafe_allow_html=True)
    else:
        st.info("No vague ingredient measurements were detected in this clip.")

    st.markdown('<div class="section-heading">Visual Evidence Cards</div>', unsafe_allow_html=True)
    frame_captions = ["t − 2s (Before)", "t (At Cue)", "t + 2s (After)"]
    for ing in ingredients:
        raw_name = str(ing.get("name", "Ingredient"))
        name = raw_name.title()
        cue = str(ing.get("vague_cue", ""))
        ts = float(ing.get("timestamp", 0.0))
        qty = _scale_and_convert_quantity(
            str(ing.get("estimated_quantity", "")),
            raw_name,
            multiplier,
            unit_system,
        )
        conf = int(ing.get("confidence", 0))
        reasoning = str(ing.get("reasoning", "")).strip() or "No visual reasoning note provided."
        frame_urls: list[str] = ing.get("frame_urls") or []

        with st.container(border=True):
            h_left, h_right = st.columns([3, 1.4])
            with h_left:
                st.markdown(
                    f"**{html.escape(name)}** &nbsp;·&nbsp; "
                    f'<span class="cue-chip">{html.escape(cue)}</span> &nbsp;·&nbsp; '
                    f"`{ts:.2f}s`",
                    unsafe_allow_html=True,
                )
            with h_right:
                st.markdown(
                    f'<div style="text-align:right;">'
                    f'<span class="qty-pill">{html.escape(qty)}</span> &nbsp;'
                    f"{_confidence_badge_html(conf)}</div>",
                    unsafe_allow_html=True,
                )

            if frame_urls:
                cols = st.columns(3)
                for idx in range(3):
                    with cols[idx]:
                        if idx < len(frame_urls):
                            src, kind = _resolve_frame_source(frame_urls[idx])
                            caption = frame_captions[idx]
                            if src:
                                if kind == "local":
                                    caption = f"{caption} (local fallback)"
                                st.image(src, caption=caption, width="stretch")
                            else:
                                st.warning(f"Frame unavailable ({frame_captions[idx]}).")
                        else:
                            st.info(f"No frame ({frame_captions[idx]})")
            else:
                st.caption("No frame URLs attached to this ingredient.")

            st.markdown(
                f'<div class="reasoning-box"><strong>Nova Pro Visual Reasoning:</strong> '
                f"{html.escape(reasoning)}</div>",
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-heading">Step-by-Step Instructions</div>', unsafe_allow_html=True)
    if steps:
        for idx, step in enumerate(steps, start=1):
            st.markdown(
                f'<div class="step-card">'
                f'<div class="step-num">{idx}</div>'
                f'<div class="step-text">{html.escape(str(step))}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
    else:
        st.info("No instructions returned.")

    _render_execution_trace(recipe, trace)

    st.markdown('<div class="section-heading">Export Recipe</div>', unsafe_allow_html=True)
    recipe_json_str = json.dumps(recipe, indent=2, ensure_ascii=False)
    recipe_md_str = _format_recipe_markdown(recipe, multiplier=multiplier, unit_system=unit_system)
    d1, d2, _ = st.columns([1.2, 1.2, 2.6])
    with d1:
        st.download_button(
            label="Download recipe.json",
            data=recipe_json_str.encode("utf-8"),
            file_name="recipe.json",
            mime="application/json",
            width="stretch",
        )
    with d2:
        st.download_button(
            label="Download recipe.md",
            data=recipe_md_str.encode("utf-8"),
            file_name="recipe.md",
            mime="text/markdown",
            width="stretch",
        )


def _run_analysis_with_status(video_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    from agent import standardize_recipe_with_trace

    seen_stages: set[str] = set()
    active_stage: str | None = None
    progress_q: queue.Queue[tuple[str, str]] = queue.Queue()
    result_box: dict[str, Any] = {}

    def _render_stage_lines(placeholder: Any, current: str | None, done: set[str], latest_msg: str) -> None:
        lines = []
        for key, label in PIPELINE_STAGES:
            if key == current:
                lines.append(f"⏳ **{label}**")
            elif key in done:
                lines.append(f"✅ {label}")
            else:
                lines.append(f"⬜ {label}")
        if latest_msg:
            lines.append("")
            lines.append(f"*{latest_msg}*")
        placeholder.markdown("\n\n".join(lines))

    def _worker() -> None:
        try:
            recipe, trace = standardize_recipe_with_trace(
                video_path,
                on_progress=lambda stage, msg: progress_q.put((stage, msg)),
            )
            result_box["recipe"] = recipe
            result_box["trace"] = trace
        except Exception as exc:
            result_box["error"] = exc

    with st.status("Analyzing recipe with Strands Agent...", expanded=True) as status:
        stage_box = st.empty()
        _render_stage_lines(stage_box, None, seen_stages, "Initializing Strands Agent...")

        worker = threading.Thread(target=_worker, daemon=True)
        worker.start()

        while worker.is_alive() or not progress_q.empty():
            updated = False
            latest_msg = ""
            while True:
                try:
                    stage, message = progress_q.get_nowait()
                except queue.Empty:
                    break
                if active_stage and active_stage != stage:
                    seen_stages.add(active_stage)
                active_stage = stage
                latest_msg = message
                updated = True
            if updated and active_stage is not None:
                short_label = dict(PIPELINE_STAGES).get(active_stage, active_stage)
                status.update(label=short_label, state="running")
                _render_stage_lines(stage_box, active_stage, seen_stages, latest_msg)
            if worker.is_alive():
                time.sleep(0.15)

        worker.join()
        if "error" in result_box:
            status.update(label="Recipe analysis failed", state="error", expanded=True)
            raise result_box["error"]

        if active_stage:
            seen_stages.add(active_stage)
        seen_stages.update(k for k, _ in PIPELINE_STAGES)
        _render_stage_lines(stage_box, None, seen_stages, "Structured recipe JSON ready!")
        status.update(label="Recipe standardized successfully!", state="complete", expanded=False)

    return result_box["recipe"], result_box["trace"]


def _discover_demo_recipes() -> list[dict[str, Any]]:
    """Discover all *_recipe.json files in samples/ along with matching .mp4 videos."""
    if not SAMPLES_DIR.is_dir():
        return []

    recipe_files = sorted(
        SAMPLES_DIR.glob("*_recipe.json"),
        key=lambda p: (0 if p.name == "output_recipe.json" else 1, p.name.lower()),
    )
    demos: list[dict[str, Any]] = []
    for recipe_path in recipe_files:
        try:
            data = json.loads(recipe_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
        except Exception:
            continue

        base_stem = recipe_path.name[: -len("_recipe.json")]
        if recipe_path.name == "output_recipe.json":
            candidate_video = DEMO_VIDEO_PATH
        else:
            candidate_video = SAMPLES_DIR / f"{base_stem}.mp4"

        title = str(data.get("title") or base_stem.replace("_", " ").title())
        demos.append(
            {
                "id": recipe_path.name,
                "label": f"{title} ({recipe_path.name})",
                "recipe_path": recipe_path,
                "video_path": candidate_video if candidate_video.is_file() else None,
                "recipe": data,
            }
        )
    return demos


def _load_demo(demo_entry: dict[str, Any] | None = None) -> None:
    if demo_entry is None:
        if not DEMO_RECIPE_PATH.is_file():
            st.error(f"Demo recipe not found at `{DEMO_RECIPE_PATH}`.")
            return
        recipe = json.loads(DEMO_RECIPE_PATH.read_text(encoding="utf-8"))
        video_path = str(DEMO_VIDEO_PATH) if DEMO_VIDEO_PATH.is_file() else None
        demo_id = DEMO_RECIPE_PATH.name
    else:
        recipe = demo_entry["recipe"]
        video_path = str(demo_entry["video_path"]) if demo_entry.get("video_path") else None
        demo_id = str(demo_entry["id"])

    st.session_state["recipe"] = recipe
    st.session_state["video_path"] = video_path
    st.session_state["execution_trace"] = None
    st.session_state["demo_loaded"] = True
    st.session_state["loaded_demo_id"] = demo_id
    st.session_state["source_label"] = f"Instant Demo ({demo_id})"


def main() -> None:
    _render_hero()
    demos = _discover_demo_recipes()
    demo_by_id = {d["id"]: d for d in demos}

    with st.sidebar:
        st.markdown("### Mode")
        mode = st.radio(
            "Choose workflow",
            options=["Instant Demo Mode", "Upload Cooking Video (.mp4)"],
            label_visibility="collapsed",
        )
        st.divider()

        selected_demo: dict[str, Any] | None = None
        if mode == "Instant Demo Mode":
            if demos:
                demo_ids = [d["id"] for d in demos]
                if (
                    "selected_demo_id" not in st.session_state
                    or st.session_state["selected_demo_id"] not in demo_by_id
                ):
                    st.session_state["selected_demo_id"] = demo_ids[0]

                selected_id = st.selectbox(
                    "Demo Recipe",
                    options=demo_ids,
                    format_func=lambda did: demo_by_id[did]["label"],
                    key="selected_demo_id",
                )
                selected_demo = demo_by_id[selected_id]
                vid_note = (
                    f"`samples/{selected_demo['video_path'].name}`"
                    if selected_demo.get("video_path")
                    else "JSON only (no matching `.mp4`)"
                )
                st.caption(f"Discovered **{len(demos)}** pre-computed demo(s) · Video: {vid_note}")
                if st.button("Load Instant Demo", type="primary", width="stretch"):
                    _load_demo(selected_demo)
            else:
                st.warning("No `*_recipe.json` demo files found in `samples/`.")
        else:
            st.markdown(
                "**Pipeline stages:**\n"
                "1. Transcribing (`faster-whisper`)\n"
                "2. Detecting vague cues (Nova Pro)\n"
                "3. Extracting frames (`ffmpeg` → S3)\n"
                "4. Estimating measurements (Nova Pro vision)"
            )

        st.divider()
        st.caption(
            f"**S3 Region:** `{DEFAULT_S3_REGION}`  \n"
            f"**Bedrock:** `us-east-1` (`us.amazon.nova-pro-v1:0`)"
        )

    if mode == "Instant Demo Mode":
        if selected_demo is not None and st.session_state.get("demo_loaded"):
            if st.session_state.get("loaded_demo_id") != selected_demo["id"]:
                _load_demo(selected_demo)

        is_demo_active = bool(
            st.session_state.get("demo_loaded")
            and "recipe" in st.session_state
            and str(st.session_state.get("source_label", "")).startswith("Instant Demo")
        )
        if not is_demo_active:
            col_info, col_btn = st.columns([3, 1.3])
            with col_info:
                selected_name = selected_demo["id"] if selected_demo else "output_recipe.json"
                st.info(
                    f"Select any pre-computed demo in the sidebar and click **Load Instant Demo** to inspect "
                    f"`samples/{selected_name}` and its visual evidence cards immediately."
                )
            with col_btn:
                if st.button(
                    "Load Instant Demo",
                    key="load_demo_main",
                    type="primary",
                    width="stretch",
                    disabled=selected_demo is None,
                ):
                    _load_demo(selected_demo)
                    st.rerun()

        if is_demo_active:
            _render_results_dashboard(
                st.session_state["recipe"],
                st.session_state.get("video_path"),
                trace=st.session_state.get("execution_trace"),
            )
    else:
        if not _has_aws_credentials():
            st.warning(
                "AWS credentials are not configured in `.env` or Streamlit Secrets. "
                "Live video analysis requires AWS credentials; **Instant Demo Mode** works without them."
            )
        uploaded = st.file_uploader("Upload a cooking video (.mp4)", type=["mp4"])
        if uploaded is not None:
            file_sig = f"{uploaded.name}:{uploaded.size}"
            upload_dir = Path(tempfile.gettempdir()) / "andaaz_uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            safe_name = Path(uploaded.name).name
            expected_path = upload_dir / safe_name
            existing_path = Path(st.session_state.get("uploaded_video_path", ""))
            needs_write = (
                st.session_state.get("uploaded_sig") != file_sig
                or not existing_path.is_file()
                or existing_path.stat().st_size != uploaded.size
            )
            if needs_write:
                expected_path.write_bytes(uploaded.getvalue())
                if st.session_state.get("uploaded_sig") != file_sig:
                    st.session_state.pop("uploaded_recipe", None)
                    st.session_state.pop("uploaded_trace", None)
                st.session_state["uploaded_sig"] = file_sig
                st.session_state["uploaded_video_path"] = str(expected_path.resolve())

            video_path = Path(st.session_state["uploaded_video_path"])
            v_col, action_col = st.columns([2, 1])
            with v_col:
                st.video(str(video_path))
            with action_col:
                st.markdown(f"**File:** `{uploaded.name}`")
                st.markdown(f"**Size:** `{uploaded.size / (1024 * 1024):.2f} MB`")
                analyze_clicked = st.button("Analyze Recipe", type="primary", width="stretch")

            if analyze_clicked:
                try:
                    recipe, trace = _run_analysis_with_status(video_path)
                    st.session_state["uploaded_recipe"] = recipe
                    st.session_state["uploaded_trace"] = trace
                    st.session_state["recipe"] = recipe
                    st.session_state["execution_trace"] = trace
                    st.session_state["video_path"] = str(video_path)
                    st.session_state["source_label"] = uploaded.name
                except Exception as exc:
                    st.error(f"Analysis failed: {exc}")

            if st.session_state.get("uploaded_recipe"):
                st.divider()
                _render_results_dashboard(
                    st.session_state["uploaded_recipe"],
                    str(video_path),
                    trace=st.session_state.get("uploaded_trace"),
                )
        else:
            st.info("Upload an `.mp4` cooking clip above to preview it and run the Andaaz-se Strands Agent.")


if __name__ == "__main__":
    main()
