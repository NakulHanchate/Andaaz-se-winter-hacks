from __future__ import annotations

import html
import json
import os
import re
import sys
import tempfile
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

DEMO_VIDEO_PATH = _PROJECT_ROOT / "samples" / "test_clip.mp4"
DEMO_RECIPE_PATH = _PROJECT_ROOT / "samples" / "output_recipe.json"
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

        local_fallback = LOCAL_FRAMES_DIR / Path(key).name
        if local_fallback.is_file():
            return str(local_fallback), "local"

    return None, "missing"


def _format_recipe_markdown(recipe: dict[str, Any]) -> str:
    title = recipe.get("title", "Standardized Recipe")
    ingredients = recipe.get("ingredients", [])
    steps = recipe.get("steps", [])

    lines = [
        f"# {title}",
        "",
        "*Standardized with Andaaz-se (AWS Bedrock Nova Pro & Strands Agents)*",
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
        qty = str(ing.get("estimated_quantity", ""))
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


def _render_results_dashboard(recipe: dict[str, Any], video_path: str | None) -> None:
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

    if video_path and Path(video_path).is_file():
        with st.expander("Preview Source Cooking Video", expanded=False):
            vid_col, _ = st.columns([2, 1])
            with vid_col:
                st.video(video_path)

    st.markdown('<div class="section-heading">Standardized Ingredients</div>', unsafe_allow_html=True)
    if ingredients:
        rows_html = []
        for ing in ingredients:
            name = html.escape(str(ing.get("name", "")).title())
            cue = html.escape(str(ing.get("vague_cue", "")))
            ts = f"{float(ing.get('timestamp', 0.0)):.2f}s"
            qty = html.escape(str(ing.get("estimated_quantity", "")))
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
        name = str(ing.get("name", "Ingredient")).title()
        cue = str(ing.get("vague_cue", ""))
        ts = float(ing.get("timestamp", 0.0))
        qty = str(ing.get("estimated_quantity", ""))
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

    st.markdown('<div class="section-heading">Export Recipe</div>', unsafe_allow_html=True)
    recipe_json_str = json.dumps(recipe, indent=2, ensure_ascii=False)
    recipe_md_str = _format_recipe_markdown(recipe)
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


def _run_analysis_with_status(video_path: Path) -> dict[str, Any]:
    from agent import standardize_recipe

    seen_stages: set[str] = set()
    active_stage: str | None = None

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

    with st.status("Analyzing recipe with Strands Agent...", expanded=True) as status:
        stage_box = st.empty()
        _render_stage_lines(stage_box, None, seen_stages, "Initializing Strands Agent...")

        def on_progress(stage: str, message: str) -> None:
            nonlocal active_stage
            if active_stage and active_stage != stage:
                seen_stages.add(active_stage)
            active_stage = stage
            short_label = dict(PIPELINE_STAGES).get(stage, stage)
            status.update(label=short_label, state="running")
            _render_stage_lines(stage_box, active_stage, seen_stages, message)

        recipe = standardize_recipe(video_path, on_progress=on_progress)
        if active_stage:
            seen_stages.add(active_stage)
        seen_stages.update(k for k, _ in PIPELINE_STAGES)
        _render_stage_lines(stage_box, None, seen_stages, "Structured recipe JSON ready!")
        status.update(label="Recipe standardized successfully!", state="complete", expanded=False)

    return recipe


def _load_demo() -> None:
    if not DEMO_RECIPE_PATH.is_file():
        st.error(f"Demo recipe not found at `{DEMO_RECIPE_PATH}`.")
        return
    recipe = json.loads(DEMO_RECIPE_PATH.read_text(encoding="utf-8"))
    st.session_state["recipe"] = recipe
    st.session_state["video_path"] = str(DEMO_VIDEO_PATH) if DEMO_VIDEO_PATH.is_file() else None
    st.session_state["source_label"] = "Instant Demo (samples/test_clip.mp4)"


def main() -> None:
    _render_hero()

    with st.sidebar:
        st.markdown("### Mode")
        mode = st.radio(
            "Choose workflow",
            options=["Instant Demo Mode", "Upload Cooking Video (.mp4)"],
            label_visibility="collapsed",
        )
        st.divider()

        if mode == "Instant Demo Mode":
            st.markdown("Inspect a pre-computed result from `samples/test_clip.mp4` with zero wait time.")
            if st.button("Load Instant Demo", type="primary", width="stretch"):
                _load_demo()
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
        if "recipe" not in st.session_state or st.session_state.get("source_label") != "Instant Demo (samples/test_clip.mp4)":
            col_info, col_btn = st.columns([3, 1.3])
            with col_info:
                st.info(
                    "Click **Load Instant Demo** to inspect the complete standardized recipe and visual evidence cards "
                    "from `samples/test_clip.mp4` + `samples/output_recipe.json`."
                )
            with col_btn:
                if st.button("Load Instant Demo", key="load_demo_main", type="primary", width="stretch"):
                    _load_demo()
                    st.rerun()

        if "recipe" in st.session_state and st.session_state.get("source_label") == "Instant Demo (samples/test_clip.mp4)":
            _render_results_dashboard(st.session_state["recipe"], st.session_state.get("video_path"))
    else:
        uploaded = st.file_uploader("Upload a cooking video (.mp4)", type=["mp4"])
        if uploaded is not None:
            file_sig = f"{uploaded.name}:{uploaded.size}"
            if st.session_state.get("uploaded_sig") != file_sig:
                upload_dir = Path(tempfile.gettempdir()) / "andaaz_uploads"
                upload_dir.mkdir(parents=True, exist_ok=True)
                safe_name = Path(uploaded.name).name
                saved_path = upload_dir / safe_name
                saved_path.write_bytes(uploaded.getvalue())
                st.session_state["uploaded_sig"] = file_sig
                st.session_state["uploaded_video_path"] = str(saved_path)
                st.session_state.pop("uploaded_recipe", None)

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
                    recipe = _run_analysis_with_status(video_path)
                    st.session_state["uploaded_recipe"] = recipe
                    st.session_state["recipe"] = recipe
                    st.session_state["video_path"] = str(video_path)
                    st.session_state["source_label"] = uploaded.name
                except Exception as exc:
                    st.error(f"Analysis failed: {exc}")

            if st.session_state.get("uploaded_recipe"):
                st.divider()
                _render_results_dashboard(st.session_state["uploaded_recipe"], str(video_path))
        else:
            st.info("Upload an `.mp4` cooking clip above to preview it and run the Andaaz-se Strands Agent.")


if __name__ == "__main__":
    main()
