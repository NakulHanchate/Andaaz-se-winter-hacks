# 🍳 Andaaz-se

**Turn vague Hindi/Hinglish cooking cues into exact, standardized recipes using AWS Bedrock Nova Pro & Strands Agents.**

---

## Problem Statement

Indian home cooks and recipe creators rarely measure in grams or tablespoons. Real-world cooking videos are full of intuitive, unstandardized cues—like *"थोड़ा सा तेल"* (*thoda sa tel* / a little oil), *"अंदाज़ से नमक"* (*andaaz se namak* / salt by feel), *"एक चुटकी"* (a pinch), or *"स्वादानुसार"* (to taste)—that leave beginners and international cooks guessing.

**Andaaz-se** solves this by combining multilingual word-level speech transcription, targeted video frame extraction, and multimodal visual reasoning. Whenever a creator uses a vague measurement cue, Andaaz-se pulls the frames right before, during, and after the cue (`t-2s`, `t`, `t+2s`) and asks **Amazon Bedrock Nova Pro** to visually estimate the standardized quantity, confidence score, and reasoning—producing a structured, reproducible recipe with visual evidence.

---

## Architecture Overview

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Speech-to-Text** | `faster-whisper` (local, `word_timestamps=True`) | Transcribes Hindi/Hinglish/English audio into word-level `[start_time, end_time]` timestamps (with `ffmpeg-python` 16 kHz mono decoding) |
| **Media Storage** | Amazon S3 (`ap-southeast-2` / `AWS_DEFAULT_REGION`) | Stores uploaded videos (`videos/`) and extracted evidence frames (`frames/`); serves short-lived presigned `GET` URLs to the UI |
| **Frame Extraction** | `ffmpeg-python` | Extracts `.jpg` frames at `t-2s`, `t`, and `t+2s` around each vague cue (clamped safely to video duration) |
| **Agent Orchestration** | `strands-agents` (Strands Agents SDK) | Coordinates the end-to-end tool-calling workflow and returns Pydantic-validated `RecipeOutput` JSON |
| **Multimodal LLM & Vision** | Amazon Bedrock Nova Pro (`us.amazon.nova-pro-v1:0` in `us-east-1`) | Detects multilingual vague cues (handling Devanagari, Hinglish, English, and minor STT typos) and estimates quantities from extracted frames |
| **Web UI** | Streamlit | Provides **Instant Demo Mode**, `.mp4` upload with live `st.status` progress, standardized ingredient table, visual evidence cards, and `recipe.json` / `recipe.md` downloads |

> **Why `faster-whisper` + Bedrock in `us-east-1`?**  
> In environments where an AWS Organizations SCP restricts Amazon Transcribe, Andaaz-se seamlessly transcribes locally with `faster-whisper` while keeping video/frame storage in Amazon S3 (`AWS_DEFAULT_REGION`) and invoking Amazon Bedrock Nova Pro (`us.amazon.nova-pro-v1:0`) in `us-east-1`.

### Pipeline Flow

```mermaid
flowchart TD
    A["User uploads .mp4 (Streamlit UI)"] --> B["Strands Agent (backend/agent.py)"]
    B --> C["Tool 1: transcribe_video"]
    C --> C1["Upload video to Amazon S3 (videos/)"]
    C --> C2["faster-whisper + ffmpeg-python (word timestamps)"]
    C2 --> D["Tool 2: detect_vague_cues"]
    D --> D1["Bedrock Nova Pro (us.amazon.nova-pro-v1:0, us-east-1)"]
    D1 --> E["Tool 3: extract_and_upload_frames"]
    E --> E1["ffmpeg-python extracts t-2s, t, t+2s .jpg frames"]
    E1 --> E2["Upload frames to Amazon S3 (frames/) + keep local paths"]
    E2 --> F["Tool 4: estimate_measurement_from_frames"]
    F --> F1["Bedrock Nova Pro Vision (us-east-1) inspects frames"]
    F1 --> G["Structured RecipeOutput JSON"]
    G --> H["Streamlit Dashboard (presigned S3 URLs + JSON/MD export)"]
```

---

## Project Structure

```text
andaaz-se/
├── backend/
│   ├── transcribe_service.py   # S3 upload (videos/) + faster-whisper transcription
│   ├── video_service.py        # ffmpeg-python frame extraction (t-2, t, t+2) + S3 upload (frames/)
│   ├── vision_service.py       # Bedrock Nova Pro multimodal measurement estimator
│   ├── agent.py                # Strands Agent orchestrating all tools + RecipeOutput schema
│   ├── test_pipeline.py        # Milestone 1 CLI check (transcription + frame extraction)
│   └── test_agent.py           # Milestone 2 CLI check (runs full agent -> samples/output_recipe.json)
├── frontend/
│   └── app.py                  # Milestone 3 Streamlit web app (Demo + Upload modes)
├── samples/
│   ├── test_clip.mp4           # Sample Hindi cooking clip
│   └── output_recipe.json      # Pre-generated standardized recipe output for Instant Demo Mode
└── .env                        # AWS credentials & bucket configuration (not committed)
```

---

## Local Setup & Run Instructions

### 1. Prerequisites
- **Python 3.13** (recommended for prebuilt `onnxruntime` / `faster-whisper` wheels on macOS Apple Silicon)
- **ffmpeg** & **ffprobe** installed and available on `PATH` (e.g., `brew install ffmpeg`)
- An **AWS account** with:
  - An S3 bucket (e.g., in `ap-southeast-2`)
  - IAM access to `s3:PutObject`, `s3:GetObject`, and Bedrock Runtime `InvokeModel` / `Converse` for `us.amazon.nova-pro-v1:0` in `us-east-1`

### 2. Create Virtual Environment & Install Dependencies
```bash
cd Andaaz-se-winter-hacks
python3.13 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install faster-whisper boto3 python-dotenv ffmpeg-python strands-agents streamlit fastapi uvicorn python-multipart
```

### 3. Configure `.env`
Create `andaaz-se/.env` (all modules call `load_dotenv(override=True)` at startup):
```env
AWS_ACCESS_KEY_ID=your_aws_access_key_id
AWS_SECRET_ACCESS_KEY=your_aws_secret_access_key
AWS_DEFAULT_REGION=ap-southeast-2
S3_BUCKET_NAME=your-s3-bucket-name
# Optional: override faster-whisper model size (default: small)
# WHISPER_MODEL_SIZE=small
```

### 4. Run the Web App (Streamlit)
```bash
./venv/bin/streamlit run frontend/app.py
```
- **Instant Demo Mode**: Click **Load Instant Demo** to immediately inspect `samples/test_clip.mp4` and `samples/output_recipe.json` with S3 presigned evidence frames—no wait time.
- **Upload Cooking Video (.mp4)**: Upload any short cooking clip, preview it, and click **Analyze Recipe** to run the live Strands Agent pipeline with step-by-step progress tracking.

### 5. Run CLI Pipelines (Optional)
```bash
# Milestone 1: Transcribe + extract/upload sample frames
./venv/bin/python backend/test_pipeline.py

# Milestone 2: Run full Strands Agent and regenerate samples/output_recipe.json
./venv/bin/python backend/test_agent.py
```

---

## Sample Output (`samples/output_recipe.json`)

```json
{
  "title": "Simple Cooking Oil and Salt Mix",
  "ingredients": [
    {
      "name": "cooking oil",
      "vague_cue": "तोड़ा सा",
      "timestamp": 1.3,
      "estimated_quantity": "2 tbsp",
      "confidence": 80,
      "reasoning": "The cook pours a small but noticeable amount of oil into the pan, which visually appears to be around 2 tablespoons.",
      "frame_urls": [
        "https://andaaz-se-uploads-nakul.s3.ap-southeast-2.amazonaws.com/frames/test_clip_tminus2_c0deda41.jpg",
        "https://andaaz-se-uploads-nakul.s3.ap-southeast-2.amazonaws.com/frames/test_clip_t_c0deda41.jpg",
        "https://andaaz-se-uploads-nakul.s3.ap-southeast-2.amazonaws.com/frames/test_clip_tplus2_c0deda41.jpg"
      ]
    },
    {
      "name": "salt",
      "vague_cue": "आन्दास से",
      "timestamp": 4.06,
      "estimated_quantity": "1 tsp",
      "confidence": 80,
      "reasoning": "The cook adds a small amount of salt to the pan, visually estimated to be around 1 teaspoon.",
      "frame_urls": [
        "https://andaaz-se-uploads-nakul.s3.ap-southeast-2.amazonaws.com/frames/test_clip_tminus2_f7ba59ad.jpg",
        "https://andaaz-se-uploads-nakul.s3.ap-southeast-2.amazonaws.com/frames/test_clip_t_f7ba59ad.jpg",
        "https://andaaz-se-uploads-nakul.s3.ap-southeast-2.amazonaws.com/frames/test_clip_tplus2_f7ba59ad.jpg"
      ]
    }
  ],
  "steps": [
    "Heat 2 tablespoons of cooking oil in a pan.",
    "Add 1 teaspoon of salt to the pan.",
    "Mix well."
  ]
}
```
