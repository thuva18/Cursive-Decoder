"""
app.py — Cursive Decoder  |  Streamlit front-end

Connects to the running adk web server at http://127.0.0.1:8000 and
drives the multi-agent pipeline, showing live per-stage status.

Run with:
    .venv/bin/streamlit run app.py
"""

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import streamlit as st

# ── Configuration ──────────────────────────────────────────────────────────────
ADK_BASE    = os.getenv("ADK_BASE_URL", "http://127.0.0.1:8000")
APP_NAME    = "cursive_decoder"
USER_ID     = "streamlit_user"
SAMPLES_DIR = Path(__file__).parent / "samples"

# Maps author names to human-readable stage labels and icons
STAGE_MAP = {
    "decoder_pipeline":      ("🔍 Validating image",          0),
    "transcriber_agent":     ("✍️  Transcribing handwriting",  1),
    "critic_agent":          ("🔎 Reviewing transcript",       2),
    "research_agent":        ("📚 Researching uncertain terms", 3),
    "loop_transcriber_agent":("✍️  Refining transcription",    4),
    "editor_agent":          ("✅ Finalizing",                 5),
}
ALL_STAGES = [
    "🔍 Validating image",
    "✍️  Transcribing handwriting",
    "🔎 Reviewing transcript",
    "📚 Researching uncertain terms",
    "✍️  Refining transcription",
    "✅ Finalizing",
]

# ── ADK API helpers ────────────────────────────────────────────────────────────

def adk_post(path: str, body: dict) -> dict:
    url  = f"{ADK_BASE}{path}"
    data = json.dumps(body).encode()
    req  = urllib.request.Request(
        url, data=data, method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode()) if r.read() else {}


def create_session(image_path: str) -> str:
    url  = f"{ADK_BASE}/apps/{APP_NAME}/users/{USER_ID}/sessions"
    data = json.dumps({"state": {"image_path": image_path}}).encode()
    req  = urllib.request.Request(
        url, data=data, method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        resp = json.loads(r.read().decode())
    return resp.get("id") or resp.get("sessionId")


def run_pipeline_sse(session_id: str, image_path: str):
    """
    Generator: yields parsed SSE event dicts as they arrive from /run_sse.
    The adk web server streams one event per agent response.
    """
    url  = f"{ADK_BASE}/run_sse"
    body = {
        "app_name":   APP_NAME,
        "user_id":    USER_ID,
        "session_id": session_id,
        "new_message": {
            "role": "user",
            "parts": [{"text": (
                f"Please transcribe the handwritten cursive document "
                f"at the image path: {image_path}"
            )}],
        },
        "streaming": False,
    }
    data = json.dumps(body).encode()
    req  = urllib.request.Request(
        url, data=data, method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw_line in r:
            line = raw_line.decode().strip()
            if not line or line.startswith(":"):
                continue
            if line.startswith("data:"):
                payload = line[5:].strip()
                try:
                    yield json.loads(payload)
                except json.JSONDecodeError:
                    yield {"raw": payload}


def extract_text(event: dict) -> str:
    content = event.get("content") or {}
    if not isinstance(content, dict):
        return ""
    text = ""
    for part in content.get("parts") or []:
        if isinstance(part, dict):
            text += part.get("text", "")
    return text


def parse_editor_output(text: str) -> dict | None:
    """Try to JSON-parse the editor_agent text output."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None


# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Cursive Decoder",
    page_icon="📜",
    layout="wide",
)

# ── Minimal CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Stage pill */
    .stage-done    { color: #22c55e; font-weight: 600; }
    .stage-active  { color: #f59e0b; font-weight: 600; }
    .stage-pending { color: #94a3b8; }

    /* Transcript block */
    .transcript-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 1.2rem 1.4rem;
        font-family: 'Georgia', serif;
        font-size: 0.97rem;
        line-height: 1.75;
        white-space: pre-wrap;
    }

    /* Decision log table tweak */
    .log-term {
        font-family: monospace;
        background: #f1f5f9;
        padding: 1px 6px;
        border-radius: 4px;
    }

    div[data-testid="stHorizontalBlock"] { align-items: flex-start; }
    h1 { margin-bottom: 0.2rem; }
</style>
""", unsafe_allow_html=True)


# ── Header ─────────────────────────────────────────────────────────────────────
st.title("📜 Cursive Decoder")
st.caption(
    "A multi-agent AI pipeline that transcribes historical handwritten cursive "
    "documents, flags uncertain terms, researches them, and produces a clean final transcript."
)
st.divider()


# ── Upload or use sample ───────────────────────────────────────────────────────
col_left, col_right = st.columns([1, 2], gap="large")

with col_left:
    st.subheader("Upload Image")

    uploaded = st.file_uploader(
        "Choose a handwriting image",
        type=["jpg", "jpeg", "png", "tiff", "tif"],
        label_visibility="collapsed",
    )

    use_sample = False
    sample_path = SAMPLES_DIR / "test_letter.jpg"
    if sample_path.exists():
        use_sample = st.button("▶  Use sample letter (test_letter.jpg)", width='stretch')

    image_path: str | None = None
    ext: str | None = None

    if uploaded is not None:
        # Strict server-side validation of file extension
        ext = Path(uploaded.name).suffix.lower()
        allowed_exts = {".jpg", ".jpeg", ".png", ".tiff", ".tif"}
        
        # Strict server-side size check (10MB limit)
        max_size_bytes = 10 * 1024 * 1024
        
        if ext not in allowed_exts:
            st.error(f"Security error: File extension '{ext}' is not permitted.")
            image_path = None
        elif uploaded.size > max_size_bytes:
            st.error(f"Security error: Uploaded file size ({uploaded.size / (1024*1024):.2f}MB) exceeds the 10MB limit.")
            image_path = None
        else:
            # File is verified. Keep it in memory as placeholder for the run button,
            # and render preview directly from memory without saving to disk yet.
            image_path = "temp_upload"
            st.image(uploaded, caption="Uploaded image", width='stretch')

    elif use_sample:
        image_path = str(sample_path.resolve())
        st.image(str(sample_path), caption="Sample letter (1852)", width='stretch')


# ── Run button ─────────────────────────────────────────────────────────────────
run_clicked = False
if image_path:
    run_clicked = st.button(
        "🚀  Run Cursive Decoder Pipeline",
        type="primary",
        width='stretch',
    )


# ── Pipeline execution ─────────────────────────────────────────────────────────
if run_clicked and image_path:
    # If the user is running an uploaded file, write it to disk for the duration of this run
    temp_file_path: str | None = None
    if image_path == "temp_upload" and uploaded is not None and ext is not None:
        save_dir = Path("samples")
        save_dir.mkdir(exist_ok=True)
        save_name = f"upload_{uuid.uuid4().hex[:8]}{ext}"
        save_path = save_dir / save_name
        save_path.write_bytes(uploaded.getvalue())
        image_path = str(save_path.resolve())
        temp_file_path = image_path

    with col_right:
        st.subheader("Pipeline Progress")

        # Render the stage checklist (all pending initially)
        stage_slots = []
        for label in ALL_STAGES:
            slot = st.empty()
            slot.markdown(f'<span class="stage-pending">○  {label}</span>', unsafe_allow_html=True)
            stage_slots.append(slot)

        status_bar  = st.empty()
        error_slot  = st.empty()

    # Wrap everything in a try...finally to ensure cleanup of the temporary file
    try:
        # ── Create session ──────────────────────────────────────────────────────────
        try:
            session_id = create_session(image_path)
        except Exception as e:
            st.error(f"Failed to create ADK session: {e}")
            st.stop()

        completed_stages: set[int] = set()
        active_stage_idx: int | None = None

        draft_transcript   = ""
        flagged_terms_list = []
        critic_status      = ""
        research_findings  = []
        final_output: dict | None = None
        error_msg: str | None     = None

        # ── Stream SSE events ───────────────────────────────────────────────────────
        try:
            for event in run_pipeline_sse(session_id, image_path):
                author = event.get("author", "")
                text   = extract_text(event)

                if event.get("error"):
                    error_msg = str(event["error"])[:300]
                    error_slot.error(f"⚠️ Pipeline error: {error_msg}")
                    break

                if author not in STAGE_MAP:
                    continue

                _, stage_idx = STAGE_MAP[author]

                # Mark previous active stage as done
                if active_stage_idx is not None and active_stage_idx not in completed_stages:
                    completed_stages.add(active_stage_idx)
                    label = ALL_STAGES[active_stage_idx]
                    stage_slots[active_stage_idx].markdown(
                        f'<span class="stage-done">✓  {label}</span>',
                        unsafe_allow_html=True,
                    )

                # Mark current stage active
                active_stage_idx = stage_idx
                label = ALL_STAGES[stage_idx]
                stage_slots[stage_idx].markdown(
                    f'<span class="stage-active">◉  {label} …</span>',
                    unsafe_allow_html=True,
                )
                status_bar.info(f"Running: **{label}**")

                # Parse structured outputs
                if text.strip():
                    try:
                        parsed = json.loads(text)
                    except (json.JSONDecodeError, TypeError):
                        parsed = None

                    if author == "transcriber_agent" and parsed:
                        draft_transcript   = parsed.get("draft_transcript", text)
                        flagged_terms_list = parsed.get("flagged_terms", [])

                    elif author == "loop_transcriber_agent" and parsed:
                        draft_transcript   = parsed.get("draft_transcript", draft_transcript)
                        flagged_terms_list = parsed.get("flagged_terms", [])

                    elif author == "critic_agent" and parsed:
                        critic_status = parsed.get("status", "")

                    elif author == "research_agent" and parsed:
                        research_findings = parsed.get("findings", [])

                    elif author == "editor_agent":
                        final_output = parsed

            # Mark last active stage done
            if active_stage_idx is not None and active_stage_idx not in completed_stages:
                completed_stages.add(active_stage_idx)
                label = ALL_STAGES[active_stage_idx]
                stage_slots[active_stage_idx].markdown(
                    f'<span class="stage-done">✓  {label}</span>',
                    unsafe_allow_html=True,
                )

            if not error_msg:
                status_bar.success("✅ Pipeline complete!")

        except Exception as exc:
            error_slot.error(f"Connection error: {exc}")
    finally:
        # Strict security requirement: delete temp files immediately after processing
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except Exception as e:
                # Do not leak paths in printed warnings, just log generically
                import logging
                logging.getLogger(__name__).error("Failed to delete temporary uploaded file.")

    # ── Results ─────────────────────────────────────────────────────────────────
    st.divider()

    if final_output:
        transcript = final_output.get("final_transcript", draft_transcript)
        log        = final_output.get("decision_log", [])
    else:
        transcript = draft_transcript
        log        = []

    if transcript:
        res_left, res_right = st.columns(2, gap="large")

        with res_left:
            st.subheader("📄 Final Transcript")
            st.markdown(
                f'<div class="transcript-box">{transcript}</div>',
                unsafe_allow_html=True,
            )

            if flagged_terms_list and not final_output:
                st.caption(f"⚠️  {len(flagged_terms_list)} term(s) flagged during transcription")

        with res_right:
            st.subheader("🗒️ Decision Log")

            if log:
                for entry in log:
                    original   = entry.get("original_term", "—")
                    correction = entry.get("correction", "—")
                    reason     = entry.get("reason", "")
                    with st.expander(f"{original}  →  {correction}", expanded=False):
                        st.write(reason)
            elif research_findings:
                st.caption("Research findings (pipeline did not reach final editor):")
                for f in research_findings:
                    with st.expander(f.get("term", "?"), expanded=False):
                        st.write(f.get("finding", ""))
                        if f.get("justification"):
                            st.caption(f.get("justification"))
            else:
                if critic_status == "pass":
                    st.success("Critic approved the transcript — no corrections needed.")
                else:
                    st.info("No decision log entries.")

    elif error_msg:
        st.error("Pipeline did not produce a transcript. See error above.")
    else:
        st.warning("No transcript received. The pipeline may still be warming up — try again.")

elif not image_path:
    with col_right:
        st.subheader("How it works")
        st.markdown("""
1. **Upload** a photo of a handwritten cursive document (or use the sample letter).
2. Click **Run Pipeline** — the system will:
   - ✍️ Transcribe the image using a Gemini vision model
   - 🔎 Critique the transcript for uncertain or archaic terms
   - 📚 Look up flagged terms via a historical lexicon MCP server
   - ✅ Produce a clean final transcript with a decision log
3. The **transcript** and **correction log** appear side-by-side.

> **Note:** The free-tier Gemini API has a 5 requests/minute limit.  
> A full pipeline run takes ~2 minutes due to built-in throttling.  
> Set `GEMINI_RATE_DELAY=0` in `cursive_decoder/.env` if on a paid tier.
""")
