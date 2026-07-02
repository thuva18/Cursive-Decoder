#!/usr/bin/env python3
"""
cli.py — Cursive Decoder batch CLI

Usage
-----
    python cli.py batch ./letters/ --out ./transcripts/

For every image file found in INPUT_DIR the pipeline is run and two files
are written to OUTPUT_DIR:

    <stem>.txt   — the final clean transcript (plain text)
    <stem>.json  — the decision log (JSON array of correction entries)

The adk web server must be running before you call this script.
Start it with:
    .venv/bin/adk web --port 8000 cursive_decoder

Options
-------
    --out DIR         Output directory  (default: ./transcripts/)
    --adk-url URL     ADK server base URL  (default: http://127.0.0.1:8000)
    --delay SECS      Extra seconds to wait between images (default: 15).
                      Set to 0 on a paid Gemini tier.
    --ext EXT [...]   Image extensions to scan  (default: jpg jpeg png tiff tif)
    --no-recurse      Do not recurse into sub-directories
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

# ── Constants ─────────────────────────────────────────────────────────────────
DEFAULT_ADK_URL   = "http://127.0.0.1:8000"
APP_NAME          = "cursive_decoder"
USER_ID           = "cli_user"
DEFAULT_EXTS      = {"jpg", "jpeg", "png", "tiff", "tif"}
DEFAULT_OUT_DIR   = Path("transcripts")
DEFAULT_DELAY     = 15          # seconds between images on the free tier
SSE_TIMEOUT       = 600         # 10-minute hard timeout per image


# ── Terminal helpers ──────────────────────────────────────────────────────────
BOLD  = "\033[1m"
GREEN = "\033[32m"
YELLOW= "\033[33m"
RED   = "\033[31m"
CYAN  = "\033[36m"
RESET = "\033[0m"

def info(msg: str)    -> None: print(f"  {msg}")
def ok(msg: str)      -> None: print(f"  {GREEN}✓  {msg}{RESET}")
def warn(msg: str)    -> None: print(f"  {YELLOW}⚠  {msg}{RESET}")
def err(msg: str)     -> None: print(f"  {RED}✗  {msg}{RESET}")
def step(msg: str)    -> None: print(f"  {CYAN}→  {msg}{RESET}")
def header(msg: str)  -> None: print(f"\n{BOLD}{msg}{RESET}")


# ── ADK REST helpers ──────────────────────────────────────────────────────────

def adk_create_session(base_url: str, image_path: str) -> str:
    """Create a new ADK session and return its ID."""
    url  = f"{base_url}/apps/{APP_NAME}/users/{USER_ID}/sessions"
    body = json.dumps({"state": {"image_path": image_path}}).encode()
    req  = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        resp = json.loads(r.read().decode())
    sid = resp.get("id") or resp.get("sessionId")
    if not sid:
        raise RuntimeError(f"Session creation returned unexpected payload: {resp}")
    return sid


def adk_run_sse(base_url: str, session_id: str, image_path: str):
    """
    Generator: yields parsed SSE event dicts as the pipeline streams them.
    Raises RuntimeError on HTTP errors.
    """
    url  = f"{base_url}/run_sse"
    body = json.dumps({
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
    }).encode()
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=SSE_TIMEOUT) as r:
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
    except urllib.error.HTTPError as exc:
        body_txt = exc.read().decode()
        raise RuntimeError(f"HTTP {exc.code}: {body_txt[:300]}") from exc


def _parse_text(event: dict) -> str:
    """Extract plain text from an SSE event's content.parts."""
    content = event.get("content") or {}
    if not isinstance(content, dict):
        return ""
    return "".join(
        part.get("text", "")
        for part in (content.get("parts") or [])
        if isinstance(part, dict)
    )


# ── Core: run one image through the pipeline ──────────────────────────────────

STAGE_LABELS = {
    "decoder_pipeline":       "Validating",
    "transcriber_agent":      "Transcribing",
    "critic_agent":           "Reviewing",
    "research_agent":         "Researching",
    "loop_transcriber_agent": "Refining",
    "editor_agent":           "Finalizing",
}


def run_image(base_url: str, image_path: str) -> dict:
    """
    Run a single image through the full pipeline.

    Returns a dict with keys:
        transcript   str  — final clean transcript (may be draft if editor didn't run)
        decision_log list — list of correction entry dicts
        flagged      list — flagged terms from the last transcriber pass
        error        str | None — error message if pipeline failed
        complete     bool — True only if editor_agent produced output
    """
    abs_path = str(Path(image_path).resolve())

    step("Creating session …")
    session_id = adk_create_session(base_url, abs_path)

    draft_transcript   = ""
    flagged_terms      = []
    research_findings  = []
    final_output: dict | None = None
    pipeline_error: str | None = None
    last_stage = ""

    step("Streaming pipeline events …")
    for event in adk_run_sse(base_url, session_id, abs_path):
        author = event.get("author", "")
        text   = _parse_text(event)

        # Surface any API-level error returned as an event
        if event.get("error"):
            pipeline_error = str(event["error"])[:300]
            warn(f"Pipeline error at '{last_stage}': {pipeline_error[:120]}")
            break

        if author not in STAGE_LABELS:
            continue

        last_stage = STAGE_LABELS[author]
        step(f"{last_stage} …")

        if not text.strip():
            continue

        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            parsed = None

        if author in ("transcriber_agent", "loop_transcriber_agent") and parsed:
            draft_transcript = parsed.get("draft_transcript", draft_transcript)
            flagged_terms    = parsed.get("flagged_terms", [])

        elif author == "research_agent" and parsed:
            research_findings = parsed.get("findings", [])

        elif author == "editor_agent":
            final_output = parsed  # may be None if parsing failed

    if final_output:
        return {
            "transcript":   final_output.get("final_transcript", draft_transcript),
            "decision_log": final_output.get("decision_log", []),
            "flagged":      flagged_terms,
            "error":        pipeline_error,
            "complete":     True,
        }
    else:
        return {
            "transcript":   draft_transcript,
            "decision_log": [],
            "flagged":      flagged_terms,
            "error":        pipeline_error,
            "complete":     False,
        }


# ── Output writing ─────────────────────────────────────────────────────────────

def write_outputs(out_dir: Path, stem: str, result: dict) -> None:
    """Write .txt transcript and .json decision log for one image."""
    out_dir.mkdir(parents=True, exist_ok=True)

    txt_path  = out_dir / f"{stem}.txt"
    json_path = out_dir / f"{stem}.json"

    # ── Transcript (.txt) ───────────────────────────────────────────────────
    transcript = result.get("transcript") or ""
    header_note = ""
    if not result["complete"]:
        header_note = (
            "# NOTE: Pipeline did not reach the final editor stage.\n"
            "# This is a draft transcription. A correction log is unavailable.\n\n"
        )
    txt_path.write_text(header_note + transcript, encoding="utf-8")

    # ── Decision log (.json) ────────────────────────────────────────────────
    log_payload = {
        "image":        stem,
        "complete":     result["complete"],
        "error":        result.get("error"),
        "decision_log": result.get("decision_log") or [],
        "flagged_terms_remaining": result.get("flagged") or [],
    }
    json_path.write_text(
        json.dumps(log_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


# ── Batch command ──────────────────────────────────────────────────────────────

def cmd_batch(args: argparse.Namespace) -> int:
    """Entry point for the `batch` sub-command. Returns exit code."""
    input_dir  = Path(args.input_dir)
    out_dir    = Path(args.out)
    base_url   = args.adk_url.rstrip("/")
    delay      = float(args.delay)
    exts       = {e.lower().lstrip(".") for e in args.ext}
    recurse    = not args.no_recurse

    # ── Validate input ──────────────────────────────────────────────────────
    if not input_dir.is_dir():
        err(f"Input directory does not exist: {input_dir}")
        return 1

    # ── Health-check the ADK server ─────────────────────────────────────────
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=5) as r:
            health = json.loads(r.read().decode())
        if health.get("status") != "ok":
            raise RuntimeError(f"Unexpected health response: {health}")
    except Exception as exc:
        err(f"ADK server not reachable at {base_url}: {exc}")
        err("Make sure you've started it with:  .venv/bin/adk web --port 8000 cursive_decoder")
        return 1

    # ── Collect images ──────────────────────────────────────────────────────
    glob_fn = input_dir.rglob if recurse else input_dir.glob
    images: list[Path] = sorted(
        p for p in glob_fn("*")
        if p.is_file() and p.suffix.lower().lstrip(".") in exts
    )

    if not images:
        warn(f"No image files found in {input_dir} (extensions: {sorted(exts)})")
        return 0

    header(f"Cursive Decoder — Batch Run")
    info(f"Input dir  : {input_dir.resolve()}")
    info(f"Output dir : {out_dir.resolve()}")
    info(f"ADK server : {base_url}")
    info(f"Images     : {len(images)}")
    info(f"Inter-image delay: {delay}s")
    print()

    # ── Process each image ──────────────────────────────────────────────────
    results_summary = []   # (stem, ok, error_msg)

    for idx, img_path in enumerate(images, start=1):
        stem = img_path.stem
        header(f"[{idx}/{len(images)}] {img_path.name}")

        try:
            result = run_image(base_url, str(img_path))
            write_outputs(out_dir, stem, result)

            if result["complete"]:
                ok(f"Done → {stem}.txt  |  {stem}.json")
                n_corrections = len(result.get("decision_log") or [])
                if n_corrections:
                    info(f"  {n_corrections} correction(s) in decision log")
            else:
                warn("Editor stage not reached — saved draft transcript")
                if result.get("error"):
                    warn(f"Error: {result['error'][:120]}")
                write_outputs(out_dir, stem, result)
                ok(f"Draft saved → {stem}.txt  |  {stem}.json")

            results_summary.append((stem, True, result.get("error")))

        except Exception as exc:
            err(f"Failed: {exc}")
            results_summary.append((stem, False, str(exc)))

        # Rate-limit delay between images (not needed after the last one)
        if idx < len(images) and delay > 0:
            info(f"Waiting {delay:.0f}s before next image …")
            time.sleep(delay)

    # ── Final summary ───────────────────────────────────────────────────────
    print()
    header("Batch Summary")
    passed  = sum(1 for _, ok_flag, _ in results_summary if ok_flag)
    failed  = len(results_summary) - passed
    for stem, ok_flag, error in results_summary:
        if ok_flag:
            print(f"  {GREEN}✓{RESET}  {stem}")
        else:
            print(f"  {RED}✗{RESET}  {stem}  —  {error or 'unknown error'}")
    print()
    info(f"{passed}/{len(images)} images processed successfully.")
    if failed:
        info(f"{failed} failed — see errors above.")

    return 0 if failed == 0 else 2


# ── CLI entry point ────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="Cursive Decoder — multi-agent cursive transcription pipeline CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── batch sub-command ───────────────────────────────────────────────────
    batch = sub.add_parser(
        "batch",
        help="Transcribe all images in a directory.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Run every image in INPUT_DIR through the Cursive Decoder pipeline.\n"
            "Saves <stem>.txt (transcript) and <stem>.json (decision log) in OUTPUT_DIR.\n\n"
            "Example:\n"
            "    python cli.py batch ./letters/ --out ./transcripts/"
        ),
    )
    batch.add_argument(
        "input_dir",
        metavar="INPUT_DIR",
        help="Directory containing handwriting image files.",
    )
    batch.add_argument(
        "--out", "-o",
        default=str(DEFAULT_OUT_DIR),
        metavar="OUTPUT_DIR",
        help=f"Directory to write outputs into. Created if it does not exist. "
             f"(default: {DEFAULT_OUT_DIR})",
    )
    batch.add_argument(
        "--adk-url",
        default=DEFAULT_ADK_URL,
        metavar="URL",
        help=f"Base URL of the running adk web server. (default: {DEFAULT_ADK_URL})",
    )
    batch.add_argument(
        "--delay", "-d",
        type=float,
        default=DEFAULT_DELAY,
        metavar="SECS",
        help=f"Seconds to wait between images to respect API rate limits. "
             f"Set to 0 on a paid tier. (default: {DEFAULT_DELAY})",
    )
    batch.add_argument(
        "--ext",
        nargs="+",
        default=sorted(DEFAULT_EXTS),
        metavar="EXT",
        help=f"Image file extensions to include. (default: {sorted(DEFAULT_EXTS)})",
    )
    batch.add_argument(
        "--no-recurse",
        action="store_true",
        help="Do not recurse into sub-directories of INPUT_DIR.",
    )

    return parser


def main() -> None:
    parser  = build_parser()
    args    = parser.parse_args()

    if args.command == "batch":
        sys.exit(cmd_batch(args))
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
