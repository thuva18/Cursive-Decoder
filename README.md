# 📜 Cursive Decoder

A multi-agent AI system built for the **Kaggle "AI Agents: Intensive Vibe Coding" Capstone Hackathon (Freestyle Track)**. 

Cursive Decoder transcribes, critiques, and refines historical handwritten cursive documents (such as 19th-century letters). It matches the workflow of a professional archivist by utilizing specialized AI personas, an iterative refinement loop, and a custom **Model Context Protocol (MCP)** server to fuzzy-resolve archaic terms and proper nouns.

---

## 📌 The Problem & The Solution

### The Problem
Historical cursive documents are notoriously difficult for a single-pass visual AI model to transcribe accurately. Faded sepia ink, smudges, stylized handwriting, archaic vocabulary (e.g., *doth*, *fortnight*, *obdt.*), and obscure local names (e.g., *Aberystwyth-upon-Severn*) lead to high rates of hallucinations or omissions when relying on a single visual OCR prompt.

### The Solution
**Cursive Decoder** solves this by establishing a multi-agent pipeline using **Google's Agent Development Kit (ADK)**:
1. **Transcribe**: Generates a first-draft visual transcription and flags uncertain words.
2. **Critique**: A specialized "critic" reviews the draft and flags terms for research.
3. **Research**: A researcher queries a custom **Lexicon MCP Server** to perform historical dictionary lookups and fuzzy proper noun matches.
4. **Refine**: Re-transcribes the document, integrating the research findings to correct visual errors.
5. **Finalize**: Compiles a clean, polished transcription next to a structured **Decision Log** explaining what was corrected and why.

---

## 🏗️ System Architecture

Cursive Decoder is structured as a sequential pipeline containing an inner iterative refinement loop:

```text
               [ Upload Image ]
                      │
                      ▼
        ┌───────────────────────────┐
        │  validate_upload (Tool)   │  ◄── Security Check (Magic Bytes, Size < 10MB)
        └─────────────┬─────────────┘
                      │ Pass
                      ▼
        ┌───────────────────────────┐
        │   transcriber_agent       │  ◄── Initial Vision OCR & Flags Uncertain Terms
        └─────────────┬─────────────┘
                      │
                      ▼
        ╔═══════════════════════════╗
        ║ Refinement Loop (max 3x)  ║
        ║                           ║
        ║  ┌─────────────────────┐  ║
        ║  │    critic_agent     │  ║  ◄── Reviews Draft; Approves ("pass") or Flags ("needs_research")
        ║  └──────────┬──────────┘  ║
        ║             │ needs       ║
        ║             │ research    ║
        ║             ▼             ║
        ║  ┌─────────────────────┐  ║
        ║  │   research_agent    │ ═╬══► [ Lexicon MCP Server ] (Stdio Connection)
        ║  └──────────┬──────────┘  ║       ├── lookup_period_term()
        ║             │             ║       └── lookup_proper_noun()
        ║             ▼             ║
        ║  ┌─────────────────────┐  ║
        ║  │ loop_transcriber    │  ║  ◄── Re-transcribes using Vision + Research context
        ║  └─────────────────────┘  ║
        ╚═════════════╤═════════════╝
                      │ Approved or Max Iterations
                      ▼
        ┌───────────────────────────┐
        │       editor_agent        │  ◄── Formats Clean Text + Compiles Decision Log
        └─────────────┬─────────────┘
                      │
                      ▼
         [ Final Clean Transcript ]
          [ Detailed Decision Log ]
```

### AI Agents & Personas
* **`transcriber_agent` / `loop_transcriber_agent` (`LlmAgent`)**: Experts in paleography. They translate visual strokes into text and point out areas of visual ambiguity (flagged terms).
* **`critic_agent` (`LlmAgent`)**: A quality controller. It examines the draft transcript against the flagged terms, deciding whether to approve the transcription or escalate it to the researcher.
* **`research_agent` (`LlmAgent`)**: An archivist who utilizes the Lexicon MCP server. It handles queries for period terms and matches fragmented names against historical records.
* **`editor_agent` (`LlmAgent`)**: A layout editor who formats the final text and formats the history into a structural Markdown/JSON correction log.

### Custom Lexicon MCP Server (`mcp_server/lexicon_server.py`)
FastMCP server run locally over standard input/output (`stdio`) transport. It exposes:
* `validate_upload(image_path)`: Pre-flight check validating that files are genuine images, under 10MB, and clear of embedded scripts or execution payloads.
* `lookup_period_term(term, approx_era)`: Fuzzy-matches archaic words or historical shorthand against a local 19th-century dictionary.
* `lookup_proper_noun(name_fragment, context)`: Resolves partial/illegible name fragments using spelling similarity databases.

---

## ⚡ What Makes This "Agentic"?

Unlike a simple "single prompt" call or chain-of-thought system, Cursive Decoder behaves agentically through:
1. **Dynamic Tool Use & External Knowledge**: The system recognizes its own visual limits and queries a custom external MCP service for information it cannot visually decode.
2. **Iterative Self-Correction**: The Critic has the power to interrupt execution, loop backward, and demand more research until a threshold of confidence is achieved.
3. **Structured Context Accumulation**: Findings from tool lookups are dynamically fed back into the transcriber's prompt as structured facts, altering the vision model's output in the next iteration.
4. **Security Hardening**:
   * **MCP Call Guard**: The `research_agent`'s tools are locked behind a wrapper (`LimitedMcpToolset`) that enforces a limit of 10 calls per pipeline run and programmatically verifies that tools can *only* search terms flagged by the critic.
   * **Isolation**: Uploaded files in the web interface are processed in-memory and written to disk only for the duration of the pipeline execution run, with an absolute `try...finally` deletion.

---

## ⚙️ Setup & Installation

### Prerequisites
* Python 3.10+
* A Gemini API Key (get one from [Google AI Studio](https://aistudio.google.com/))

### 1. Installation
Clone the repository and set up the virtual environment:
```bash
# Set up virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment
Create a `.env` file at the project root and add your Gemini API key:
```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
```
Copy this `.env` to the agent directory as well so the ADK web server can load it:
```bash
cp .env cursive_decoder/.env
```

---

## 🚀 Running Cursive Decoder

To run the pipeline, you need to launch the **ADK Web Server** (FastAPI backend) which hosts the agent modules, then run either the **Streamlit Web UI** or the **Batch CLI**.

### Step 1: Start the ADK Server
In one terminal window, activate your virtual environment and start the agent backend:
```bash
source .venv/bin/activate
.venv/bin/adk web --port 8000 cursive_decoder
```
*(Leave this running; it launches the agents and manages their connection to the Lexicon MCP server).*

---

### Option A: The Streamlit Web UI (Recommended)
In a second terminal window, run the Streamlit frontend:
```bash
source .venv/bin/activate
.venv/bin/streamlit run app.py
```
Open **`http://localhost:8501`** in your browser. You can:
1. Drag and drop any image file.
2. Click **"Use sample letter"** to load the built-in 1852 letter.
3. Click **🚀 Run Cursive Decoder Pipeline** to see the live status indicator cycle through the stages.

---

### Option B: The Batch processing CLI
If you have a folder of document images and want to transcribe them in bulk:
```bash
source .venv/bin/activate
python cli.py batch ./samples/ --out ./transcripts/ --delay 15
```
* `INPUT_DIR` (first argument): Directory containing images.
* `--out`: Directory where results will be written (transcripts saved as `.txt`, logs saved as `.json`).
* `--delay`: Throttling delay (in seconds) between images to respect Gemini's free-tier rate limits (5 requests/minute). Set to `0` if you have a paid quota plan.

---

## 🧪 Development & Testing

A verification script is included to test imports, connection protocols, and agent graph hierarchies:
```bash
python verify_setup.py
```
To run end-to-end integration flows without starting Streamlit:
```bash
python test_pipeline.py
```
*(The test pipeline script features a built-in exponential retry loop to handle transient 503 errors and rate limits gracefully).*
