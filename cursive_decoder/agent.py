import os
import sys
import copy
import logging
import warnings
from typing import Any, List, Literal, Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from mcp import StdioServerParameters
from google.adk.agents import LlmAgent, SequentialAgent, LoopAgent, Context
from google.adk.tools import McpToolset
from google.adk.tools.base_toolset import BaseToolset
from google.adk.tools.mcp_tool import StdioConnectionParams

# Import the validation tool directly for the pipeline's pre-execution check
from mcp_server.lexicon_server import validate_upload

logger = logging.getLogger(__name__)

# Load environment variables from .env file (also handles cursive_decoder/.env
# which adk web loads automatically via its own env loading)
load_dotenv()

# Accept either GEMINI_API_KEY (our convention) or GOOGLE_API_KEY (ADK default).
# Normalise both into GEMINI_API_KEY so downstream code is consistent.
# We never print or log the key value itself.
_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if _key:
    os.environ["GEMINI_API_KEY"] = _key      # ensure unified name is set
else:
    # Issue a warning instead of crashing at import time so that the ADK
    # server can still load the module and surface a proper per-request error.
    warnings.warn(
        "Neither GEMINI_API_KEY nor GOOGLE_API_KEY is set. "
        "Set one of them in cursive_decoder/.env before running the pipeline.",
        stacklevel=2,
    )

# Model to use for all agents — override via GEMINI_MODEL env var.
# Gemini free tier: 5 RPM on gemini-2.5-flash.
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# Seconds to sleep after each model call to respect free-tier rate limits.
# Set GEMINI_RATE_DELAY=0 in .env if you are on a paid tier.
RATE_LIMIT_DELAY_SECS = float(os.getenv("GEMINI_RATE_DELAY", "13"))


# ============================================================================
# Pydantic Schemas for Structured Outputs
# ============================================================================

class FlaggedTerm(BaseModel):
    """Represents a low-confidence or difficult term identified during transcription."""
    term: str = Field(description="The word or phrase that is low-confidence or hard to read.")
    context: str = Field(description="The sentence or line containing the term.")
    reason: str = Field(description="The reason for low confidence (e.g., smudged, archaic, unknown name).")

class TranscriberOutput(BaseModel):
    """The output of the Transcriber Agent, containing the draft text and flagged terms."""
    draft_transcript: str = Field(description="The full transcription of the cursive text.")
    flagged_terms: List[FlaggedTerm] = Field(
        default_factory=list,
        description="List of low-confidence or difficult words/phrases that need review."
    )

class CriticOutput(BaseModel):
    """The output of the Critic Agent, determining if research is required."""
    status: Literal["pass", "needs_research"] = Field(
        description="Whether the transcription passes and is ready, or needs research on flagged terms."
    )
    flagged_terms: List[str] = Field(
        default_factory=list,
        description="List of terms that specifically require research/validation."
    )

class ResearchFinding(BaseModel):
    """Represents the research findings for a specific flagged term."""
    term: str = Field(description="The term that was researched.")
    finding: str = Field(description="The correct spelling, expansion, or historical meaning found.")
    justification: str = Field(description="Why this correction is correct based on the research.")

class ResearchOutput(BaseModel):
    """The output of the Researcher Agent, containing findings for flagged terms."""
    findings: List[ResearchFinding] = Field(description="Research results for each flagged term.")

class DecisionLogEntry(BaseModel):
    """An entry in the final decision log detailing corrections made."""
    original_term: str = Field(description="The original low-confidence or misspelled term.")
    correction: str = Field(description="The final corrected term chosen.")
    reason: str = Field(description="Why the correction was made (evidence, context, or research).")

class EditorOutput(BaseModel):
    """The final output of the pipeline, including the clean transcript and decision log."""
    final_transcript: str = Field(description="The polished, final transcription of the document.")
    decision_log: List[DecisionLogEntry] = Field(
        default_factory=list,
        description="A log of all corrected words, what was tried, and why."
    )

# ============================================================================
# Flagged Terms Helper
# ============================================================================

def is_term_flagged_by_critic(tool_context: Any, term: str) -> bool:
    """
    Scans the session history backwards to verify if the given term was flagged
    by the critic_agent in the most recent iteration.

    ADK stores LlmAgent structured output in two possible places:
      1. event.output  — a parsed Pydantic model (sometimes populated)
      2. event.content.parts[i].text — a raw JSON string (always present)
    We check both so the guard never mistakenly blocks a legitimately flagged term.
    """
    import json as _json

    def _extract_flagged(ev) -> list[str]:
        result: list[str] = []

        # Path 1: parsed output object
        if ev.output:
            if hasattr(ev.output, "flagged_terms"):
                result.extend(ev.output.flagged_terms)
            elif isinstance(ev.output, dict):
                result.extend(ev.output.get("flagged_terms", []))

        # Path 2: raw text JSON in content.parts
        if not result and ev.content:
            for part in (ev.content.parts or []):
                text = getattr(part, "text", None)
                if not text:
                    continue
                try:
                    parsed = _json.loads(text)
                    if isinstance(parsed, dict):
                        result.extend(parsed.get("flagged_terms", []))
                except (_json.JSONDecodeError, TypeError):
                    pass

        return result

    term_clean = term.strip().lower()
    for event in reversed(tool_context.session.events):
        if event.author == "critic_agent":
            flagged_terms = _extract_flagged(event)
            if flagged_terms:
                for ft in flagged_terms:
                    ft_clean = str(ft).strip().lower()
                    if term_clean in ft_clean or ft_clean in term_clean:
                        return True
                # Found the most recent critic event — stop searching.
                # If the term wasn't in this event's flagged list, it wasn't flagged.
                return False
    return False


# ============================================================================
# Limited MCP Toolset Wrapper
# ============================================================================

class LimitedMcpToolset(BaseToolset):
    """
    Wraps an McpToolset to enforce:
    1. A maximum limit of 10 external tool calls per pipeline run.
    2. A restriction that lookup tools can only be called on terms flagged by the critic.
    """
    def __init__(self, mcp_toolset: McpToolset, limit: int = 10):
        super().__init__(
            tool_filter=mcp_toolset.tool_filter,
            tool_name_prefix=mcp_toolset.tool_name_prefix
        )
        self._mcp_toolset = mcp_toolset
        self._limit = limit
        
    async def get_tools(self, readonly_context: Optional[Any] = None) -> List[Any]:
        tools = await self._mcp_toolset.get_tools(readonly_context)
        wrapped_tools = []
        for tool in tools:
            wrapped_tools.append(self._wrap_tool(tool))
        return wrapped_tools
        
    def _wrap_tool(self, tool: Any) -> Any:
        # Create a shallow copy of the tool to avoid modifying the cached tool directly
        tool_copy = copy.copy(tool)
        original_run_async = tool_copy.run_async
        limit = self._limit
        tool_name = tool_copy.name
        
        async def limited_run_async(*, args: dict[str, Any], tool_context: Any) -> Any:
            # 1. Flagged terms enforcement for lookup tools
            is_lookup_tool = "lookup_period_term" in tool_name or "lookup_proper_noun" in tool_name
            if is_lookup_tool:
                term = args.get("term") or args.get("name_fragment")
                if not term:
                    return "Error: No term or name fragment provided to the lookup tool."
                
                if not is_term_flagged_by_critic(tool_context, term):
                    return (
                        f"Error: The term '{term}' was not flagged by the critic agent in the last review. "
                        "You are only allowed to research terms that the critic agent has explicitly flagged."
                    )
            
            # 2. Call count limit enforcement
            current_calls = tool_context.state.get("mcp_call_count", 0)
            if current_calls >= limit:
                return f"Error: Maximum number of external lookup calls ({limit}) reached. Tool call blocked."
            
            tool_context.state["mcp_call_count"] = current_calls + 1
            return await original_run_async(args=args, tool_context=tool_context)
            
        tool_copy.run_async = limited_run_async
        return tool_copy

    async def close(self) -> None:
        await self._mcp_toolset.close()

# ============================================================================
# Callbacks
# ============================================================================

def critic_after_callback(callback_context: Context) -> Optional[str]:
    """
    Callback executed after the Critic Agent runs.
    ADK requires the parameter to be named exactly 'callback_context'.
    If the critic's status is 'pass', it escalates the event to exit the LoopAgent early.
    """
    output = callback_context.output
    if output:
        status = getattr(output, "status", None)
        if status == "pass":
            callback_context._event_actions.escalate = True
            return "Critic approved the transcript. Exiting refinement loop."

        if isinstance(output, dict) and output.get("status") == "pass":
            callback_context._event_actions.escalate = True
            return "Critic approved the transcript. Exiting refinement loop."

    return None

def get_image_path(callback_context: Context) -> Optional[str]:
    """Extracts the image path from the session state or user messages."""
    # 1. Check if it's in the state
    if "image_path" in callback_context.state:
        return callback_context.state["image_path"]

    # 2. Check in user_content (new message)
    if callback_context.user_content:
        for part in callback_context.user_content.parts:
            if part.text:
                for word in part.text.split():
                    word_clean = word.strip("'\"(),")
                    if word_clean.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.tif')):
                        return word_clean

    # 3. Check in session events
    for event in callback_context.session.events:
        if event.author == "user" and event.content:
            for part in event.content.parts:
                if part.text:
                    for word in part.text.split():
                        word_clean = word.strip("'\"(),")
                        if word_clean.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.tif')):
                            return word_clean

    return None

def pipeline_before_callback(callback_context: Context) -> Optional[str]:
    """
    Callback executed before the root pipeline runs.
    ADK requires the parameter to be named exactly 'callback_context'.
    Validates the upload image and halts the pipeline immediately if validation fails.
    """
    image_path = get_image_path(callback_context)
    if not image_path:
        return "Error: No image path found in the input or session state."

    # Run validation using the lexicon server tool directly
    validation_result = validate_upload(image_path)
    if not validation_result.get("valid"):
        return f"Error: Image validation failed. Reason: {validation_result.get('reason')}"

    # Store the validated path in state for downstream agents
    callback_context.state["validated_image_path"] = image_path
    return None


def rate_limit_after_callback(callback_context: Context) -> Optional[str]:
    """
    After-agent callback that sleeps to respect the free-tier RPM quota.
    ADK requires the parameter to be named exactly 'callback_context'.
    Set GEMINI_RATE_DELAY=0 in cursive_decoder/.env to disable on paid tiers.
    """
    import time
    if RATE_LIMIT_DELAY_SECS > 0:
        logger.info("Rate-limit throttle: sleeping %.1fs after %s",
                    RATE_LIMIT_DELAY_SECS, callback_context.agent_name)
        time.sleep(RATE_LIMIT_DELAY_SECS)
    return None

# ============================================================================
# MCP Connection & Toolset Setup
# ============================================================================

# Connect to the local lexicon server as a subprocess
lexicon_toolset = McpToolset(
    connection_params=StdioConnectionParams(
        server_params=StdioServerParameters(
            command=sys.executable,
            args=[os.path.abspath(os.path.join(os.path.dirname(__file__), "../mcp_server/lexicon_server.py"))]
        )
    )
)

# Wrap with our call-limiting and flagging-enforcing toolset
limited_lexicon_toolset = LimitedMcpToolset(lexicon_toolset, limit=10)

# ============================================================================
# Agent Definitions
# ============================================================================

transcriber_agent = LlmAgent(
    model=MODEL,
    name='transcriber_agent',
    description='Transcribes handwritten cursive images and flags low-confidence words.',
    instruction=(
        "You are an expert paleographer and archivist specializing in transcribing historical handwritten cursive documents.\n"
        "Your task is to transcribe the provided image of cursive text.\n"
        "Transcribe the text as accurately as possible, preserving original line breaks, spelling, and punctuation.\n"
        "If you encounter words or phrases that are smudged, faded, use archaic spelling, or are proper nouns that you are unsure of, "
        "transcribe your best guess and flag them in the `flagged_terms` list with a brief reason.\n\n"
        "If there are research findings provided in the history, integrate them to improve the accuracy of the transcription."
    ),
    output_schema=TranscriberOutput,
    after_agent_callback=rate_limit_after_callback,
)

loop_transcriber_agent = LlmAgent(
    model=MODEL,
    name='loop_transcriber_agent',
    description='Re-transcribes handwritten cursive images integrating research findings.',
    instruction=(
        "You are an expert paleographer and archivist specializing in transcribing historical handwritten cursive documents.\n"
        "Your task is to transcribe the provided image of cursive text.\n"
        "Transcribe the text as accurately as possible, preserving original line breaks, spelling, and punctuation.\n"
        "If you encounter words or phrases that are smudged, faded, use archaic spelling, or are proper nouns that you are unsure of, "
        "transcribe your best guess and flag them in the `flagged_terms` list with a brief reason.\n\n"
        "If there are research findings provided in the history, integrate them to improve the accuracy of the transcription."
    ),
    output_schema=TranscriberOutput,
    after_agent_callback=rate_limit_after_callback,
)

critic_agent = LlmAgent(
    model=MODEL,
    name='critic_agent',
    description='Reviews the draft transcript and decides if historical research is required.',
    instruction=(
        "You are a transcription reviewer. Your job is to review the draft transcription and the list of flagged low-confidence terms.\n"
        "Decide if the transcription is confident and accurate enough to pass, or if it needs historical/contextual research.\n"
        "If you are confident that the transcript is correct, return status 'pass'.\n"
        "If there are proper nouns, place names, or archaic terms that look uncertain and could benefit from dictionary or historical lookup, "
        "return status 'needs_research' and list the terms in `flagged_terms`."
    ),
    output_schema=CriticOutput,
    # Run both: the escalation logic to exit the loop, then the rate-limit sleep.
    after_agent_callback=[critic_after_callback, rate_limit_after_callback],
)

research_agent = LlmAgent(
    model=MODEL,
    name='research_agent',
    description='Researches flagged terms using historical dictionaries and proper noun databases.',
    instruction=(
        "You are a historical researcher. Your job is to take the list of flagged terms that need research, "
        "and look them up using your tools.\n"
        "For each term, extract its context (the surrounding sentence) from the draft transcript and pass both the term and the context as arguments to the appropriate tool.\n"
        "You must ONLY call the lookup tools for terms that have been explicitly flagged by the critic agent in the most recent review. "
        "Do not perform lookups for any other terms."
    ),
    tools=[limited_lexicon_toolset],
    output_schema=ResearchOutput,
    after_agent_callback=rate_limit_after_callback,
)

refine_loop = LoopAgent(
    name='refine_loop',
    description='Iteratively reviews, researches, and refines the transcription.',
    sub_agents=[critic_agent, research_agent, loop_transcriber_agent],
    max_iterations=3,
)

editor_agent = LlmAgent(
    model=MODEL,
    name='editor_agent',
    description='Finalizes the transcription and compiles the decision/correction log.',
    instruction=(
        "You are the final editor. Your job is to take the final transcription draft and the history of corrections "
        "(including research findings).\n"
        "Produce:\n"
        "1. A clean, polished final transcript.\n"
        "2. A structured decision log listing each uncertain word, what was tried, and why the final choice was made."
    ),
    output_schema=EditorOutput,
)

# ============================================================================
# Root Agent Pipeline
# ============================================================================

decoder_pipeline = SequentialAgent(
    name='decoder_pipeline',
    description='A multi-agent pipeline that transcribes, refines, and finalizes cursive documents.',
    sub_agents=[transcriber_agent, refine_loop, editor_agent],
    before_agent_callback=pipeline_before_callback,
)

# Set the root agent for the ADK project
root_agent = decoder_pipeline


