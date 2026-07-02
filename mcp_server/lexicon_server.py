import os
import difflib
from typing import Dict, List
from mcp.server.fastmcp import FastMCP
from PIL import Image

# Initialize FastMCP server
mcp = FastMCP("Lexicon Server")

# 1. Historical and period-specific term dictionary
PERIOD_GLOSSARY = {
    "hath": "has (archaic third-person singular present of have)",
    "doth": "does (archaic third-person singular present of do)",
    "quoth": "said (archaic past tense, used before the subject)",
    "heretofore": "before now; up to this time",
    "fortnight": "a period of two weeks (14 days)",
    "anon": "soon; shortly; in a short time",
    "ye": "the (when representing the thorn character 'þ') or 'you' (plural second-person pronoun)",
    "tis": "it is",
    "shilling": "historical British coin worth 12 pence (1/20th of a pound)",
    "pence": "plural of penny; historical British currency",
    "inst.": "instant (of the current month, e.g., 'on the 12th inst.')",
    "ult.": "ultimo (of the previous month, e.g., 'on the 5th ult.')",
    "prox.": "proximo (of the next month, e.g., 'on the 2nd prox.')",
    "viz.": "videlicet; namely; that is to say; to wit",
    "obdt.": "obedient (commonly used in letter sign-offs like 'your obdt. servant')",
    "servt.": "servant (commonly used in letter sign-offs like 'your obdt. servant')",
    "afft.": "affectionate (commonly used in letters like 'your afft. brother')",
    "favor": "a letter or communication (e.g., 'your favor of the 10th has arrived')",
    "recd.": "received",
    "hond.": "honored",
    "gents": "gentlemen",
    "capn.": "captain"
}

# 2. Historical proper nouns database
HISTORICAL_PROPER_NOUNS = [
    # People
    "Abraham Lincoln",
    "George Washington",
    "Thomas Jefferson",
    "Ulysses S. Grant",
    "Robert E. Lee",
    "Stonewall Jackson",
    "Benjamin Franklin",
    "Alexander Hamilton",
    "John Adams",
    "James Madison",
    # Places
    "Gettysburg",
    "Washington",
    "Richmond",
    "Philadelphia",
    "Boston",
    "Mississippi",
    "Potomac",
    "Virginia",
    "Pennsylvania",
    "Maryland",
    "Massachusetts",
    "New York",
    "Appomattox",
    "Fort Sumter",
    "Charleston",
    "Savannah"
]

@mcp.tool()
def lookup_period_term(term: str, approx_era: str = "19th century") -> str:
    """
    Looks up the likely meaning, correct spelling, or expansion of an archaic or period-specific word/abbreviation.
    
    Args:
        term: The archaic term or abbreviation to look up.
        approx_era: The approximate historical era of the document (e.g., '19th century').
    """
    term_clean = term.strip().lower().rstrip(".")
    
    # Try exact match first
    if term_clean in PERIOD_GLOSSARY:
        return f"Found exact match for '{term}' (Era: {approx_era}): {PERIOD_GLOSSARY[term_clean]}"
    
    # Try fuzzy matching against keys
    close_matches = difflib.get_close_matches(term_clean, PERIOD_GLOSSARY.keys(), n=3, cutoff=0.6)
    if close_matches:
        suggestions = [f"'{m}' ({PERIOD_GLOSSARY[m]})" for m in close_matches]
        return f"Term '{term}' not found. Did you mean one of these?\n- " + "\n- ".join(suggestions)
    
    return f"Term '{term}' was not found in the local period dictionary. It may be a specific regional variant or spelling variation from the {approx_era}."


@mcp.tool()
def lookup_proper_noun(name_fragment: str, context: str) -> str:
    """
    Tries to identify a likely person, place, or organization name from a partial or illegible spelling
    using the surrounding sentence as context.
    
    Args:
        name_fragment: The partial, misspelled, or illegible name fragment (e.g., 'Gettysbg' or 'Lincn').
        context: The surrounding sentence or paragraph to help resolve the name.
    """
    fragment_clean = name_fragment.strip().lower()
    
    # Fuzzy match fragment against our historical list
    matches = difflib.get_close_matches(name_fragment, HISTORICAL_PROPER_NOUNS, n=3, cutoff=0.5)
    
    if matches:
        response = f"Fuzzy matches found for fragment '{name_fragment}':\n"
        for idx, match in enumerate(matches):
            response += f"{idx+1}. {match} (Confidence: high based on spelling similarities)\n"
        response += f"\nContext provided: \"{context}\""
        return response
        
    return f"No close historical proper nouns found matching '{name_fragment}' in the database. Context: \"{context}\""


@mcp.tool()
def validate_upload(image_path: str) -> dict:
    """
    A security and validation check for uploaded document images.
    Confirms that the file exists, is under 10MB, is a genuine image file (not just extension),
    and does not contain malicious embedded executable payloads.
    
    Args:
        image_path: The absolute or relative path to the image file.
        
    Returns:
        A dict with 'valid' (bool) and 'reason' (str).
    """
    basename = os.path.basename(image_path)

    # 1. Check existence
    if not os.path.exists(image_path):
        return {"valid": False, "reason": f"File does not exist: {basename}"}
        
    # 2. Check file size (limit to 10MB)
    file_size_bytes = os.path.getsize(image_path)
    max_size_bytes = 10 * 1024 * 1024  # 10MB
    if file_size_bytes > max_size_bytes:
        return {"valid": False, "reason": f"File size ({file_size_bytes / (1024*1024):.2f}MB) exceeds the 10MB limit."}
        
    # 3. Verify magic bytes / header
    try:
        with open(image_path, "rb") as f:
            header = f.read(8)
    except Exception as e:
        err_msg = str(e).replace(image_path, basename)
        return {"valid": False, "reason": f"Failed to read file header: {err_msg}"}
        
    # Standard image signatures
    signatures = {
        b"\xff\xd8\xff": "JPEG",
        b"\x89PNG\r\n\x1a\n": "PNG",
        b"GIF87a": "GIF",
        b"GIF89a": "GIF",
        b"II*\x00": "TIFF",
        b"MM\x00*": "TIFF"
    }
    
    is_valid_header = False
    detected_format = "unknown"
    for sig, fmt in signatures.items():
        if header.startswith(sig):
            is_valid_header = True
            detected_format = fmt
            break
            
    if not is_valid_header:
        return {"valid": False, "reason": "Invalid image header. File does not match JPEG, PNG, GIF, or TIFF signatures."}
        
    # 4. Attempt to open and verify with Pillow
    try:
        with Image.open(image_path) as img:
            img.verify()
    except Exception as e:
        err_msg = str(e).replace(image_path, basename)
        return {"valid": False, "reason": f"Pillow image verification failed: {err_msg}. File may be corrupted."}
        
    # 5. Check for embedded executable/script signatures (anti-polyglot/anti-webshell check)
    # Reading the whole file (since it is <10MB) to search for common script tags
    try:
        with open(image_path, "rb") as f:
            content = f.read()
            
        suspicious_patterns = [
            b"<?php",
            b"<script",
            b"#!/bin/sh",
            b"#!/bin/bash",
            b"eval(",
            b"system("
        ]
        
        for pattern in suspicious_patterns:
            if pattern in content:
                return {
                    "valid": False, 
                    "reason": f"Security warning: Suspicious pattern '{pattern.decode(errors='ignore')}' detected in image bytes."
                }
    except Exception as e:
        err_msg = str(e).replace(image_path, basename)
        return {"valid": False, "reason": f"Failed to perform security scanning: {err_msg}"}
        
    return {
        "valid": True, 
        "reason": f"Valid {detected_format} image file. Safety checks passed."
    }


if __name__ == "__main__":
    # Run the FastMCP server over stdio
    mcp.run()
