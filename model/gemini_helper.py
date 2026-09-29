"""
Google Gemini Helper for RTI Expert
====================================
Uses the official google-genai SDK for fast, intelligent legal RTI analysis,
draft generation, and chat advice.
"""

import os
import json
import re
from typing import Optional, Dict, Any
from google import genai
from google.genai import types
from dotenv import load_dotenv

# Automatically load .env if present
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_BASE_DIR)
for _env_path in [os.path.join(_PARENT_DIR, ".env"), os.path.join(_BASE_DIR, ".env")]:
    if os.path.exists(_env_path):
        load_dotenv(_env_path)
        break
else:
    load_dotenv()

import sys

# Ensure UTF-8 output on Windows consoles to prevent charmap errors with rupee symbol or unicode
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite"
]

_client: Optional[genai.Client] = None

def get_api_key() -> Optional[str]:
    """Retrieve Gemini API key from environment."""
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if key and key.strip():
        return key.strip()
    return None


def gemini_is_available() -> bool:
    """Check if Gemini API is configured with a valid key."""
    return get_api_key() is not None


def get_client() -> Optional[genai.Client]:
    """Get or create singleton GenAI Client."""
    global _client
    api_key = get_api_key()
    if not api_key:
        return None
    
    if _client is None:
        try:
            _client = genai.Client(api_key=api_key)
        except Exception as e:
            print(f"[Gemini Client Error] Failed to initialize: {e}")
            return None
    return _client


def ask_gemini(prompt: str, model: Optional[str] = None, json_mode: bool = False) -> str:
    """Send a prompt to Gemini and return string response with automatic model failover."""
    client = get_client()
    if not client:
        raise ValueError("Gemini API key is not configured. Add GEMINI_API_KEY in .env")

    preferred_model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
    models_to_attempt = [preferred_model] + [m for m in FALLBACK_MODELS if m != preferred_model]

    config = None
    if json_mode:
        config = types.GenerateContentConfig(
            response_mime_type="application/json"
        )

    last_error = None
    for attempt_model in models_to_attempt:
        try:
            response = client.models.generate_content(
                model=attempt_model,
                contents=prompt,
                config=config
            )
            return (response.text or "").strip()
        except Exception as e:
            last_error = e
            print(f"[Gemini Model Failover] {attempt_model} failed: {e}. Trying fallback model...")

    raise last_error


def analyze_with_gemini(query: str, model: Optional[str] = None) -> Dict[str, Any]:
    """
    Analyze an RTI query with Gemini.
    Returns:
    {
      "prediction": "accepted" | "rejected",
      "confidence": float (0.0 to 1.0),
      "risk_level": "low" | "medium" | "high",
      "reason": str,
      "source": "gemini"
    }
    """
    prompt = f"""You are a specialized legal assistant checking queries under the Indian Right to Information (RTI) Act, 2005.
Analyze the following RTI query and predict if it is likely to be accepted or rejected by a Public Information Officer (PIO).

Key RTI Rejection grounds (Section 8 & 9):
- Personal/private info of individuals (salary slips, personal addresses, phone numbers, Aadhaar, PAN)
- Third-party private information without larger public interest
- National security, defense, foreign relations, intelligence agencies (Section 24)
- Cabinet deliberations, internal file notings of delicate policy
- Ongoing investigation or contempt of court
- Vague, ambiguous, or hypothetical questions (RTI requires requesting available material records, not 'why' or 'what if')

RTI Query: "{query}"

Output ONLY a JSON object with this exact structure:
{{
  "prediction": "accepted" or "rejected",
  "confidence": <float between 0.0 and 1.0>,
  "risk_level": "low" or "medium" or "high",
  "reason": "<one sentence explaining the primary reason>"
}}"""

    raw = ask_gemini(prompt, model=model, json_mode=True)
    try:
        data = json.loads(raw)
    except Exception:
        match = re.search(r'\{.*?\}', raw, re.DOTALL)
        if match:
            data = json.loads(match.group())
        else:
            raise ValueError(f"Could not parse JSON response from Gemini: {raw[:200]}")

    pred = str(data.get("prediction", "")).lower()
    if pred not in ("accepted", "rejected"):
        pred = "rejected"

    try:
        conf = float(data.get("confidence", 0.5))
        conf = max(0.0, min(1.0, round(conf, 4)))
    except Exception:
        conf = 0.5

    risk = str(data.get("risk_level", "")).lower()
    if risk not in ("low", "medium", "high"):
        rejection_prob = conf if pred == "rejected" else 1.0 - conf
        if rejection_prob < 0.4:
            risk = "low"
        elif rejection_prob < 0.7:
            risk = "medium"
        else:
            risk = "high"

    return {
        "prediction": pred,
        "confidence": conf,
        "risk_level": risk,
        "reason": data.get("reason", ""),
        "source": "gemini"
    }


def generate_draft_with_gemini(query: str, model: Optional[str] = None) -> Dict[str, str]:
    """
    Generate rejection risks and a professionally rewritten RTI draft in a single fast call.
    Returns:
    {
      "insights": "1. ...\n2. ...",
      "improved_draft": "To: The Public Information Officer..."
    }
    """
    prompt = f"""You are an expert Right to Information (RTI) legal consultant in India.
Analyze the citizen's RTI query below.

1. Provide 2-3 concise, bulleted reasons explaining potential risks or reasons for rejection under the RTI Act, 2005.
2. Provide a professionally rewritten RTI application that:
   - Addresses the Public Information Officer (PIO)
   - Specifically requests certified copies of official records/documents
   - Rephrases vague inquiries into precise, legally valid RTI questions
   - Cites Section 6(1) of the RTI Act, 2005

RTI Query:
"{query}"

Respond with ONLY a valid JSON object matching this schema:
{{
  "insights": "1. First reason\\n2. Second reason\\n3. Third reason",
  "improved_draft": "Complete professional RTI application text with proper formal greetings and formatting."
}}"""

    raw = ask_gemini(prompt, model=model, json_mode=True)
    try:
        data = json.loads(raw)
        insights = data.get("insights", "")
        if isinstance(insights, list):
            insights = "\n".join(f"{i+1}. {item}" for i, item in enumerate(insights))
        
        return {
            "insights": str(insights).strip(),
            "improved_draft": str(data.get("improved_draft", "")).strip()
        }
    except Exception as e:
        print(f"[Gemini Draft Parsing Error] {e}: {raw[:200]}")
        # Fallback to plain prompt if structured JSON failed
        insights_prompt = f"Briefly list 2-3 reasons why this RTI query might be rejected under the RTI Act 2005:\n\n{query}"
        draft_prompt = f"Rewrite this RTI application to be formal, specific, and cite the RTI Act 2005. Return only the rewritten application:\n\n{query}"
        return {
            "insights": ask_gemini(insights_prompt, model=model),
            "improved_draft": ask_gemini(draft_prompt, model=model)
        }


def chat_with_gemini(query: str, context: str = "", model: Optional[str] = None) -> str:
    """Answer citizen RTI questions with full context awareness."""
    system_instruction = (
        "You are an expert, professional, and friendly legal advisor assisting Indian citizens with their Right to Information (RTI) queries.\n"
        "You provide actionable, practical guidance under the RTI Act, 2005.\n"
        "Always be concise, clear, and polite. Use bullet points for readability."
    )

    prompt = f"""{system_instruction}

Context of current RTI draft & analysis:
{context}

Citizen Question:
{query}

Please provide a direct, helpful, and structured answer:"""

    return ask_gemini(prompt, model=model)
