"""
RTI Rejection Prediction Model — REST API (Gemini + Local Fallback Edition)
==========================================================================
Uses Google Gemini API for fast, intelligent reasoning with automatic
fallback to local Ollama and scikit-learn models.

Setup:
    1. Add GEMINI_API_KEY in .env (or run Ollama offline)
    2. Install dependencies         →  pip install flask flask-cors requests scikit-learn numpy google-genai python-dotenv
    3. Run this file                →  python api.py

Endpoints:
    GET  /health          → server status + gemini / ollama connection check
    POST /analyze         → predict single RTI query (Gemini -> Ollama -> Sklearn)
    POST /analyze/gemini  → force Gemini analysis
    POST /analyze/ollama  → force Ollama analysis
    POST /analyze/sklearn → force sklearn model analysis
    POST /analyze/batch   → predict multiple queries
    POST /retrain         → retrain the sklearn model
    GET  /models          → list available ollama models
    POST /api/generate_draft → fast insights and legal draft generation
    POST /chat            → intelligent legal RTI assistant chat
"""

import os
import sys

# Ensure UTF-8 output on Windows consoles to prevent charmap errors
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import json
import re
import requests
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from dotenv import load_dotenv

# Load .env from model/ or parent folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)
for env_candidate in [os.path.join(PARENT_DIR, ".env"), os.path.join(BASE_DIR, ".env")]:
    if os.path.exists(env_candidate):
        load_dotenv(env_candidate)
        break
else:
    load_dotenv()

# Add BASE_DIR to sys.path so model and gemini_helper can be imported
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from model import load_model, predict, train
import gemini_helper
from rag.vector_db import db

app = Flask(__name__)
CORS(app)

MODEL_PATH   = os.path.join(BASE_DIR, "rti_model.pkl")
DATASET_PATH = os.path.join(BASE_DIR, "dataset.json")

# ── Ollama config ──────────────────────────────────────────────────────────────
OLLAMA_URL   = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "tinyllama")   # lightweight fallback model


# ── Load sklearn model on startup ─────────────────────────────────────────────
if not os.path.exists(MODEL_PATH):
    print("[startup] No saved model found — training now …")
    pipeline = train(DATASET_PATH, MODEL_PATH)
else:
    print(f"[startup] Loading sklearn model from {MODEL_PATH}")
    pipeline = load_model(MODEL_PATH)

print(f"[startup] Ollama URL   : {OLLAMA_URL}")
print(f"[startup] Ollama Model : {OLLAMA_MODEL}")


# ── Ollama helpers ─────────────────────────────────────────────────────────────

def ollama_is_running():
    """Check if Ollama server is up."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def get_ollama_models():
    """Return list of locally installed Ollama models."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        data = r.json()
        return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


def ask_ollama(prompt: str, model: str = None) -> str:
    """Send a prompt to Ollama and return the text response."""
    model = model or OLLAMA_MODEL
    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=600
    )
    response.raise_for_status()
    return response.json().get("response", "").strip()


def parse_json_from_text(text: str) -> dict:
    """Safely extract JSON from Ollama response (handles extra text)."""
    # Try direct parse first
    try:
        return json.loads(text)
    except Exception:
        pass
    # Try extracting JSON block with regex
    match = re.search(r'\{.*?\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except Exception:
            pass
    raise ValueError(f"Could not parse JSON from Ollama response: {text[:200]}")


def analyze_with_ollama(query: str, model: str = None) -> dict:
    """
    Use Ollama LLM to analyze an RTI query.
    Returns same format as the sklearn model:
    { prediction, confidence, risk_level }
    """
    prompt = f"""You are a helpful assistant checking RTI (Right to Information) queries for common issues.
Analyze the following RTI query and predict if it will be accepted or rejected by a Public Information Officer.

Rejection signals to check:
- Requests for personal/private info (salary, address, phone, Aadhaar, PAN of individuals)
- Requests for third-party private information
- Queries related to national security, defense, intelligence
- Cabinet deliberations and confidential government notes
- Ongoing investigation or court case details
- Identity of informers or whistleblowers
- Vague, unclear, or meaningless queries

RTI Query: "{query}"

Respond ONLY with a valid JSON object. No explanation, no extra text, just JSON:
{{
  "prediction": "accepted" or "rejected",
  "confidence": a float between 0.0 and 1.0,
  "risk_level": "low" or "medium" or "high"
}}"""

    raw = ask_ollama(prompt, model)
    result = parse_json_from_text(raw)

    # Validate and normalize
    prediction = str(result.get("prediction", "")).lower()
    if prediction not in ("accepted", "rejected"):
        prediction = "rejected"

    confidence = float(result.get("confidence", 0.5))
    confidence = max(0.0, min(1.0, round(confidence, 4)))

    risk_level = str(result.get("risk_level", "")).lower()
    if risk_level not in ("low", "medium", "high"):
        # derive from confidence
        rejection_prob = confidence if prediction == "rejected" else 1 - confidence
        if rejection_prob < 0.4:
            risk_level = "low"
        elif rejection_prob < 0.7:
            risk_level = "medium"
        else:
            risk_level = "high"

    return {
        "prediction": prediction,
        "confidence": confidence,
        "risk_level": risk_level,
        "source": "ollama"
    }


def analyze_with_sklearn(query: str) -> dict:
    """Fallback to sklearn model if Ollama is unavailable."""
    result = predict(query, pipeline)
    result["source"] = "sklearn"
    return result


def smart_analyze(query: str, model: str = None) -> dict:
    """
    Primary: Google Gemini API (fast, highly intelligent).
    Fallback 1: Ollama local model (if offline/local).
    Fallback 2: Scikit-learn trained model.
    """
    # 1. Try Gemini
    if gemini_helper.gemini_is_available():
        try:
            return gemini_helper.analyze_with_gemini(query, model=model)
        except Exception as e:
            print(f"[gemini] Analysis error: {e} — falling back to Ollama/sklearn")

    # 2. Try Ollama
    if ollama_is_running():
        try:
            return analyze_with_ollama(query, model)
        except Exception as e:
            print(f"[ollama] Analysis error: {e} — falling back to sklearn")

    # 3. Fallback to Sklearn
    return analyze_with_sklearn(query)

def is_rti_query(q):
    keywords = [
        "rti", "information", "beneficiary", "salary",
        "government record", "scheme", "details of employees",
        "job card", "wages", "pension"
    ]
    return any(k in q.lower() for k in keywords)


def is_greeting(q):
    return q.lower() in ["hi", "hello", "hey"]


def is_smalltalk(q):
    smalltalk = [
        "how are you", "who are you",
        "what can you do", "good morning"
    ]
    return any(x in q.lower() for x in smalltalk)

# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    gemini_up = gemini_helper.gemini_is_available()
    ollama_up = ollama_is_running()
    active_provider = "gemini" if gemini_up else ("ollama" if ollama_up else "sklearn")
    
    return jsonify({
        "status"         : "ok",
        "model"          : "RTI Rejection Predictor v3.0 (Gemini + Local Fallback)",
        "active_provider": active_provider,
        "gemini"         : "connected" if gemini_up else "missing_api_key",
        "gemini_model"   : os.environ.get("GEMINI_MODEL", "gemini-1.5-flash"),
        "ollama"         : "connected" if ollama_up else "offline",
        "ollama_url"     : OLLAMA_URL,
        "ollama_model"   : OLLAMA_MODEL,
        "sklearn_model"  : "loaded"
    })


@app.route("/analyze/gemini", methods=["POST"])
def analyze_gemini_only():
    """
    POST /analyze/gemini
    Force Gemini analysis only — no fallback.
    """
    body = request.get_json(silent=True)
    if not body or "query" not in body:
        return jsonify({"error": "Missing 'query' field."}), 400

    query = str(body["query"]).strip()
    if not query:
        return jsonify({"error": "Query cannot be empty."}), 400

    if not gemini_helper.gemini_is_available():
        return jsonify({"error": "Gemini API key is not configured. Set GEMINI_API_KEY in .env"}), 503

    try:
        result = gemini_helper.analyze_with_gemini(query, body.get("model"))
        return jsonify(result), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/models", methods=["GET"])
def list_models():
    """List all locally available Ollama models."""
    models = get_ollama_models()
    return jsonify({
        "ollama_models" : models,
        "current_model" : OLLAMA_MODEL,
        "ollama_url"    : OLLAMA_URL
    })


@app.route("/analyze", methods=["POST"])
def analyze():
    """
    POST /analyze
    Body: { "query": "...", "model": "llama3" (optional) }
    Response: { "prediction": "...", "confidence": ..., "risk_level": "...", "source": "ollama|sklearn" }
    """
    body = request.get_json(silent=True)
    if not body or "query" not in body:
        return jsonify({"error": "Missing 'query' field."}), 400

    query = str(body["query"]).strip()
    if not query:
        return jsonify({"error": "Query cannot be empty."}), 400

    model = body.get("model", None)

    try:
        result = smart_analyze(query, model)
        return jsonify(result), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/analyze/ollama", methods=["POST"])
def analyze_ollama_only():
    """
    POST /analyze/ollama
    Force Ollama only — no sklearn fallback.
    Body: { "query": "...", "model": "llama3" (optional) }
    """
    body = request.get_json(silent=True)
    if not body or "query" not in body:
        return jsonify({"error": "Missing 'query' field."}), 400

    query = str(body["query"]).strip()
    model = body.get("model", None)

    if not ollama_is_running():
        return jsonify({"error": f"Ollama is not running at {OLLAMA_URL}. Run: ollama serve"}), 503

    try:
        result = analyze_with_ollama(query, model)
        return jsonify(result), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/analyze/sklearn", methods=["POST"])
def analyze_sklearn_only():
    """
    POST /analyze/sklearn
    Force sklearn model only — no Ollama.
    """
    body = request.get_json(silent=True)
    if not body or "query" not in body:
        return jsonify({"error": "Missing 'query' field."}), 400

    query = str(body["query"]).strip()
    result = analyze_with_sklearn(query)
    return jsonify(result), 200


@app.route("/analyze/batch", methods=["POST"])
def analyze_batch():
    """
    POST /analyze/batch
    Body: { "queries": ["query1", "query2", ...], "model": "llama3" (optional) }
    Response: { "results": [...] }
    """
    body = request.get_json(silent=True)
    if not body or "queries" not in body:
        return jsonify({"error": "Missing 'queries' field."}), 400

    queries = body["queries"]
    if not isinstance(queries, list) or len(queries) == 0:
        return jsonify({"error": "'queries' must be a non-empty list."}), 400

    model = body.get("model", None)
    results = []
    for q in queries:
        if not isinstance(q, str) or not q.strip():
            results.append({"error": "Invalid query"})
        else:
            try:
                results.append(smart_analyze(q.strip(), model))
            except Exception as e:
                results.append({"error": str(e)})

    return jsonify({"results": results}), 200


@app.route("/retrain", methods=["POST"])
def retrain():
    """Retrain the sklearn model with current dataset.json."""
    global pipeline
    try:
        pipeline = train(DATASET_PATH, MODEL_PATH)
        return jsonify({"status": "retrained successfully"}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/similar_cases", methods=["GET", "POST"])
def similar_cases():
    query = ""
    filter_type = None
    limit = 10

    if request.method == "POST":
        body = request.get_json(silent=True) or {}
        query = str(body.get("query", "")).strip()
        filter_type = body.get("filter") or body.get("decision")
        limit = int(body.get("limit") or body.get("top_k") or 10)
    else:
        query = str(request.args.get("query", "")).strip()
        filter_type = request.args.get("filter") or request.args.get("decision")
        limit = int(request.args.get("limit", 10))

    try:
        total_count = db.collection.count()
        if not query or query == "*":
            cases = db.browse_cases(limit=limit, filter_type=filter_type)
        else:
            cases = db.search_cases(query, top_k=limit, filter_type=filter_type)

        return jsonify({
            "cases": cases,
            "total_cases": total_count,
            "query": query,
            "filter": filter_type or "all"
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/case_pdf/<path:case_id>", methods=["GET"])
def get_case_pdf(case_id):
    """Serve a PDF for a specific case."""
    # 1. Check test1.1/raw test/
    RAW_TEST_DIR = os.path.join(os.path.dirname(BASE_DIR), "raw test")
    pdf_path = os.path.join(RAW_TEST_DIR, case_id)
    if os.path.exists(pdf_path):
        return send_file(pdf_path, mimetype="application/pdf")
        
    # 2. Check raw info to train/rti appeals and replies in pdf/
    RAW_TRAIN_DIR = os.path.join(os.path.dirname(os.path.dirname(BASE_DIR)), "raw info to train", "rti appeals and replies in pdf")
    pdf_path_train = os.path.join(RAW_TRAIN_DIR, case_id)
    if os.path.exists(pdf_path_train):
        return send_file(pdf_path_train, mimetype="application/pdf")

    # 3. Fallback to dummy
    fallback_path = os.path.join(BASE_DIR, "dummy.pdf")
    if os.path.exists(fallback_path):
        return send_file(fallback_path, mimetype="application/pdf")
    return jsonify({"error": "PDF not found"}), 404

@app.route("/api/analyze_fast", methods=["POST"])
def analyze_fast():
    body = request.get_json(silent=True)
    if not body or "query" not in body:
        return jsonify({"error": "Missing 'query'"}), 400
        
    query = str(body["query"]).strip()
    if not query:
        return jsonify({"error": "Query cannot be empty."}), 400
        
    try:
        # 1. Get Prediction (Fast: Sklearn or Gemini if specified)
        result = analyze_with_sklearn(query)
        
        # 2. Get Similar Cases (Fast)
        cases = db.search_cases(query, top_k=3)
                
        return jsonify({
            "prediction": result["prediction"],
            "confidence": result["confidence"],
            "cases": cases
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/generate_draft", methods=["POST"])
def generate_draft():
    body = request.get_json(silent=True)
    if not body or "query" not in body:
        return jsonify({"error": "Missing 'query'"}), 400
        
    query = str(body["query"]).strip()
    try:
        # 1. Primary: Google Gemini API (super fast: 1-2s)
        if gemini_helper.gemini_is_available():
            try:
                res = gemini_helper.generate_draft_with_gemini(query)
                return jsonify(res), 200
            except Exception as e:
                print(f"[Gemini Generate Draft Error] {e} — falling back to Ollama")

        # 2. Fallback: Ollama local model
        insights = ""
        improved_draft = ""
        if ollama_is_running():
            try:
                insights = ask_ollama(f"Briefly list 2-3 reasons why this RTI query might be rejected:\n\n{query}")
            except Exception as e:
                print(f"[Ollama Error Insights] {e}")
                insights = "AI Insights unavailable (local Ollama timeout)."
                
            try:
                improved_draft = ask_ollama(f"Rewrite this RTI application to be more specific, professional, and less likely to be rejected. Return only the rewritten text.\n\nOriginal:\n{query}")
            except Exception as e:
                print(f"[Ollama Error Draft] {e}")
                improved_draft = "AI Drafting unavailable (local Ollama timeout)."
        else:
            insights = "1. AI cloud key not configured and local Ollama is offline.\n2. Add GEMINI_API_KEY to .env for instant AI insights and drafting."
            improved_draft = (
                f"To:\nThe Public Information Officer (PIO)\n\n"
                f"Subject: Request for Information under Section 6(1) of the RTI Act, 2005\n\n"
                f"Respected Sir/Madam,\n\n"
                f"I request you to kindly furnish certified copies and information regarding the following matter:\n"
                f"1. {query}\n\n"
                f"I am a citizen of India and have attached the required RTI application fee.\n\n"
                f"Yours faithfully,\n[Applicant Name]"
            )
            
        return jsonify({
            "insights": insights,
            "improved_draft": improved_draft
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

import PyPDF2
import io

@app.route("/api/upload", methods=["POST"])
def upload_file():
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400
        
    try:
        text = ""
        if file.filename.lower().endswith('.pdf'):
            reader = PyPDF2.PdfReader(file)
            for page in reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
        else:
            text = file.read().decode("utf-8")
            
        return jsonify({"text": text.strip()}), 200
    except Exception as e:
        return jsonify({"error": f"Failed to parse file: {str(e)}"}), 500

@app.route("/chat", methods=["POST"])
def chat():
    body = request.get_json(silent=True)

    if not body or "query" not in body:
        return jsonify({"error": "Missing query"}), 400

    query = body["query"].strip()
    q = query.lower()
    
    context = body.get("context", "")

    # ── 1. FAST RULE-BASED INTENT (NO LLM) ──
    if q in ["hi", "hello", "hey"]:
        return jsonify({"reply": "Hey 👋 I'm your RTI assistant. How can I help you with your case today?"})

    if q in ["bye", "goodbye"]:
        return jsonify({"reply": "Goodbye 👋"})

    # ── 2. PRIMARY: GOOGLE GEMINI ──
    if gemini_helper.gemini_is_available():
        try:
            reply = gemini_helper.chat_with_gemini(query, context)
            return jsonify({"reply": reply})
        except Exception as e:
            print(f"[Gemini Chat Error] {e} — falling back to Ollama")

    # ── 3. FALLBACK: OLLAMA ──
    try:
        if ollama_is_running():
            system_prompt = f"""
You are a helpful and professional assistant assisting Indian citizens with their Right to Information (RTI) queries. 
You provide guidance on how to better structure applications under the RTI Act, 2005.

Here is the context of the user's current RTI document and our model's analysis:
{context}

Please answer the user's question directly based on this context. Be friendly, clear, and easy-to-understand. 
Keep your response concise and structured. Use bullet points if necessary.
"""
            reply = ask_ollama(f"{system_prompt}\n\nUSER QUESTION:\n{query}")
            return jsonify({"reply": reply})
        else:
            return jsonify({
                "reply": "I'm sorry, the AI service is currently unavailable. Please configure GEMINI_API_KEY in .env or start Ollama locally ('ollama serve')."
            }), 200
    except Exception as e:
        print(f"[Chat Error] {e}")
        return jsonify({"reply": "I'm sorry, the AI advisor timed out. Please try again or verify your connection."}), 200

if __name__ == "__main__":
    gemini_status = "ONLINE (Ready)" if gemini_helper.gemini_is_available() else "KEY MISSING (Set GEMINI_API_KEY in .env)"
    ollama_status = "ONLINE" if ollama_is_running() else "OFFLINE"
    
    active_engine = "Google Gemini (Cloud)" if gemini_helper.gemini_is_available() else ("Ollama (Local)" if ollama_is_running() else "Scikit-Learn (Offline ML)")

    print("\n" + "="*60)
    print("   RTI Expert API — Gemini + Local Fallback Edition")
    print("="*60)
    print(f"  Google Gemini : {gemini_status}")
    print(f"  Ollama        : {OLLAMA_URL} ({ollama_status})")
    print(f"  Active Engine : {active_engine}")
    print("  Routes        : /health  /analyze  /analyze/gemini  /analyze/ollama")
    print("                : /api/generate_draft  /chat  /api/similar_cases")
    print("="*60 + "\n")
    app.run(debug=True, port=5000)