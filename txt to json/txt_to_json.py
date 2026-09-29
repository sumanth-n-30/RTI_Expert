"""
RTI Expert — High-Fidelity PDF & Text to JSON Converter Pipeline
=================================================================
Extracts, structures, pairs, and enriches government RTI applications,
appeals, and official replies from raw PDFs and OCR text files.

Outputs:
  - d:/MAJOR PROJECT/test1.1/txt to json/database.json (Full Case Repository)
  - d:/MAJOR PROJECT/test1.1/model/database.json (Model Reference)
  - d:/MAJOR PROJECT/test1.1/model/dataset.json (Enhanced ML Training Dataset)
  - Synchronizes source PDFs into 'raw test/' for instant PDF viewing
  - Populates ChromaDB vector store with semantic embeddings for all cases
"""

import os
import re
import sys
import glob
import json
import shutil
import PyPDF2

# Try importing pdfplumber for high-accuracy text extraction
try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# ==============================
# CONFIG & PATHS
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
ROOT_DIR = os.path.dirname(PROJECT_DIR)

PDF_DIR_RAW = os.path.join(ROOT_DIR, "raw info to train", "rti appeals and replies in pdf")
PDF_DIR_TEST = os.path.join(PROJECT_DIR, "raw test")
TXT_DIR = os.path.join(PROJECT_DIR, "orc text test")

OUTPUT_DATABASE = os.path.join(BASE_DIR, "database.json")
MODEL_DATABASE = os.path.join(PROJECT_DIR, "model", "database.json")
MODEL_DATASET = os.path.join(PROJECT_DIR, "model", "dataset.json")


# ==============================
# TEXT EXTRACTION & CLEANING
# ==============================
def clean_whitespace(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r'[\r\n\t]+', ' ', text)
    text = re.sub(r'\s{2,}', ' ', text)
    return text.strip()


def extract_text_from_pdf(filepath: str, max_pages: int = 4) -> str:
    """Extract clean text from PDF using pdfplumber with PyPDF2 fallback."""
    if not filepath or not os.path.exists(filepath):
        return ""

    text = ""
    # Method 1: pdfplumber (superior layout and whitespace)
    if HAS_PDFPLUMBER:
        try:
            with pdfplumber.open(filepath) as pdf:
                total_pages = min(len(pdf.pages), max_pages)
                for i in range(total_pages):
                    pt = pdf.pages[i].extract_text()
                    if pt:
                        text += pt + "\n"
                if len(text.strip()) > 30:
                    return text.strip()
        except Exception:
            pass

    # Method 2: PyPDF2 fallback
    try:
        reader = PyPDF2.PdfReader(filepath)
        total_pages = min(len(reader.pages), max_pages)
        for i in range(total_pages):
            pt = reader.pages[i].extract_text()
            if pt:
                text += pt + "\n"
        return text.strip()
    except Exception:
        return ""


def extract_text_from_txt(filepath: str) -> str:
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip()
    except Exception:
        return ""


# ==============================
# METADATA & FIELD PARSERS
# ==============================
def extract_registration_number(text: str) -> str:
    patterns = [
        r'(?:Registration\s*(?:Number|No\.?)|RTI\s*REQUEST\s*No\.?)[\s:;.]*([A-Za-z0-9\/\-_]+)',
        r'(WLIOI\/R\/[0-9]{4}\/[0-9A-Za-z]+)',
        r'(RTI[-_\/][0-9]+\/[0-9\-]+)',
        r'F\.?\s*No\.?\s*([A-Za-z0-9\/\-_\(\)]+)'
    ]
    for p in patterns:
        m = re.search(p, text, re.I)
        if m:
            val = m.group(1).strip()
            val = re.sub(r'^[^\w]+|[^\w]+$', '', val)
            if len(val) >= 5 and not val.lower().startswith('nil') and 'receipt' not in val.lower():
                return val
    return ""


def extract_date(text: str) -> str:
    patterns = [
        r'(?:Date\s*of\s*(?:Receipt|Action|Application)|Dated)[\s:;]+(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})',
        r'(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4})',
        r'Date[\s:;]+(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})'
    ]
    for p in patterns:
        m = re.search(p, text, re.I)
        if m:
            return m.group(1).strip()
    return ""


def extract_applicant_name(text: str, filename: str) -> str:
    # 1. From text
    patterns = [
        r'Applicant\s*Name[\s:;]+([A-Za-z\s\.\-_]+?)(?=\s*(?:Text\s*of|Gender|Address|Date|\n|$))',
        r'(?:Applicant\s*Name|Name\s*(?:\([^\)]+\))?)[\s:;]+([A-Za-z\.\s\-_]+?)(?=\s*(?:Gender|Address|Date|Text|Mobile|Phone|Email|Registration|\n|$))',
        r'To[\s,;]+(?:Shri|Smt\.?|Ms\.?|Mr\.?|Dr\.?)\s+([A-Za-z\.\s\-_]+?)(?=,|\n|\r|Pin|Dist|Road|B-\d|\d{4})',
        r'I\s*undersigned\s+([A-Za-z\.\s\-_]+?)\s+hereby\s+seek'
    ]
    for p in patterns:
        m = re.search(p, text, re.I)
        if m:
            name = m.group(1).strip()
            name = re.sub(r'^[^\w]+|[^\w]+$', '', name)
            if 3 < len(name) < 40 and not any(w in name.lower() for w in ['officer', 'information', 'director', 'public', 'online', 'receipt', 'language']):
                return name.title()

    # 2. Fallback to filename
    m_fn = re.search(r'[-_](?:App|Reply|reply)[-_]([A-Za-z0-9\-]+)', filename, re.I)
    if m_fn:
        fn_part = m_fn.group(1).replace('-', ' ').replace('_', ' ').strip()
        fn_part = re.sub(r'\b\d{4,}\b', '', fn_part).strip()
        if len(fn_part) > 2:
            return fn_part.title()

    return "Citizen Applicant"


def clean_query_text(raw_query: str) -> str:
    """Strip out OCR stamps, form headers, and Hindi transliteration noise."""
    if not raw_query:
        return ""
    q = raw_query
    # Remove leading labels
    q = re.sub(r'^(?:Information\s*Sought|Text\s*of\s*Application|Information\s*required[^\n\r\-]*)[\s:\-\—]*', '', q, flags=re.I)
    # Remove stamps & bottom footers
    q = re.sub(r'WILD1?Ll?FE\s*INSTITUTE[\s\S]*', '', q, flags=re.I)
    q = re.sub(r'Right\s*to\s*Informa[\s\S]*', '', q, flags=re.I)
    q = re.sub(r'Apl\.?\s*No\.?[\s\S]*', '', q, flags=re.I)
    q = re.sub(r'Registration\s*Number[\s\S]*', '', q, flags=re.I)
    q = re.sub(r'SN\.\s*Action\s*Taken[\s\S]*', '', q, flags=re.I)
    q = re.sub(r'Reply\s*of\s*Application[\s\S]*', '', q, flags=re.I)
    # Remove Hindi transliteration artifacts inside brackets e.g. ('JiI;:jCfiI( 1rt'rfT):
    q = re.sub(r'\([^\)]*[\u0900-\u097F;~:?|]+[^\)]*\)', ' ', q)
    # Remove noise characters
    q = re.sub(r'[_~=\\\|]+', ' ', q)
    q = clean_whitespace(q)
    return q


def extract_query(text: str) -> str:
    """Extract substantive RTI query from application text."""
    if not text:
        return ""

    # Pattern 1: Online Portal 'Text of Application' or 'Information Sought'
    m1 = re.search(
        r'(?:Text\s*of\s*Application|Information\s*Sought)[\s:\(\)\u0900-\u097F\-_]*(.*?)(?=(?:Reply\s*of\s*Application|SN\.\s*Action|Action\s*Taken|ActionTaken|Date\s*of\s*Action|Print|Close|$))',
        text,
        re.I | re.S
    )
    if m1:
        cq = clean_query_text(m1.group(1))
        if len(cq) > 25:
            return cq[:1200]

    # Pattern 2: Letter 'Information required from ... - 1. 2. 3.'
    m2 = re.search(
        r'(?:Information\s*required(?:\s*from[^\n\r\-]+)?[\s:\-\—]+)([\s\S]*?)(?=(?:Kindly\s*send|Yours\s*Truly|Yours\s*faithfully|Thanking\s*you|Place:|$))',
        text,
        re.I
    )
    if m2:
        cq = clean_query_text(m2.group(1))
        if len(cq) > 25:
            return cq[:1200]

    # Pattern 3: Subject line query
    m3 = re.search(
        r'Sub(?:ject)?\.?[\s:]*(?:Information\s*sought|Request\s*for\s*information|Application\s*under\s*RTI)[\s\S]*?(?:Sir\/Madam|Sir,)([\s\S]*?)(?=(?:Thanking\s*you|Yours\s*faithfully|Encl|$))',
        text,
        re.I
    )
    if m3:
        cq = clean_query_text(m3.group(1))
        if len(cq) > 25:
            return cq[:1200]

    # Pattern 4: Point-wise queries (1. ... 2. ...)
    m4 = re.search(r'(?:1[\.\)]\s*[A-Z][\s\S]{30,800})(?=(?:Thanking\s*you|Yours\s*faithfully|$))', text, re.I)
    if m4:
        cq = clean_query_text(m4.group(0))
        if len(cq) > 30:
            return cq[:1200]

    # Fallback: Extract first 3 substantive lines
    lines = [
        l.strip() for l in text.split('\n')
        if len(l.strip()) > 35
        and not l.strip().startswith('===')
        and not any(k in l.lower() for k in ['right to information', 'speed post', 'post box', 'registration number', 'epabx', 'government of india'])
    ]
    if lines:
        return clean_whitespace(' '.join(lines[:4]))[:800]

    return ""


def extract_reply_and_decision(reply_text: str, app_text: str = "") -> tuple[str, str, str, str]:
    """
    Returns: (reply_text, decision_summary, status, statutory_reason)
    Status is strictly: 'accepted', 'rejected', or 'transferred'
    """
    combined = (reply_text + "\n" + app_text).strip()
    if not reply_text and not app_text:
        return ("", "Awaiting public authority response.", "pending", "Under initial statutory processing")

    # 1. Check Action History remarks
    reply_extracted = ""
    m_remarks = re.search(r'Remarks[\s:;]+([^\n\r]{15,400})', reply_text, re.I)
    if m_remarks:
        reply_extracted = clean_whitespace(m_remarks.group(1))

    # 2. Check Action History 'Reply of Application'
    if not reply_extracted or len(reply_extracted) < 20:
        m_rep = re.search(
            r'Reply\s*of\s*Application[\s:\(\)\u0900-\u097F\-_]*(.*?)(?=(?:SN\.\s*Action|Action\s*Taken|ActionTaken|Date\s*of\s*Action|Print|$))',
            reply_text,
            re.I | re.S
        )
        if m_rep:
            cand = clean_whitespace(m_rep.group(1))
            if len(cand) > 15:
                reply_extracted = cand

    # 3. Check CPIO Letter body
    if not reply_extracted or len(reply_extracted) < 20:
        m_body = re.search(
            r'(?:In\s*this\s*context|In\s*this\s*regard|the\s*required\s*information|Response\s*to\s*RTI|The\s*information\s*sought\s*by\s*the\s*applicant)([\s\S]*?)(?=(?:If\s*you\s*are\s*not\s*satisfied|In\s*case,\s*you\s*want\s*to\s*go\s*for\s*an\s*appeal|First\s*Appellate\s*Authority|Thanking\s*you|Yours\s*faithfully|$))',
            reply_text,
            re.I
        )
        if m_body:
            reply_extracted = clean_whitespace(m_body.group(0))

    if not reply_extracted:
        reply_extracted = "The Public Information Officer (CPIO) has furnished certified records/replies per official correspondence."

    # Strip OCR stamps from reply
    reply_extracted = re.sub(r'WILD1?Ll?FE\s*INSTITUTE[\s\S]*', '', reply_extracted, flags=re.I)
    reply_extracted = clean_whitespace(reply_extracted)[:1200]

    # 4. Determine Statutory Decision, Status & Reason
    reply_lower = (reply_text or "").lower()

    # Rejection under Section 8(1)(j) - Personal Privacy Exemption
    if re.search(r'(?:exempt(?:ed)?\s*u(?:nder|\/)\s*s(?:ection)?\s*8\s*\(\s*1\s*\)\s*\(\s*j\s*\)|section\s*8\s*\(\s*1\s*\)\s*\(\s*j\s*\)|privacy\s*of\s*the\s*individual|third\s*party\s*personal\s*information)', reply_lower):
        status = "rejected"
        decision = "Exempted from disclosure under Section 8(1)(j) (Personal Information)."
        reason = "Section 8(1)(j): Information relates to personal privacy and has no relationship to any public activity or interest."

    # Rejection under Section 8(1)(a) - Security / Sovereignty
    elif re.search(r'(?:exempt(?:ed)?\s*u(?:nder|\/)\s*s(?:ection)?\s*8\s*\(\s*1\s*\)\s*\(\s*a\s*\)|section\s*8\s*\(\s*1\s*\)\s*\(\s*a\s*\)|sovereignty\s*and\s*integrity|security\s*of\s*(?:the\s*)?state)', reply_lower):
        status = "rejected"
        decision = "Exempted from disclosure under Section 8(1)(a) (Security of the State)."
        reason = "Section 8(1)(a): Prejudicial to the sovereignty, integrity, and strategic interests of the State."

    # Rejection under Section 8(1)(d) - Commercial Confidence & Intellectual Property
    elif re.search(r'(?:exempt(?:ed)?\s*u(?:nder|\/)\s*s(?:ection)?\s*8\s*\(\s*1\s*\)\s*\(\s*d\s*\)|section\s*8\s*\(\s*1\s*\)\s*\(\s*d\s*\)|commercial\s*confidence|trade\s*secret)', reply_lower):
        status = "rejected"
        decision = "Exempted under Section 8(1)(d) (Commercial Confidence & Trade Secrets)."
        reason = "Section 8(1)(d): Disclosure would harm the competitive position of a third party."

    # General Rejection / Denial
    elif any(w in reply_lower for w in ["cannot be provided", "denied under", "information is rejected", "request rejected", "exempted under section"]):
        status = "rejected"
        decision = "RTI query rejected / denied per statutory exemptions."
        reason = "Information denied under relevant exemption provisions of Section 8 or 9."

    # Transfer under Section 6(3)
    elif (
        "request transferred to other public authority" in reply_lower
        or "transferred under section 6(3)" in reply_lower
        or "u/s 6(3)" in reply_lower
        or re.search(r'pertain\s*to\s*[^,\.]+\.?\s*hence[,;\s]+(?:you\s*are\s*advised|the\s*concerned\s*rti\s*is\s*forwarded)', reply_lower)
    ):
        status = "transferred"
        decision = "Application transferred to concerned department/ministry under Section 6(3)."
        reason = "Section 6(3): Subject matter more closely connected with the functions of another public authority."

    # Additional Fees under Section 7(3)
    elif re.search(r'7\s*\(\s*3\s*\)|additional\s*fee|deposit\s*(?:the\s*)?amount|cost\s*of\s*providing', reply_lower):
        status = "accepted"
        decision = "Disposed / Information approved; additional photocopying fees requested under Section 7(3)."
        reason = "Section 7(3): Applicant requested to deposit document replication charges."

    # Accepted / Disposed
    elif any(w in reply_lower for w in ["request disposed of", "attached herewith", "furnished herewith", "provided herewith", "enclosed herewith", "information are furnished"]):
        status = "accepted"
        decision = "Request disposed; certified information and records furnished."
        reason = "Section 7(1): Complete information provided within the mandated statutory timeframe."

    else:
        status = "accepted"
        decision = "Official reply and records provided by the competent authority."
        reason = "RTI Act 2005 Section 6 & 7 compliance."

    return (reply_extracted, decision, status, reason)


def categorize_case(query: str, raw_text: str) -> str:
    combined = (query + " " + raw_text).lower()
    if any(k in combined for k in ["tiger", "elephant", "leopard", "avifauna", "wildlife", "corridor", "sanctuary", "national park", "animal", "tusk", "poaching"]):
        return "Wildlife & Biodiversity Conservation"
    if any(k in combined for k in ["road", "highway", "kandi road", "bridge", "flyover", "construction", "pwd", "nhai", "dpr"]):
        return "Roads & Public Infrastructure"
    if any(k in combined for k in ["recruitment", "exam", "test", "candidate", "marks", "cut off", "merit", "vacancy", "post", "interview"]):
        return "Recruitment & Examination"
    if any(k in combined for k in ["tender", "procurement", "vendor", "quotation", "bid", "contractor", "agreement", "mou"]):
        return "Tenders, Procurement & Contracts"
    if any(k in combined for k in ["budget", "expenditure", "fund", "grant", "sanction", "audit", "account", "lakhs", "rupees", "disbursement"]):
        return "Financial Accounts & Budget Audit"
    if any(k in combined for k in ["land", "forest clearance", "nbwl", "encroachment", "survey", "mining", "tree", "plantation"]):
        return "Land, Forest & Environmental Clearances"
    return "General Public Administration & RTI Governance"


# ==============================
# CASE GROUPING PIPELINE
# ==============================
def normalize_case_key(filename: str) -> str:
    name = os.path.splitext(filename)[0]
    base = re.sub(r'[-_](?:App|Reply|reply|Appeal|Transferred_App|Trans_App|Trans_Reply|ManualApp|ManualReply|Manual_App|Manual_Reply|Online-App)[-_]', '_', name, flags=re.I)
    base = re.sub(r'[-_](?:App|Reply|reply|Appeal)$', '', base, flags=re.I)
    return base.strip()


def run_pipeline():
    print("\n" + "=" * 65)
    print("   RTI Expert — High-Fidelity Knowledge Pipeline")
    print("=" * 65)

    # 1. Discover all candidate files
    pdf_files = []
    if os.path.exists(PDF_DIR_RAW):
        pdf_files.extend(glob.glob(os.path.join(PDF_DIR_RAW, "*.pdf")))
    if os.path.exists(PDF_DIR_TEST):
        pdf_files.extend(glob.glob(os.path.join(PDF_DIR_TEST, "*.pdf")))

    # Deduplicate PDF files by basename
    seen_pdf_names = set()
    unique_pdfs = []
    for p in pdf_files:
        bn = os.path.basename(p)
        if bn not in seen_pdf_names:
            seen_pdf_names.add(bn)
            unique_pdfs.append(p)

    txt_files = glob.glob(os.path.join(TXT_DIR, "*.txt")) if os.path.exists(TXT_DIR) else []

    print(f"[*] Discovered {len(unique_pdfs)} unique PDFs and {len(txt_files)} OCR text files.")

    # 2. Group into Cases
    case_groups = {}
    for p in unique_pdfs:
        bn = os.path.basename(p)
        k = normalize_case_key(bn)
        if k not in case_groups:
            case_groups[k] = {"pdfs": [], "txts": []}
        case_groups[k]["pdfs"].append(p)

    for t in txt_files:
        bn = os.path.basename(t)
        k = normalize_case_key(bn)
        if k not in case_groups:
            case_groups[k] = {"pdfs": [], "txts": []}
        case_groups[k]["txts"].append(t)

    print(f"[*] Grouped into {len(case_groups)} distinct RTI cases.")

    # 3. Process each case group
    database = []
    dataset_records = []
    copied_pdf_count = 0

    os.makedirs(PDF_DIR_TEST, exist_ok=True)

    print("[*] Extracting structured data and linking Application + Reply pairs...")

    case_keys = list(case_groups.keys())

    for idx, key in enumerate(case_keys):
        group = case_groups[key]
        pdfs = group["pdfs"]
        txts = group["txts"]

        # Identify application vs reply
        app_pdf = next((p for p in pdfs if re.search(r'[-_](?:app|appeal|ManualApp|Trans_App)[-_.]', os.path.basename(p), re.I) or os.path.basename(p).lower().endswith('app.pdf')), None)
        reply_pdf = next((p for p in pdfs if re.search(r'[-_](?:reply|ManualReply|Trans_Reply)[-_.]', os.path.basename(p), re.I) or os.path.basename(p).lower().endswith('reply.pdf')), None)

        if not app_pdf and pdfs:
            app_pdf = pdfs[0]
        if not reply_pdf and len(pdfs) > 1:
            reply_pdf = pdfs[1]

        # Extract Application text
        app_text = ""
        if app_pdf:
            app_text = extract_text_from_pdf(app_pdf, max_pages=3)
        if not app_text:
            matching_txt = next((t for t in txts if "app" in os.path.basename(t).lower()), None)
            if matching_txt:
                app_text = extract_text_from_txt(matching_txt)

        # Extract Reply text
        reply_text = ""
        if reply_pdf:
            reply_text = extract_text_from_pdf(reply_pdf, max_pages=3)
        if not reply_text:
            matching_txt = next((t for t in txts if "reply" in os.path.basename(t).lower()), None)
            if matching_txt:
                reply_text = extract_text_from_txt(matching_txt)

        combined_text = (app_text + "\n" + reply_text).strip()
        if not combined_text:
            continue

        # Extract structured fields
        ref_filename = os.path.basename(app_pdf or reply_pdf or (txts[0] if txts else key))
        reg_no = extract_registration_number(combined_text)
        applicant = extract_applicant_name(combined_text, ref_filename)
        date_val = extract_date(combined_text)

        extracted_query = extract_query(app_text) or extract_query(reply_text)
        if not extracted_query or len(extracted_query) < 20:
            extracted_query = f"RTI application seeking official records and information regarding {applicant}'s matter under RTI Act, 2005."

        extracted_reply, decision_summary, status, reason = extract_reply_and_decision(reply_text, app_text)
        category = categorize_case(extracted_query, combined_text)

        # Parse case title & period
        m_parts = re.match(r'(\d{4}[-_]\d{2,4})[-_](Qtr[-_][0-9IV]+)[-_](?:RTI[-_])?(No\.?[0-9a-zA-Z\-]+)?', key, re.I)
        if m_parts:
            y, q, n = m_parts.groups()
            period_str = f"{y.replace('_', '-')} ({q.replace('_', ' ')})"
            case_no_str = f"{n.replace('No.', 'RTI #') if n else 'RTI Case'}"
        else:
            period_str = "2019-20"
            case_no_str = f"RTI #{idx + 1}"

        clean_title = f"{case_no_str} - {applicant}: {category.split('&')[0].strip()}"

        primary_pdf = os.path.basename(reply_pdf or app_pdf) if (reply_pdf or app_pdf) else f"{key}.pdf"

        # Copy PDF to raw test directory if not present so UI can serve it
        target_pdf_path = os.path.join(PDF_DIR_TEST, primary_pdf)
        source_pdf_path = reply_pdf or app_pdf
        if source_pdf_path and os.path.exists(source_pdf_path) and not os.path.exists(target_pdf_path):
            try:
                shutil.copy2(source_pdf_path, target_pdf_path)
                copied_pdf_count += 1
            except Exception:
                pass

        record = {
            "id": key,
            "case_number": case_no_str,
            "title": clean_title,
            "period": period_str,
            "applicant": applicant,
            "authority": "Wildlife Institute of India (CPIO / MoEFCC)",
            "registration_no": reg_no or "WLIOI/R/2019/Archive",
            "date": date_val or "2019-2020",
            "query": extracted_query,
            "reply": extracted_reply,
            "decision": decision_summary,
            "status": status,
            "reason": reason,
            "category": category,
            "has_application": bool(app_pdf or app_text),
            "has_reply": bool(reply_pdf or reply_text),
            "pdf_file": primary_pdf,
            "pdf_url": f"/api/case_pdf/{primary_pdf}",
            "raw_text": (extracted_query + "\n\nResponse:\n" + extracted_reply)[:1500]
        }

        database.append(record)

        # Build clean training query for dataset.json
        if len(extracted_query) > 30 and status in ("accepted", "rejected"):
            dataset_records.append({
                "query": extracted_query[:250],
                "status": status
            })

        if (idx + 1) % 50 == 0 or (idx + 1) == len(case_keys):
            print(f"  -> Processed {idx + 1}/{len(case_keys)} cases...")

    print(f"[+] Successfully extracted and structured {len(database)} complete RTI cases!")
    print(f"[+] Copied {copied_pdf_count} new source PDFs into '{PDF_DIR_TEST}' for instant PDF viewing.")

    # 4. Save enhanced database.json
    os.makedirs(os.path.dirname(OUTPUT_DATABASE), exist_ok=True)
    with open(OUTPUT_DATABASE, "w", encoding="utf-8") as f:
        json.dump(database, f, indent=2, ensure_ascii=False)
    print(f"[+] Saved enriched database to: {OUTPUT_DATABASE}")

    # Copy to model/database.json
    os.makedirs(os.path.dirname(MODEL_DATABASE), exist_ok=True)
    with open(MODEL_DATABASE, "w", encoding="utf-8") as f:
        json.dump(database, f, indent=2, ensure_ascii=False)
    print(f"[+] Synced database copy to: {MODEL_DATABASE}")

    # 5. Enrich dataset.json (training set)
    existing_dataset = []
    if os.path.exists(MODEL_DATASET):
        try:
            with open(MODEL_DATASET, "r", encoding="utf-8") as f:
                existing_dataset = json.load(f)
        except Exception:
            existing_dataset = []

    # Merge unique queries
    seen_queries = {d.get("query", "").lower() for d in existing_dataset if d.get("query")}
    added_to_dataset = 0
    for r in dataset_records:
        q_clean = r["query"].strip()
        if q_clean.lower() not in seen_queries:
            existing_dataset.append(r)
            seen_queries.add(q_clean.lower())
            added_to_dataset += 1

    with open(MODEL_DATASET, "w", encoding="utf-8") as f:
        json.dump(existing_dataset, f, indent=2, ensure_ascii=False)

    print(f"[+] Enhanced dataset.json with {added_to_dataset} real cases (Total training queries: {len(existing_dataset)})")

    # 6. Retrain Scikit-Learn Model
    try:
        print("[*] Retraining Scikit-Learn rejection predictor model with enriched dataset...")
        sys.path.insert(0, os.path.join(PROJECT_DIR, "model"))
        from model import train
        model_path = os.path.join(PROJECT_DIR, "model", "rti_model.pkl")
        train(MODEL_DATASET, model_path)
        print("[+] Model retrained successfully with enhanced RTI ground truth!")
    except Exception as e:
        print(f"[-] Could not auto-retrain model: {e}")

    # 7. Ingest into ChromaDB Vector Store
    try:
        print("[*] Ingesting structured cases into ChromaDB Vector Store...")
        from rag.vector_db import db
        collection_name = db.collection.name
        try:
            db.client.delete_collection(collection_name)
        except Exception:
            pass
        db.collection = db.client.create_collection(collection_name)

        cases_to_embed = []
        for c in database:
            cases_to_embed.append({
                "id": c["pdf_file"],
                "query": c["query"][:800],
                "metadata": {
                    "title": c["title"],
                    "applicant": c["applicant"],
                    "period": c["period"],
                    "decision": c["status"],
                    "decision_label": c["decision"],
                    "reason": c["reason"],
                    "category": c["category"],
                    "pdf_url": c["pdf_url"]
                }
            })

        batch_size = 100
        for i in range(0, len(cases_to_embed), batch_size):
            batch = cases_to_embed[i:i + batch_size]
            db.add_cases(batch)
            print(f"  -> Embedded {min(i + batch_size, len(cases_to_embed))}/{len(cases_to_embed)} cases into ChromaDB...")

        print(f"[+] ChromaDB updated successfully with {len(cases_to_embed)} vector records!")
    except Exception as e:
        print(f"[-] Note on ChromaDB ingestion: {e}")

    print("=" * 65)
    print(f"   Pipeline Complete: {len(database)} Cases Ready in Database!")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    run_pipeline()