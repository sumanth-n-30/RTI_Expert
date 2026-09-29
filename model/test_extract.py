import os
import glob
import re
import sys
import PyPDF2

sys.stdout.reconfigure(encoding='utf-8')

def extract_pdf_info(filepath):
    filename = os.path.basename(filepath)
    try:
        reader = PyPDF2.PdfReader(filepath)
        text = ''
        for p in reader.pages[:4]: # first 4 pages
            t = p.extract_text()
            if t:
                text += t + '\n'
    except Exception as e:
        return None
    
    # 1. Reg No
    reg_m = re.search(r'(?:Registration\s*(?:Number|No\.?)|Reg\.?\s*No\.?)[\s:]*([A-Z0-9\/\-_]+)', text, re.I)
    reg_no = reg_m.group(1).strip() if reg_m else ''
    
    # 2. Applicant Name
    name = ''
    name_m = re.search(r'(?:Applicant\s*Name|Name(?:\s*\([^\)]+\))?)[\s:;]+([A-Za-z\.\s\-_]+?)(?=\s*(?:Gender|Address|Date|Text|Mobile|Phone|Email|\n|$))', text, re.I)
    if name_m:
        name = name_m.group(1).strip()
    
    # 3. Query / Information Sought
    query = ''
    q_patterns = [
        r'(?:Information\s*Sought|Text\s*of\s*Application|Information\s*required|seek(?:ing)?\s*information)[\s:\(\)\u0900-\u097F]*(.*?)(?=(?:Reply\s*of\s*Application|SN\.\s*Action|Action\s*Taken|ActionTaken|Kindly\s*send|Yours\s*Truly|Yours\s*faithfully|Thanking\s*you|$))',
        r'Sub(?:ject)?\.?[\s:]*(?:Information\s*sought|Request\s*for\s*information)[\s\S]*?(?:Sir\/Madam|Sir,)([\s\S]*?)(?=(?:Thanking\s*you|Yours\s*faithfully|$))'
    ]
    for pat in q_patterns:
        m = re.search(pat, text, re.I | re.S)
        if m:
            cand = re.sub(r'\s+', ' ', m.group(1)).strip()
            if len(cand) > 20:
                query = cand[:600]
                break
    
    # If still empty, grab meaningful paragraph
    if not query:
        lines = [l.strip() for l in text.split('\n') if len(l.strip()) > 30 and not l.strip().startswith('===')]
        if lines:
            query = ' '.join(lines[:3])[:400]

    # 4. Status
    status = 'pending'
    if re.search(r'REQUEST\s+DISPOSED\s+OF|information\s+is\s+attached|attached\s+herewith|hereby\s+furnished', text, re.I):
        status = 'accepted'
    elif re.search(r'rejected|denied|exempted\s+under\s+section\s*8|section\s*8\s*\(1\)', text, re.I):
        status = 'rejected'
    elif re.search(r'transferred\s+to|u\/s\s*6\s*\(3\)', text, re.I):
        status = 'transferred'
    elif 'reply' in filename.lower():
        status = 'accepted'
        
    return {
        'file': filename,
        'reg_no': reg_no,
        'name': name,
        'query_len': len(query),
        'query_preview': query[:100],
        'status': status
    }

folder = r'd:\MAJOR PROJECT\raw info to train\rti appeals and replies in pdf'
files = glob.glob(os.path.join(folder, '*.pdf'))
results = [extract_pdf_info(f) for f in files[20:35]]
for r in results:
    if r:
        print(f"{r['file'][:40]} | Status: {r['status']:<11} | Q_len: {r['query_len']:<4} | {r['query_preview']}")
