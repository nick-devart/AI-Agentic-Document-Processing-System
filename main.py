"""
4-Agent Document Processing Pipeline
Reader -> Classifier -> Extractor -> Verifier -> CSV Report
"""

import sys
import os

# Force UTF-8 output on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import json
import csv
import re
from pathlib import Path
from datetime import datetime

import fitz  # PyMuPDF for PDF
from docx import Document as DocxDocument
from grok_llm import call_groq_vision, call_groq_text

INPUT_FOLDER = "input.jpg"
OUTPUT_CSV = "report.csv"

SUPPORTED_IMAGES = {".jpg", ".jpeg", ".png"}
SUPPORTED_DOCS = {".pdf", ".doc", ".docx"}

# ─────────────────────────────────────────────
# AGENT 1: READER
# Scans folder recursively, reads each file
# ─────────────────────────────────────────────

def agent_reader(folder: str) -> list[dict]:
    """Walk folder, extract raw text from each supported file."""
    results = []
    for root, _, files in os.walk(folder):
        for fname in files:
            fpath = os.path.join(root, fname)
            ext = Path(fname).suffix.lower()
            subfolder = os.path.basename(root)

            raw_text = ""
            file_type = "unknown"

            try:
                if ext in SUPPORTED_IMAGES:
                    file_type = "image"
                    raw_text = call_groq_vision(
                        fpath,
                        "Extract ALL visible text from this document image. "
                        "Return only the raw text, no commentary."
                    )

                elif ext == ".pdf":
                    file_type = "pdf"
                    doc = fitz.open(fpath)
                    raw_text = "\n".join(page.get_text() for page in doc)
                    doc.close()

                elif ext in (".doc", ".docx"):
                    file_type = "docx"
                    doc = DocxDocument(fpath)
                    raw_text = "\n".join(p.text for p in doc.paragraphs)

                else:
                    continue  # skip unsupported

            except Exception as e:
                raw_text = f"[READ ERROR: {e}]"

            results.append({
                "file_path": fpath,
                "file_name": fname,
                "subfolder": subfolder,
                "file_type": file_type,
                "raw_text": raw_text.strip()
            })
            print(f"  [Reader] OK {fpath}")

    return results


# ─────────────────────────────────────────────
# AGENT 2: CLASSIFIER
# Identifies document type from raw text
# ─────────────────────────────────────────────

DOC_TYPES = [
    "Aadhaar Card", "ITR / Form 16", "Bank Statement",
    "Salary Slip", "Cheque", "Utility Bill", "Unknown"
]

def agent_classifier(file_data: dict) -> str:
    """Classify document type using folder hint + LLM."""
    subfolder = file_data["subfolder"].lower()

    # Fast-path: use subfolder name as strong hint
    hint_map = {
        "bank statement": "Bank Statement",
        "check": "Cheque",
        "itr_form 16": "ITR / Form 16",
        "salary slip": "Salary Slip",
        "utility": "Utility Bill",
        "images": None,  # Aadhaar cards mostly, but let LLM decide
    }

    for key, doc_type in hint_map.items():
        if key in subfolder and doc_type:
            return doc_type

    # LLM classification for ambiguous cases
    text_snippet = file_data["raw_text"][:800]
    prompt = (
        "Classify this document into ONE of these types:\n"
        "Aadhaar Card, ITR / Form 16, Bank Statement, Salary Slip, Cheque, Utility Bill, Unknown\n\n"
        f"Document text:\n{text_snippet}\n\n"
        "Reply with ONLY the type label."
    )
    result = call_groq_text(prompt).strip()

    for dt in DOC_TYPES:
        if dt.lower() in result.lower():
            return dt
    return "Unknown"


# ─────────────────────────────────────────────
# AGENT 3: EXTRACTOR
# Pulls structured fields based on doc type
# ─────────────────────────────────────────────

FIELD_MAP = {
    "Aadhaar Card":    ["name", "dob", "aadhaar_number", "gender", "address"],
    "ITR / Form 16":   ["pan", "name", "assessment_year", "total_income", "employer_name"],
    "Bank Statement":  ["account_number", "account_holder", "bank_name", "date", "opening_balance", "closing_balance"],
    "Salary Slip":     ["employee_name", "employee_id", "company_name", "month_year", "gross_salary", "net_salary", "deductions"],
    "Cheque":          ["account_number", "ifsc_code", "amount", "date", "payee_name", "bank_name"],
    "Utility Bill":    ["customer_name", "bill_number", "amount", "due_date", "service_type", "consumer_number"],
    "Unknown":         ["raw_text"],
}

def agent_extractor(file_data: dict, doc_type: str) -> dict:
    """Extract structured fields from document text."""
    fields = FIELD_MAP.get(doc_type, ["raw_text"])
    fields_str = ", ".join(fields)
    text_snippet = file_data["raw_text"][:1500]

    prompt = (
        f"Document Type: {doc_type}\n"
        f"Extract these fields: {fields_str}\n\n"
        f"Document Text:\n{text_snippet}\n\n"
        "Return STRICT JSON only. Use null for missing fields. No extra text."
    )

    raw = call_groq_text(prompt)

    # Parse JSON from response
    try:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            return json.loads(match.group())
    except Exception:
        pass

    # Fallback: return nulled fields
    return {f: None for f in fields}


# ─────────────────────────────────────────────
# AGENT 4: VERIFIER
# Validates extracted data, flags issues
# ─────────────────────────────────────────────

def agent_verifier(doc_type: str, extracted: dict) -> dict:
    """Verify extracted data for completeness and format."""
    fields = FIELD_MAP.get(doc_type, [])
    missing = [f for f in fields if not extracted.get(f)]

    prompt = (
        f"Document Type: {doc_type}\n"
        f"Extracted Data: {json.dumps(extracted)}\n\n"
        "Check for format errors (e.g. invalid date, wrong number format, suspicious values).\n"
        "Return JSON: {\"format_errors\": [], \"notes\": \"\"}\n"
        "No extra text."
    )

    raw = call_groq_text(prompt)
    try:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        verify_result = json.loads(match.group()) if match else {}
    except Exception:
        verify_result = {}

    status = "verified" if not missing and not verify_result.get("format_errors") else "failed"

    return {
        "status": status,
        "missing_fields": missing,
        "format_errors": verify_result.get("format_errors", []),
        "notes": verify_result.get("notes", "")
    }


# ─────────────────────────────────────────────
# CSV WRITER
# ─────────────────────────────────────────────

# All possible columns across all doc types
ALL_EXTRACTED_FIELDS = [
    "name", "dob", "aadhaar_number", "gender", "address",
    "pan", "assessment_year", "total_income", "employer_name",
    "account_number", "account_holder", "bank_name", "date", "opening_balance", "closing_balance",
    "employee_name", "employee_id", "company_name", "month_year", "gross_salary", "net_salary", "deductions",
    "ifsc_code", "amount", "payee_name",
    "customer_name", "bill_number", "due_date", "service_type", "consumer_number",
    "raw_text"
]

CSV_COLUMNS = (
    ["file_name", "subfolder", "file_type", "doc_type"] +
    ALL_EXTRACTED_FIELDS +
    ["verification_status", "missing_fields", "format_errors", "notes", "processed_at"]
)

def save_csv(rows: list[dict], output_path: str):
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[OK] Report saved -> {output_path}  ({len(rows)} records)")


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def run_pipeline(input_folder: str = INPUT_FOLDER):
    print(f"\n{'='*60}")
    print(f"  Document Processing Pipeline")
    print(f"  Input: {input_folder}")
    print(f"{'='*60}\n")

    # Agent 1: Read all files
    print("[Agent 1 - Reader] Scanning folder...\n")
    files = agent_reader(input_folder)
    print(f"\n  -> {len(files)} files found\n")

    csv_rows = []

    for i, file_data in enumerate(files, 1):
        fname = file_data["file_name"]
        print(f"[{i}/{len(files)}] Processing: {fname}")

        # Agent 2: Classify
        doc_type = agent_classifier(file_data)
        print(f"  [Classifier] -> {doc_type}")

        # Agent 3: Extract
        extracted = agent_extractor(file_data, doc_type)
        print(f"  [Extractor]  -> {list(extracted.keys())}")

        # Agent 4: Verify
        verification = agent_verifier(doc_type, extracted)
        print(f"  [Verifier]   -> {verification['status']}")

        # Build CSV row
        row = {
            "file_name": file_data["file_name"],
            "subfolder": file_data["subfolder"],
            "file_type": file_data["file_type"],
            "doc_type": doc_type,
            **extracted,
            "verification_status": verification["status"],
            "missing_fields": "; ".join(verification["missing_fields"]),
            "format_errors": "; ".join(verification["format_errors"]) if verification["format_errors"] else "",
            "notes": verification["notes"],
            "processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        csv_rows.append(row)
        print()

    # Save report
    save_csv(csv_rows, OUTPUT_CSV)


if __name__ == "__main__":
    run_pipeline()
