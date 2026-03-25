from crewai import Task
from agents import reader_agent, classifier_agent, extractor_agent, verifier_agent

# Task 1: Read document
read_task = Task(
    description=(
        "You have been given the following raw text extracted from a document file.\n"
        "Clean it up and return it as structured readable text.\n\n"
        "RAW TEXT:\n{raw_text}"
    ),
    expected_output="Clean, readable text from the document.",
    agent=reader_agent
)

# Task 2: Classify document
classify_task = Task(
    description=(
        "Classify the following document text into ONE of these types:\n"
        "- Aadhaar Card\n"
        "- ITR / Form 16\n"
        "- Bank Statement\n"
        "- Salary Slip\n"
        "- Cheque\n"
        "- Utility Bill\n"
        "- Unknown\n\n"
        "Return ONLY the document type label, nothing else.\n\n"
        "DOCUMENT TEXT:\n{clean_text}"
    ),
    expected_output="One of: Aadhaar Card, ITR / Form 16, Bank Statement, Salary Slip, Cheque, Utility Bill, Unknown",
    agent=classifier_agent
)

# Task 3: Extract fields
extract_task = Task(
    description=(
        "Extract relevant fields from the document based on its type.\n\n"
        "Document Type: {doc_type}\n"
        "Document Text: {clean_text}\n\n"
        "Field mappings:\n"
        "  Aadhaar Card     → name, dob, aadhaar_number, gender, address\n"
        "  ITR / Form 16    → pan, name, assessment_year, total_income, employer_name\n"
        "  Bank Statement   → account_number, account_holder, bank_name, date, opening_balance, closing_balance\n"
        "  Salary Slip      → employee_name, employee_id, company_name, month_year, gross_salary, net_salary, deductions\n"
        "  Cheque           → account_number, ifsc_code, amount, date, payee_name, bank_name\n"
        "  Utility Bill     → customer_name, bill_number, amount, due_date, service_type, consumer_number\n"
        "  Unknown          → raw_text\n\n"
        "Return STRICT JSON only. Use null for missing fields."
    ),
    expected_output="JSON object with extracted fields.",
    agent=extractor_agent
)

# Task 4: Verify
verify_task = Task(
    description=(
        "Verify the extracted JSON data below.\n"
        "Check for: missing required fields, invalid formats (dates, numbers), null values.\n\n"
        "Document Type: {doc_type}\n"
        "Extracted Data: {extracted_json}\n\n"
        "Return JSON:\n"
        "{{\n"
        '  "status": "verified" or "failed",\n'
        '  "missing_fields": [],\n'
        '  "format_errors": [],\n'
        '  "notes": ""\n'
        "}}"
    ),
    expected_output="Verification JSON with status, missing_fields, format_errors, notes.",
    agent=verifier_agent
)
