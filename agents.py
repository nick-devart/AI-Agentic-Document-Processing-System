from crewai import Agent
from grok_llm import GrokLLM

def _llm():
    return GrokLLM()

# Agent 1: Reader — scans folder, reads files
reader_agent = Agent(
    role="Document Reader",
    goal="Scan the input folder, read all JPG, PDF, and DOC files, and return raw text content per file.",
    backstory=(
        "You are an expert document scanner. You walk through directories, "
        "identify supported file types (jpg, pdf, doc, docx), extract raw text "
        "or OCR content from each, and pass it downstream."
    ),
    verbose=True,
    allow_delegation=False,
    llm=_llm()
)

# Agent 2: Classifier — identifies document type
classifier_agent = Agent(
    role="Document Classifier",
    goal="Classify each document into its correct type based on content.",
    backstory=(
        "You are a document classification expert. Given raw text from a document, "
        "you identify whether it is an Aadhaar Card, ITR/Form 16, Bank Statement, "
        "Salary Slip, Cheque, or Utility Bill."
    ),
    verbose=True,
    allow_delegation=False,
    llm=_llm()
)

# Agent 3: Extractor — pulls structured fields
extractor_agent = Agent(
    role="Data Extractor",
    goal="Extract structured fields from document text based on its classified type.",
    backstory=(
        "You are a data extraction specialist. Given document text and its type, "
        "you extract all relevant fields and return strict JSON."
    ),
    verbose=True,
    allow_delegation=False,
    llm=_llm()
)

# Agent 4: Verifier — validates and saves CSV
verifier_agent = Agent(
    role="Verification Agent",
    goal="Verify extracted data for completeness and correctness, then save results to CSV.",
    backstory=(
        "You are a quality assurance auditor. You check extracted JSON for missing fields, "
        "format errors, and inconsistencies, then produce a final verification report."
    ),
    verbose=True,
    allow_delegation=False,
    llm=_llm()
)
