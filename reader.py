import pdfplumber
from docx import Document

def read_file(path):
    if path.endswith(".txt"):
        return open(path, encoding="utf-8").read()

    if path.endswith(".pdf"):
        text = ""
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                if page.extract_text():
                    text += page.extract_text() + "\n"
        return text

    if path.endswith(".docx"):
        doc = Document(path)
        return "\n".join(p.text for p in doc.paragraphs)

    raise ValueError("Unsupported file type")
