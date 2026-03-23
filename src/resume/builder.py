import os
import json
from typing import List, Optional, Literal
from pathlib import Path

# Data & Validation
from pydantic import BaseModel, Field
from jinja2 import Environment, FileSystemLoader, select_autoescape
from playwright.sync_api import sync_playwright

# Document Parsing & LLM
import fitz  # PyMuPDF
import docx  # python-docx
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.language_models import BaseLanguageModel

from dotenv import load_dotenv
load_dotenv()

# Project root for resolving relative paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TEMPLATES_DIR = PROJECT_ROOT / "templates"
DATA_DIR = PROJECT_ROOT / "data" / "profile"
OUTPUT_DIR = PROJECT_ROOT / "output"

# ==========================================
# 1. DATA SCHEMAS
# ==========================================

class ContactDetails(BaseModel):
    email: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None
    linkedin: Optional[str] = None
    github: Optional[str] = None
    website: Optional[str] = None

class ExperienceEntry(BaseModel):
    title: str
    company: str
    location: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None # None implies "Present"
    description: List[str] = Field(default_factory=list)

class EducationEntry(BaseModel):
    degree: str
    subject: Optional[str] = None
    institution: str
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    grade: Optional[str] = None

class ProjectEntry(BaseModel):
    name: str
    link: Optional[str] = None
    description: List[str] = Field(default_factory=list)

class SkillCategory(BaseModel):
    category: str
    skills: List[str]

class CertificationEntry(BaseModel):
    name: str
    issuer: str
    date: Optional[str] = None
    link: Optional[str] = None

class ResumeData(BaseModel):
    full_name: str
    job_title: str
    summary: str
    contact: ContactDetails
    skills: List[SkillCategory] = []
    experience: List[ExperienceEntry] = []
    education: List[EducationEntry] = []
    projects: List[ProjectEntry] = []
    certifications: List[CertificationEntry] = []

# ==========================================
# 2. CONFIGURATION SCHEMA
# ==========================================

class LayoutConfig(BaseModel):
    page_size: Literal["A4", "Letter", "Legal"] = "A4"

    # Theme
    primary_color: str = "#2563eb"
    secondary_color: str = "#64748b"
    text_color: str = "#1e293b"
    background_color: str = "#ffffff"

    # Fonts
    font_url: str = "https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap"
    font_family: str = "'Inter', sans-serif"

    # Font Sizes (pt)
    font_size_name: str = "24pt"
    font_size_section_header: str = "14pt"
    font_size_subheader: str = "11pt"
    font_size_body: str = "10pt"

    # Spacing (mm)
    line_height: float = 1.5
    section_gap: str = "8mm"
    entry_gap: str = "4mm"

    # Margins (mm)
    margin_top: str = "20mm"
    margin_bottom: str = "20mm"
    margin_left: str = "20mm"
    margin_right: str = "20mm"

# ==========================================
# 3. BUILDER CLASS
# ==========================================

class ResumeBuilder:
    def __init__(self, template_file: str = "resume.html"):
        self.template_dir = str(TEMPLATES_DIR)
        self.env = Environment(
            loader=FileSystemLoader(self.template_dir),
            autoescape=select_autoescape(['html', 'xml'])
        )
        self.template = self.env.get_template(template_file)

    # --- PDF Generation ---
    def get_cv_pdf(self, resume_data: ResumeData, config: LayoutConfig, output_path: str) -> str:
        html_content = self.template.render(data=resume_data, config=config)
        abs_output_path = os.path.abspath(output_path)

        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            page.set_content(html_content, wait_until="networkidle")
            page.pdf(
                path=abs_output_path,
                format=config.page_size,
                print_background=True,
                margin={
                    "top": config.margin_top,
                    "bottom": config.margin_bottom,
                    "left": config.margin_left,
                    "right": config.margin_right
                }
            )
            browser.close()

        print(f"Generated PDF: {abs_output_path}")
        return abs_output_path

    # --- Markdown Handling ---
    def _generate_markdown_content(self, resume_data: ResumeData) -> str:
        md = []
        md.append(f"# {resume_data.full_name}")
        md.append(f"**{resume_data.job_title}**")

        contact = []
        if resume_data.contact.email: contact.append(resume_data.contact.email)
        if resume_data.contact.phone: contact.append(resume_data.contact.phone)
        if resume_data.contact.location: contact.append(resume_data.contact.location)
        if resume_data.contact.linkedin: contact.append(f"[LinkedIn]({resume_data.contact.linkedin})")
        if resume_data.contact.github: contact.append(f"[GitHub]({resume_data.contact.github})")
        md.append(" | ".join(contact))
        md.append("")

        if resume_data.summary:
            md.append("## Summary")
            md.append(resume_data.summary)
            md.append("")

        if resume_data.skills:
            md.append("## Skills")
            for cat in resume_data.skills:
                md.append(f"- **{cat.category}:** {', '.join(cat.skills)}")
            md.append("")

        if resume_data.experience:
            md.append("## Experience")
            for job in resume_data.experience:
                date_str = f"{job.start_date} - {job.end_date if job.end_date else 'Present'}"
                loc_str = f" ({job.location})" if job.location else ""
                md.append(f"### {job.title} | {job.company}{loc_str}")
                md.append(f"*{date_str}*")
                for bullet in job.description:
                    md.append(f"- {bullet}")
                md.append("")

        if resume_data.education:
            md.append("## Education")
            for edu in resume_data.education:
                date_str = f"{edu.start_date} - {edu.end_date if edu.end_date else 'Present'}"
                deg_str = f"{edu.degree}"
                if edu.subject: deg_str += f" in {edu.subject}"
                if edu.grade: deg_str += f" ({edu.grade})"
                md.append(f"### {deg_str}")
                md.append(f"**{edu.institution}** | *{date_str}*")
                md.append("")

        if resume_data.projects:
            md.append("## Projects")
            for proj in resume_data.projects:
                link_str = f" ([Link]({proj.link}))" if proj.link else ""
                md.append(f"### {proj.name}{link_str}")
                for bullet in proj.description:
                    md.append(f"- {bullet}")
                md.append("")

        return "\n".join(md)

    def save_markdown(self, resume_data: ResumeData, output_path: str):
        content = self._generate_markdown_content(resume_data)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"Saved Markdown: {os.path.abspath(output_path)}")

    # --- JSON Handling ---
    def save_json(self, resume_data: ResumeData, output_path: str):
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(resume_data.model_dump_json(indent=2))
        print(f"Saved Schema JSON: {os.path.abspath(output_path)}")

    def from_json(self, input_path: str) -> ResumeData:
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return ResumeData(**data)

    # --- LLM Extraction ---
    def _extract_text_from_file(self, file_path: str) -> str:
        path = Path(file_path)
        ext = path.suffix.lower()

        text = ""
        if ext == ".pdf":
            doc = fitz.open(path)
            for page in doc:
                text += page.get_text()
        elif ext == ".docx":
            doc = docx.Document(path)
            for para in doc.paragraphs:
                text += para.text + "\n"
        elif ext in [".txt", ".md", ".json", ".html"]:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
        else:
            raise ValueError(f"Unsupported file format: {ext}")
        return text

    def from_resume(self, file_path: str, llm: BaseLanguageModel) -> ResumeData:
        print(f"Extracting text from: {file_path}...")
        raw_text = self._extract_text_from_file(file_path)

        parser = PydanticOutputParser(pydantic_object=ResumeData)
        prompt = PromptTemplate(
            template="""You are an expert resume parser. Extract the user's information from the raw resume text provided below.

            {format_instructions}

            Do not invent information. If a field is missing, leave it null or empty.
            Ensure dates are consistent strings (e.g., "Jun 2022").

            RAW RESUME TEXT:
            ----------------
            {text}
            ----------------
            """,
            input_variables=["text"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )

        print("Analyzing with LLM...")
        chain = prompt | llm | parser
        return chain.invoke({"text": raw_text})

# ==========================================
# 4. EXECUTION
# ==========================================

if __name__ == "__main__":
    from langchain_openai import ChatOpenAI

    # 1. Setup
    builder = ResumeBuilder("resume.html")
    # llm = ChatOpenAI(model="openai/gpt-5") # Requires OPENAI_API_KEY env var

    # ==========================================================
    # EXAMPLE 1: Extract from Raw File (PDF, DOCX, TXT, HTML)
    # ==========================================================
    # raw_resume_path = str(DATA_DIR / "sagardeka.pdf")
    # extracted_data = builder.from_resume(raw_resume_path, llm)
    # print(f"Extracted: {extracted_data.full_name}")

    # ==========================================================
    # EXAMPLE 2: Save Extracted Data to JSON (Schema Backup)
    # ==========================================================
    # json_save_path = str(OUTPUT_DIR / "extracted.json")
    # builder.save_json(extracted_data, json_save_path)

    # ==========================================================
    # EXAMPLE 3: Load Data from JSON (Restore Backup)
    # ==========================================================
    json_path = str(DATA_DIR / "sagardeka.json")
    loaded_data = builder.from_json(json_path)
    print(f"Loaded: {loaded_data.full_name}")

    # ==========================================================
    # EXAMPLE 4: Save as Markdown (For LLM Context / Readability)
    # ==========================================================
    # builder.save_markdown(loaded_data, str(OUTPUT_DIR / "profile_context.md"))

    # ==========================================================
    # EXAMPLE 5: Generate PDF (Final Output)
    # ==========================================================
    os.makedirs(str(OUTPUT_DIR), exist_ok=True)
    config = LayoutConfig(page_size="A4", primary_color="#0f172a")
    builder.get_cv_pdf(loaded_data, config, str(OUTPUT_DIR / "resume.pdf"))
