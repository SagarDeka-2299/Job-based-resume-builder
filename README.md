# LinkedIn Job Scrape & Resume Builder

End-to-end pipeline for scraping LinkedIn job postings and generating tailored, ATS-optimized resumes.

## Project Structure

```
.
├── src/
│   ├── scraper/
│   │   └── linkedin_scraper.py   # LinkedIn job scraper (Prefect flows)
│   └── resume/
│       ├── builder.py            # Resume builder: extract, render PDF/MD/JSON
│       └── jd_optimizer.py       # LangGraph DAG: JD-aware resume optimization
├── templates/
│   └── resume.html               # Jinja2 HTML template for PDF rendering
├── data/
│   └── profile/                  # Your master profile data (JSON, PDF, TXT)
├── output/                       # Generated resumes, scraped job dumps
├── notebooks/
│   └── notebook.ipynb            # Exploratory / dev notebook
├── pyproject.toml
└── .env                          # API keys (not committed)
```

## Components

### 1. LinkedIn Scraper (`src/scraper/linkedin_scraper.py`)

Scrapes public LinkedIn job listings using combinatorial filters (work mode, job type, experience level). Orchestrated with **Prefect** for retries, logging, and parallel task execution.

```bash
python -m src.scraper.linkedin_scraper
```

### 2. Resume Builder (`src/resume/builder.py`)

- **Extract** structured resume data from PDF/DOCX/TXT using an LLM (LangChain + OpenAI)
- **Render** to PDF via Playwright, Markdown, or JSON
- **Load/save** resume data as JSON for reuse

```bash
python -m src.resume.builder
```

### 3. JD Optimizer (`src/resume/jd_optimizer.py`)

A **LangGraph** agentic workflow that tailors your resume to a specific job description:

1. Summarizes the JD
2. Searches a local vector DB for similar past applications (TF-IDF)
3. Generates a career narrative (STAR format)
4. Iteratively edits resume sections with multi-judge scoring (ATS, Tech Lead, HR, Editor)
5. Outputs a final PDF

```bash
python -m src.resume.jd_optimizer
```

## Setup

```bash
# Install dependencies (requires uv)
uv sync

# Install Playwright browsers
playwright install chromium

# Set up environment variables
cp .env.example .env
# Add your OPENAI_API_KEY (or compatible provider key)
```

## Dependencies

- **Scraping:** requests, beautifulsoup4, prefect
- **Resume rendering:** jinja2, playwright
- **LLM pipeline:** langchain-core, langchain-openai, langgraph
- **Document parsing:** pymupdf, python-docx
- **ML utilities:** scikit-learn, numpy
