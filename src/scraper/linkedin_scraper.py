import requests
from bs4 import BeautifulSoup
import time
import json
import itertools
from typing import List, Optional, Dict, Literal
from prefect import flow, task, get_run_logger
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

# --- 1. TYPE DEFINITIONS ---
WorkModeType = Literal["Any", "On-site", "Remote", "Hybrid"]
JobTypeType = Literal["Any", "Full-time", "Part-time", "Contract", "Temporary", "Internship"]
ExpLevelType = Literal["Any", "Internship", "Entry level", "Associate", "Mid-Senior level", "Director", "Executive"]

# --- 2. CONFIG MODELS ---

# Model A: Single Run Configuration (Used by Subflow)
class SingleSearchOptions(BaseModel):
    keywords: str
    location: str
    minutes_threshold: int
    sort_by: Literal["Most recent", "Most relevant"]
    easy_apply: bool
    max_parallel: int

    # These are SINGLE values for one specific run
    work_mode: WorkModeType
    job_type: JobTypeType
    experience_level: ExpLevelType

# Model B: Orchestrator Configuration (Used by UI/Main Flow)
class OrchestratorOptions(BaseModel):
    """
    Top-Level Config: Select multiple options to run combinations.
    """
    keywords: str = Field(default="AI Engineer", description="Job title or keywords.")
    location: str = Field(default="India", description="Geographic location.")
    minutes_threshold: int = Field(default=60, description="Fetch jobs posted in last X minutes.")

    sort_by: Literal["Most recent", "Most relevant"] = Field(default="Most recent", description="Order of results.")
    easy_apply: bool = Field(default=True, description="Only show 'Easy Apply' jobs.")
    max_parallel: int = Field(default=5, ge=1, description="Chunk size per subflow.")

    # LISTS for Combinatorial Execution
    work_modes: List[WorkModeType] = Field(
        default=["Remote", "Hybrid"],
        description="Select multiple work modes to check."
    )
    job_types: List[JobTypeType] = Field(
        default=["Full-time", "Contract"],
        description="Select multiple job types to check."
    )
    experience_levels: List[ExpLevelType] = Field(
        default=["Entry level", "Associate"],
        description="Select multiple experience levels to check."
    )

# --- 3. MAPPINGS ---
FILTERS_MAPPING = {
    "sort": {"Most relevant": "R", "Most recent": "DD"},
    "work": {"On-site": "1", "Remote": "2", "Hybrid": "3", "Any": ""},
    "type": {"Full-time": "F", "Part-time": "P", "Contract": "C", "Temporary": "T", "Internship": "I", "Any": ""},
    "experience": {
        "Internship": "1",
        "Entry level": "2",
        "Associate": "3",
        "Mid-Senior level": "4",
        "Director": "5",
        "Executive": "6",
        "Any": ""
    }
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

# --- 4. HELPER ---
def get_params(options: SingleSearchOptions, start: int):
    p = {"keywords": options.keywords, "location": options.location, "start": str(start)}

    # Sort & Time
    if options.sort_by in FILTERS_MAPPING["sort"]:
        p["sortBy"] = FILTERS_MAPPING["sort"][options.sort_by]

    p["f_TPR"] = f"r{options.minutes_threshold * 60}"

    # Standard Filters
    if options.work_mode in FILTERS_MAPPING["work"] and options.work_mode != "Any":
        p["f_WT"] = FILTERS_MAPPING["work"][options.work_mode]

    if options.job_type in FILTERS_MAPPING["type"] and options.job_type != "Any":
        p["f_JT"] = FILTERS_MAPPING["type"][options.job_type]

    # NEW: Experience Level
    if options.experience_level in FILTERS_MAPPING["experience"] and options.experience_level != "Any":
        p["f_E"] = FILTERS_MAPPING["experience"][options.experience_level]

    if options.easy_apply:
        p["f_AL"] = "true"

    return p

# --- 5. TASKS ---

@task(retries=5, retry_delay_seconds=5, name="Fetch IDs Page")
def fetch_job_ids(options: SingleSearchOptions, start: int) -> List[str]:
    logger = get_run_logger()
    base_url = "https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search"
    params = get_params(options, start)

    try:
        resp = requests.get(base_url, params=params, headers=HEADERS, timeout=10)
        if resp.status_code != 200:
            logger.warning(f"Failed to fetch page start={start}: {resp.status_code}")
            return []

        soup = BeautifulSoup(resp.text, "html.parser")
        ids = []
        for card in soup.find_all("li"):
            div = card.find("div", {"class": "base-card"})
            if div and div.get("data-entity-urn"):
                ids.append(div.get("data-entity-urn").split(":")[-1])
        return ids
    except Exception as e:
        logger.error(f"Error fetching IDs: {e}")
        return []

@task(retries=5, retry_delay_seconds=5, name="Scrape Job Data")
def scrape_single_job(job_id: str) -> Optional[Dict]:
    url = f"https://www.linkedin.com/jobs-guest/jobs/api/jobPosting/{job_id}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        if resp.status_code != 200: return None

        soup = BeautifulSoup(resp.text, "html.parser")
        data = {"job_id": job_id, "url": url}

        try: data["title"] = soup.find("h2", class_="top-card-layout__title").text.strip()
        except: data["title"] = None

        try: data["company"] = soup.find("a", class_="topcard__org-name-link").text.strip()
        except: data["company"] = None

        try: data["time_posted"] = soup.find("span", class_="posted-time-ago__text").text.strip()
        except: data["time_posted"] = None

        try: data["location"] = soup.find("span", class_="topcard__flavor--bullet").text.strip()
        except: data["location"] = None

        try: data["applicants"] = soup.find("figcaption", class_="num-applicants__caption").text.strip()
        except: data["applicants"] = None

        try:
            div = soup.find("div", class_="core-section-container__content")
            data["description_html"] = div.decode_contents().strip() if div else None
        except: data["description_html"] = None

        return data
    except: return None

# --- 6. FLOWS ---

@flow(name="Subflow: Single Scraper", log_prints=True)
def run_single_scrape(options: SingleSearchOptions) -> List[Dict]:
    """
    The worker flow. Runs one specific combination of filters.
    """
    logger = get_run_logger()
    all_jobs = []

    # Log the specific combo being run
    combo_str = f"Work: {options.work_mode} | Type: {options.job_type} | Exp: {options.experience_level}"
    logger.info(f"Starting Subflow: {combo_str}")

    page = 0
    while True:
        start = page * 25
        page_ids = fetch_job_ids(options, start)

        if not page_ids:
            break

        logger.info(f"   [{combo_str}] Page {page+1}: Found {len(page_ids)} jobs")

        # Sequential Chunking
        for i in range(0, len(page_ids), options.max_parallel):
            chunk = page_ids[i : i + options.max_parallel]
            futures = scrape_single_job.map(chunk)
            chunk_results = [f.result() for f in futures]

            for job in chunk_results:
                if job:
                    # Tag job with its source filters for easier analysis later
                    job["_meta_work_mode"] = options.work_mode
                    job["_meta_job_type"] = options.job_type
                    job["_meta_exp_level"] = options.experience_level
                    all_jobs.append(job)

            time.sleep(1)

        time.sleep(1)
        page += 1

    return all_jobs

@flow(name="LinkedIn Orchestrator", log_prints=True)
def linkedin_orchestrator(
    options: OrchestratorOptions
):
    """
    Main Entry Point. Generates combinations and runs subflows.
    """
    logger = get_run_logger()
    master_list = []

    # Generate all combinations using itertools.product
    combinations = list(itertools.product(
        options.work_modes,
        options.job_types,
        options.experience_levels
    ))

    logger.info(f"Starting Orchestrator for '{options.keywords}'")
    logger.info(f"Total Combinations to run: {len(combinations)}")

    for i, (work, jtype, exp) in enumerate(combinations):
        logger.info(f"\n--- Processing Combination {i+1}/{len(combinations)} ---")

        # Create config for the specific run
        subflow_options = SingleSearchOptions(
            keywords=options.keywords,
            location=options.location,
            minutes_threshold=options.minutes_threshold,
            sort_by=options.sort_by,
            easy_apply=options.easy_apply,
            max_parallel=options.max_parallel,

            # The specific combo values
            work_mode=work,
            job_type=jtype,
            experience_level=exp
        )

        # Run the subflow (Sequential execution of combinations)
        # Note: You could make this parallel too, but keeping it sequential avoids rate limits
        jobs = run_single_scrape(subflow_options)
        master_list.extend(jobs)

        logger.info(f"Combo Complete. Collected {len(jobs)} jobs.")

    # Save Master Results
    import os
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "output")
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.join(output_dir, f"linkedin_master_{int(time.time())}.json")
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(master_list, f, ensure_ascii=False, indent=4)

    logger.info(f"\nOrchestration Complete. Total unique jobs scraped: {len(master_list)}")
    logger.info(f"Saved to {filename}")

if __name__ == "__main__":
    linkedin_orchestrator.serve(
        name="linkedin-orchestrator-deployment",
        tags=["scraping"],
        parameters={"options": OrchestratorOptions()},
        limit=1  # Only run one orchestrator at a time to be safe
    )
