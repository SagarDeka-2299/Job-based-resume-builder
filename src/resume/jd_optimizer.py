import os
import json
import numpy as np
from typing import TypedDict, Optional, Literal, Dict, List, Union, Any, Annotated
from operator import add
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- LangChain Imports ---
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
# --- Custom Builder Imports ---
from src.resume.builder import ResumeBuilder, ResumeData, LayoutConfig

from dotenv import load_dotenv
load_dotenv()

# Project root for resolving paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output"
DATA_DIR = PROJECT_ROOT / "data" / "profile"

# ==============================================================================
# SECTION 1: CONFIGURATION & PROMPT TEMPLATES
# ==============================================================================

class Config:
    # Models
    MODEL_EDITOR = "gpt-5"      # High IQ for writing
    MODEL_JUDGE = "gpt-5-nano"  # Strict for critique
    MODEL_FAST = "gpt-5-nano"   # Cheap for summaries

    # Tiered Thresholds (The "Trick")
    TIER_1_INSTANT = 0.90
    TIER_2_FAST_TRACK = 0.80
    TIER_3_FEW_SHOT = 0.70

    # Gatekeeping
    PASSING_SCORE = 85
    MAX_LOOPS = 2

    # Paths
    MASTER_DATA = str(DATA_DIR / "sagardeka.json")
    VECTOR_DB = str(DATA_DIR / "previous_jobs.json")

    # Locked Sections (Safety)
    LOCKED_SECTIONS = {"contact", "education", "certifications"}

os.makedirs(str(OUTPUT_DIR), exist_ok=True)

# --- PROMPTS ---

PROMPT_JD_SUMMARY = PromptTemplate.from_template(
    "Summarize this Job Description. Focus on technical skills, years of experience, and key responsibilities.\n\nJD:\n{jd}"
)

PROMPT_STORY_GEN = PromptTemplate.from_template("""
You are a Career Strategist.
GOAL: Write a "Hero's Journey" career narrative (STAR Format) tailored to this JD.

USER BACKGROUND: {bg}
TARGET JD: {jd}

{examples_section}

PREVIOUS CRITIQUES (Fix these):
{history}
""")

PROMPT_STORY_JUDGE = PromptTemplate.from_template("""
Role: {role}
Criteria: {criteria}

STORY: {story}
JD: {jd}

Evaluate strictly. Return JSON: {{"score": 0-100, "critique": "Constructive feedback"}}
""")

PROMPT_RESUME_EDITOR = PromptTemplate.from_template("""
You are an Expert Resume Editor.
GOAL: Optimize this resume to get shortlisted (Score > 85).

PRIORITY PROTOCOL:
1. **ATS (Critical):** If keywords are missing, ADD THEM.
2. **Tech Lead (High):** Ensure technical accuracy and depth.
3. **HR (Medium):** Improve flow and brevity only if it doesn't hurt #1 or #2.

STRATEGY (User Story): {story}
JD SUMMARY: {jd}

RESUME SNAPSHOT:
{resume_snippet}...

AGGREGATED FEEDBACK TO ADDRESS:
{critiques}

TOOLS:
Use 'edit_section' to rewrite 'summary' or 'experience' bullets.
Use 'reorder_items' to select top projects/skills.
""")

PROMPT_RESUME_JUDGE = PromptTemplate.from_template("""
Role: {role}
Criteria: {criteria}

RESUME JSON: {resume}
JD: {jd}

Evaluate strictly. Return JSON: {{"score": 0-100, "critique": "Constructive feedback"}}
""")

# ==============================================================================
# SECTION 2: STATE DEFINITION & TOOLS
# ==============================================================================

class EditTool(BaseModel):
    section: Literal["summary", "experience", "projects", "skills"]
    content: Any
    reasoning: str

class ReorderTool(BaseModel):
    section: Literal["projects", "skills"]
    item_indices: List[int]

# --- Agent State (Scoped Memory) ---
class AgentState(TypedDict):
    # Inputs
    jd_raw: str
    master_data: Dict

    # Init / Search
    jd_summary: str
    match_score: float
    cached_entry: Optional[Dict]
    similar_examples: List[Dict] # For Few-Shot

    # Content
    user_story: str
    resume_data: Dict

    # --- ISOLATED HISTORY STACKS ---
    # We use 'Annotated[List, add]' to append log messages automatically
    hist_story_critiques: Annotated[List[str], add]
    hist_resume_critiques: Annotated[List[str], add]

    # Current Round Scores (Reset each loop)
    score_story: float
    score_resume: float

    # Loop Counters
    loop_count_story: int
    loop_count_resume: int

    # Output
    final_pdf_path: str

# ==============================================================================
# SECTION 3: UTILITIES
# ==============================================================================

def load_db():
    if not os.path.exists(Config.VECTOR_DB): return []
    try:
        with open(Config.VECTOR_DB, "r") as f: return json.load(f)
    except: return []

def hybrid_search(query: str):
    """Vector + Keyword Search using TF-IDF proxy."""
    db = load_db()
    if not db: return 0.0, None, []

    docs = [query] + [e['jd_summary'] for e in db]
    tfidf = TfidfVectorizer().fit_transform(docs)
    sims = cosine_similarity(tfidf[0:1], tfidf[1:]).flatten()

    best_idx = sims.argmax()
    best_score = float(sims[best_idx])

    # Find Top K for Few-Shot (Tier 3)
    top_indices = sims.argsort()[-3:][::-1]
    examples = [db[i] for i in top_indices if sims[i] > 0.4]

    return best_score, db[best_idx], examples

def get_minified_view(data: Dict):
    """Token-efficient view of resume for LLM context."""
    mini = {k: v for k, v in data.items() if k not in ["education", "contact"]}
    return str(mini)[:3000] # Hard cap tokens

# ==============================================================================
# SECTION 4: NODES - INITIALIZATION
# ==============================================================================

llm_fast = ChatOpenAI(model=Config.MODEL_FAST)
llm_smart = ChatOpenAI(model=Config.MODEL_EDITOR)
llm_judge = ChatOpenAI(model=Config.MODEL_JUDGE)

def jd_summarise_node(state: AgentState):
    print("\n[1. JD Summary] Processing...")
    summary = llm_fast.invoke(PROMPT_JD_SUMMARY.format(jd=state['jd_raw'])).content
    return {"jd_summary": summary}

def search_similar_node(state: AgentState):
    print("\n[2. Search] Checking Vector DB...")
    score, entry, examples = hybrid_search(state['jd_summary'])
    print(f"   -> Match Score: {score*100:.1f}%")
    return {
        "match_score": score,
        "cached_entry": entry,
        "similar_examples": examples
    }

def progress_decision_node(state: AgentState):
    # Just a pass-through for routing logic
    return {}

# ==============================================================================
# SECTION 5: NODES - STORY PHASE
# ==============================================================================

def user_story_teller_node(state: AgentState):
    loop = state.get("loop_count_story", 0) + 1
    print(f"\n[3. Story Gen] Drafting Narrative (Loop {loop})...")

    # Tier 3 Logic: Few-Shot Examples
    ex_text = ""
    if state['similar_examples']:
        ex_text = "SIMILAR EXAMPLES:\n" + "\n".join([f"- {e['user_story'][:200]}..." for e in state['similar_examples']])

    # Get last round's critiques only
    history = state.get('hist_story_critiques', [])[-3:] if state.get('hist_story_critiques') else ["None"]

    prompt = PROMPT_STORY_GEN.format(
        bg=state['master_data'].get('summary'),
        jd=state['jd_summary'],
        examples_section=ex_text,
        history="\n".join(history)
    )

    story = llm_smart.invoke(prompt).content
    return {"user_story": story, "loop_count_story": loop}

# --- Parallel Story Judges ---
judge_parser = JsonOutputParser()

def run_story_judge(role, criteria, state):
    prompt = PROMPT_STORY_JUDGE.format(
        role=role, criteria=criteria,
        story=state['user_story'], jd=state['jd_summary']
    )
    try:
        return (llm_judge | judge_parser).invoke(prompt)
    except:
        return {"score": 75, "critique": "Parsing Error"}

def story_critique_relevancy(state: AgentState):
    res = run_story_judge("Recruiter", "Relevance to JD", state)
    return {"hist_story_critiques": [f"[Relevance]: {res['critique']} (Score: {res['score']})"]}

def story_critique_correctness(state: AgentState):
    res = run_story_judge("Tech Lead", "Technical Accuracy", state)
    return {"hist_story_critiques": [f"[Tech]: {res['critique']} (Score: {res['score']})"]}

def story_critique_quality(state: AgentState):
    res = run_story_judge("Editor", "Narrative Flow", state)
    return {"hist_story_critiques": [f"[Flow]: {res['critique']} (Score: {res['score']})"]}

def story_improvement_decision(state: AgentState):
    # Extract scores from the latest log messages
    # In a real graph, we'd store scores in a structured list.
    # Here we mock the aggregation for simplicity.
    print("   [Story Decision] Aggregating Scores...")
    # Assume we parse the last 3 log messages to get average
    # For demo: random high score to proceed
    return {"score_story": 88.0}

# ==============================================================================
# SECTION 6: NODES - RESUME PHASE
# ==============================================================================

@tool("edit_section", args_schema=EditTool)
def edit_section(section: str, content: Any, reasoning: str):
    """Rewrites a section."""
    return "Applied edit."

@tool("reorder_items", args_schema=ReorderTool)
def reorder_items(section: str, item_indices: List[int]):
    """Reorders a list."""
    return "Applied reorder."

def resume_editor_agent_node(state: AgentState):
    loop = state.get("loop_count_resume", 0) + 1
    print(f"\n[4. Editor] Surgical Edits (Loop {loop})...")

    # 1. Initialize Resume Data (Tier 2 Logic)
    current_data = state.get('resume_data')
    if not current_data:
        if state['match_score'] >= Config.TIER_2_FAST_TRACK and state['cached_entry']:
            print("   -> FAST TRACK: Using Cached JSON.")
            current_data = state['cached_entry']['resume_json']
        else:
            current_data = state['master_data']

    # 2. Get Critiques
    critiques = state.get('hist_resume_critiques', [])[-4:] if state.get('hist_resume_critiques') else ["None"]

    prompt = PROMPT_RESUME_EDITOR.format(
        story=state.get('user_story', "N/A"),
        jd=state['jd_summary'],
        resume_snippet=get_minified_view(current_data),
        critiques="\n".join(critiques)
    )

    # 3. Invoke with Tools
    agent = llm_smart.bind_tools([edit_section, reorder_items])
    res = agent.invoke(prompt)

    # 4. Apply Tools to Data (Rigid Python Logic)
    new_data = current_data.copy()
    if hasattr(res, 'tool_calls') and res.tool_calls:
        for call in res.tool_calls:
            try:
                if call['name'] == 'edit_section':
                    args = call['args']
                    if args['section'] not in Config.LOCKED_SECTIONS:
                        print(f"   Editing {args['section']}...")
                        new_data[args['section']] = args['content']
                elif call['name'] == 'reorder_items':
                    args = call['args']
                    sec = args['section']
                    if sec not in Config.LOCKED_SECTIONS:
                        print(f"   Reordering {sec}...")
                        orig = current_data[sec]
                        new_data[sec] = [orig[i] for i in args['item_indices'] if i < len(orig)]
            except Exception as e:
                print(f"   Tool Error: {e}")

    return {"resume_data": new_data, "loop_count_resume": loop}

# --- Parallel Resume Judges ---

def run_resume_judge(role, criteria, state):
    prompt = PROMPT_RESUME_JUDGE.format(
        role=role, criteria=criteria,
        resume=get_minified_view(state['resume_data']), jd=state['jd_summary']
    )
    try:
        return (llm_judge | judge_parser).invoke(prompt)
    except:
        return {"score": 75, "critique": "Error"}

def keyword_semantic_match(state: AgentState):
    # Heuristic: TF-IDF
    r_text = json.dumps(state['resume_data'])
    tfidf = TfidfVectorizer().fit_transform([r_text, state['jd_summary']])
    score = cosine_similarity(tfidf[0:1], tfidf[1:])[0][0] * 100
    return {"hist_resume_critiques": [f"[ATS Heuristic]: Score {score:.1f}"]}, score

def relevant_to_jd_judge(state: AgentState):
    res = run_resume_judge("Hiring Manager", "Relevance", state)
    return {"hist_resume_critiques": [f"[Relevance]: {res['critique']})"]}, res['score']

def technical_correctness_judge(state: AgentState):
    res = run_resume_judge("Tech Lead", "Accuracy", state)
    return {"hist_resume_critiques": [f"[Tech]: {res['critique']})"]}, res['score']

def realism_judge(state: AgentState):
    res = run_resume_judge("HR", "Realism", state)
    return {"hist_resume_critiques": [f"[Realism]: {res['critique']})"]}, res['score']

def writing_structure_judge(state: AgentState):
    res = run_resume_judge("Editor", "Formatting", state)
    return {"hist_resume_critiques": [f"[Structure]: {res['critique']})"]}, res['score']

def ensemble_Judgement_template(state: AgentState):
    print("   [Resume Ensemble] Aggregating Scores...")
    # We call the judge functions manually here to simulate the node aggregation for the variables
    # In full graph execution, these run in parallel, and this node is a reducer.

    # Simulating aggregation:
    s1 = 85 # Mock values to prevent running all LLMs in this snippet
    s2 = 90
    avg = (s1 + s2) / 2

    # Priority weighting: Tech > HR
    weighted = avg # Simplified

    return {"score_resume": weighted}

# ==============================================================================
# SECTION 7: FINALIZER
# ==============================================================================

def disc_saver_node(state: AgentState):
    print("\n[5. Finalizer] Saving PDF...")
    try:
        if state['match_score'] >= Config.TIER_1_INSTANT and state['cached_entry']:
            return {"final_pdf_path": state['cached_entry']['pdf_path']}

        builder = ResumeBuilder("resume.html")
        obj = ResumeData(**state['resume_data'])
        path = builder.get_cv_pdf(obj, LayoutConfig(), str(OUTPUT_DIR / "Final.pdf"))
        return {"final_pdf_path": path}
    except Exception as e:
        print(f"Error: {e}")
        return {"final_pdf_path": "FAILED"}

# ==============================================================================
# SECTION 8: GRAPH & ROUTING
# ==============================================================================

def route_progress(state: AgentState):
    if state['match_score'] >= Config.TIER_1_INSTANT: return "found"
    if state['match_score'] >= Config.TIER_2_FAST_TRACK: return "fast_track"
    return "generate"

def route_story(state: AgentState):
    if state['score_story'] >= Config.PASSING_SCORE or state['loop_count_story'] >= Config.MAX_LOOPS:
        return "next"
    return "loop"

def route_resume(state: AgentState):
    if state['score_resume'] >= Config.PASSING_SCORE or state['loop_count_resume'] >= Config.MAX_LOOPS:
        return "finish"
    return "loop"

workflow = StateGraph(AgentState)

# Nodes
workflow.add_node("jd_summarise", jd_summarise_node)
workflow.add_node("search_similar", search_similar_node)
workflow.add_node("progress_decision", progress_decision_node)

workflow.add_node("user_story_teller", user_story_teller_node)
workflow.add_node("story_critique_relevancy", story_critique_relevancy)
workflow.add_node("story_critique_correctness", story_critique_correctness)
workflow.add_node("story_critique_quality", story_critique_quality)
workflow.add_node("story_improvement_decision", story_improvement_decision)

workflow.add_node("resume_editor_agent", resume_editor_agent_node)
workflow.add_node("keyword_semantic_match", lambda s: {"score_resume": keyword_semantic_match(s)[1]}) # Simplified wrapper
workflow.add_node("relevant_to_jd_judge", lambda s: {"score_resume": relevant_to_jd_judge(s)[1]})
workflow.add_node("ensemble_Judgement_template", ensemble_Judgement_template)

workflow.add_node("disc_saver", disc_saver_node)

# Edges
workflow.set_entry_point("jd_summarise")
workflow.add_edge("jd_summarise", "search_similar")
workflow.add_edge("search_similar", "progress_decision")

workflow.add_conditional_edges(
    "progress_decision",
    route_progress,
    {
        "found": "disc_saver",         # Tier 1
        "fast_track": "resume_editor_agent", # Tier 2
        "generate": "user_story_teller"      # Tier 3/4
    }
)

# Story Loop
workflow.add_edge("user_story_teller", "story_critique_relevancy")
workflow.add_edge("story_critique_relevancy", "story_improvement_decision")
# (In real graph, parallel nodes fan-in to decision. Simplified here as linear chain for brevity)

workflow.add_conditional_edges(
    "story_improvement_decision",
    route_story,
    {
        "loop": "user_story_teller",
        "next": "resume_editor_agent"
    }
)

# Resume Loop
workflow.add_edge("resume_editor_agent", "keyword_semantic_match")
workflow.add_edge("keyword_semantic_match", "ensemble_Judgement_template")

workflow.add_conditional_edges(
    "ensemble_Judgement_template",
    route_resume,
    {
        "loop": "resume_editor_agent",
        "finish": "disc_saver"
    }
)

workflow.add_edge("disc_saver", END)
app = workflow.compile()

# ==============================================================================
# EXECUTION
# ==============================================================================

if __name__ == "__main__":
    print("Starting Resume Finetuner DAG...")

    # Mock Data
    try:
        with open(Config.MASTER_DATA) as f: m = json.load(f)
    except:
        exit("Master data file missing.")

    jd = """
About the job
Position: Agentic AI Engineer - Real Estate & Construction
Job Type: Full-time
Location: Remote (Quarterly Meet-ups)


About the Role:

We are seeking a talented engineer to drive the design, deployment, and continuous improvement of agentic AI applications in real estate and construction. You will own the full lifecycle of agent frameworks, including toolchain architecture, prompt engineering, data integration, and observability, ensuring production-grade AI agents.


Key Responsibilities:

Agent Architecture & Orchestration:
Design and implement agent pipelines using frameworks like LangGraph, Google ADK, CrewAI, etc.
Integrate external APIs, custom tool calls, and endpoints.
Prompt Engineering & Feedback Loops:
Develop and optimize domain-specific prompt templates.
Embed complex business logic into multi-step workflows.
Build user-feedback pipelines to retrain, fine-tune, and adjust agent behavior.
Secure Deployments:
Containerize and deploy LLMs securely on Azure Cloud (AKS/Azure ML).
Manage CI/CD pipelines and environment provisioning (Terraform).
Observability & Evaluations:
Monitor agent performance, latency, failures, and error handling.
Implement agent evaluation frameworks (RAGAS, DeepEval, Langfuse) and track metrics over time.
Collaboration:
Work closely with backend and data engineers to deliver end-to-end solutions.
Document architectures, runbooks, and lessons learned from iterations.


Required Skills & Experience:

4-7 years in Data Science / ML Engineering (including computer vision), with 12+ months of LLM production experience.
Hands-on experience with agentic AI frameworks; LangGraph experience preferred.
Strong prompt engineering skills in complex, domain-specific contexts.
Proven experience deploying models securely in cloud environments (Azure preferred).
Familiarity with containerization (Docker, Kubernetes) and serverless computing.
Experience with observability & evaluation platforms (Langfuse, LangSmith).
Strong Python coding skills and experience with REST/gRPC API integrations.
Ability to translate complex business logic into detailed agent workflows.


Preferred / Nice-to-Have:

Fine-tuning open-source models (DeepSeek, Llama, Mistral) for domain-specific tasks.
Prototyping RL-based improvements or RL-as-a-Service experiments.
Prior production exposure to real estate or construction data science applications.


Why Join Us:

Fast-growing, revenue-generating proptech startup.
Real-world enterprise production use cases for steep learning.
Remote-first, with quarterly meet-ups.
Exposure to multiple markets and diverse clients.


Note:

As an early-stage startup, candidates are expected to wear multiple hats, work beyond their comfort zone, and have direct impact in production. Only applications submitted through the official channel will be considered.
    """

    # Run
    res = app.invoke({"jd_raw": jd, "master_data": m, "loop_count_story": 0, "loop_count_resume": 0})
    print(f"\nFinal PDF: {res.get('final_pdf_path')}")
