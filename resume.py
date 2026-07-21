# resume.py
# ============================================================
# Resume analysis endpoints (Gemini-powered)
#
# Fixed July 2026:
#   - Migrated from the deprecated `google-generativeai` SDK to the
#     official `google-genai` SDK (the old one is EOL and rejects
#     new-format "AQ." API keys).
#   - Replaced `gemini-2.0-flash`, which Google shut down on
#     June 1, 2026, with `gemini-2.5-flash` (override with the
#     GEMINI_MODEL env var).
#   - Model calls are now truly async (the old code made blocking
#     calls inside `async def`, freezing the event loop).
#   - Requests native JSON output from the model and parses it
#     defensively.
# ============================================================

import io
import json
import os
import re

import pdfplumber
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from google import genai
from google.genai import types
from pydantic import BaseModel

router = APIRouter()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is not set. Add it to your .env file or environment."
    )

# Google retires models on a roughly yearly cadence, so keep the model
# name configurable instead of hard-coding it at every call site.
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

client = genai.Client(api_key=API_KEY)

JSON_CONFIG = types.GenerateContentConfig(response_mime_type="application/json")


async def _generate_json(prompt: str) -> dict:
    """Call Gemini asking for JSON and return the parsed dict.

    Raises HTTPException with a useful message on failure so every
    endpoint surfaces errors consistently.
    """
    try:
        response = await client.aio.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=JSON_CONFIG,
        )
    except Exception as e:  # network/auth/model errors from the API
        raise HTTPException(status_code=502, detail=f"Gemini API error: {e}")

    text = (response.text or "").strip()
    if not text:
        raise HTTPException(
            status_code=502,
            detail="Gemini returned an empty response (possibly blocked content).",
        )

    # response_mime_type="application/json" should give clean JSON, but
    # stay defensive: strip code fences and slice to the outermost braces.
    text = re.sub(r"```json\s*|```\s*", "", text).strip()
    start, end = text.find("{"), text.rfind("}") + 1
    if start == -1 or end == 0:
        raise HTTPException(status_code=502, detail="Gemini response contained no JSON object.")

    try:
        return json.loads(text[start:end])
    except json.JSONDecodeError:
        raise HTTPException(status_code=502, detail="Failed to parse AI response as JSON.")


# ============================================================
# PDF TEXT EXTRACTION
# ============================================================

MAX_PDF_BYTES = 10 * 1024 * 1024  # 10 MB


def _extract_pdf_text(filename: str, data: bytes) -> str:
    """Extract text from an uploaded PDF, with helpful errors."""
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF too large (max 10 MB).")
    if not data.startswith(b"%PDF"):
        raise HTTPException(
            status_code=400,
            detail=f"'{filename}' is not a PDF. Please upload a .pdf file.",
        )

    try:
        pages = []
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page in pdf.pages:
                pages.append(page.extract_text() or "")
        text = "\n\n".join(pages).strip()
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Could not read this PDF (it may be corrupted or password-protected).",
        )

    if len(text) < 50:
        raise HTTPException(
            status_code=422,
            detail=(
                "No selectable text found in this PDF - it is probably a scanned "
                "image. Export the resume as a text-based PDF, or paste the text "
                "into the /analyze endpoint instead."
            ),
        )
    return text


# ============================================================
# DATA MODELS (what the frontend sends)
# ============================================================

class ResumeAnalyzeRequest(BaseModel):
    resume_text: str              # The full text copy-pasted from resume
    target_role: str              # e.g. "Software Engineer", "Data Scientist"
    target_companies: list[str] = []   # e.g. ["Google", "Amazon"] (optional)


class ATSRequest(BaseModel):
    resume_text: str
    job_description: str          # The JD they're applying to


# ============================================================
# ENDPOINT 1: Full Resume Analysis
# Frontend calls: POST /ai/resume/analyze
# ============================================================

@router.post("/analyze")
async def analyze_resume(req: ResumeAnalyzeRequest):
    companies_text = (
        f"Target companies: {', '.join(req.target_companies)}"
        if req.target_companies
        else ""
    )

    prompt = f"""
    You are an expert technical recruiter at a top tech company who has reviewed 10,000+ resumes.
    Analyze this resume for a {req.target_role} position.
    {companies_text}

    RESUME:
    {req.resume_text}

    Return ONLY a JSON object (no markdown, no explanation):
    {{
        "overall_score": <number 0-100>,
        "section_scores": {{
            "contact_info": <0-10>,
            "skills": <0-20>,
            "experience": <0-30>,
            "projects": <0-25>,
            "education": <0-15>
        }},
        "strengths": [
            "<specific strength 1>",
            "<specific strength 2>",
            "<specific strength 3>"
        ],
        "critical_issues": [
            "<most important thing to fix>",
            "<second most important>",
            "<third>"
        ],
        "missing_keywords": [
            "<important keyword missing for {req.target_role}>"
        ],
        "quick_wins": [
            "<easy fix that will immediately improve resume>"
        ],
        "verdict": "<2 sentence honest overall verdict>",
        "shortlist_probability": "<Low/Medium/High>",
        "experience_level_detected": "<Fresher/Junior/Mid/Senior>"
    }}
    """

    result = await _generate_json(prompt)
    return {
        "success": True,
        "target_role": req.target_role,
        "analysis": result,
    }


# ============================================================
# ENDPOINT 2: ATS Score Against a Job Description
# Frontend calls: POST /ai/resume/ats-score
# ============================================================

@router.post("/ats-score")
async def ats_score(req: ATSRequest):
    prompt = f"""
    You are an ATS (Applicant Tracking System) scanner like the ones used by Google, Amazon, TCS etc.

    Simulate scanning this resume against the job description and give an ATS compatibility score.

    RESUME:
    {req.resume_text}

    JOB DESCRIPTION:
    {req.job_description}

    Return ONLY a JSON object (no markdown):
    {{
        "ats_score": <number 0-100>,
        "keyword_match": {{
            "matched_keywords": ["<keyword found in both resume and JD>"],
            "missing_keywords": ["<important JD keyword NOT in resume>"],
            "match_percentage": <number 0-100>
        }},
        "section_feedback": {{
            "skills_match": "<how well skills match the JD>",
            "experience_match": "<how well experience matches>",
            "education_match": "<education fit>"
        }},
        "ats_friendly_issues": [
            "<formatting issue that confuses ATS>",
            "<another issue>"
        ],
        "recommended_additions": [
            "<exact phrase to add to resume to improve ATS score>",
            "<another phrase>"
        ],
        "rewritten_summary": "<a 3-sentence professional summary optimized for this JD that they can add to resume>",
        "will_pass_ats": <true or false>
    }}
    """

    result = await _generate_json(prompt)
    return {
        "success": True,
        "ats_score": result.get("ats_score", 0),
        "will_pass_ats": result.get("will_pass_ats", False),
        "details": result,
    }


# ============================================================
# ENDPOINT 3: Rewrite a Bullet Point to Sound Better
# Frontend calls: POST /ai/resume/improve-bullet
# ============================================================

class BulletRequest(BaseModel):
    bullet: str             # Original bullet point
    context: str = ""       # What the project/role was about


@router.post("/improve-bullet")
async def improve_bullet(req: BulletRequest):
    # Note: the original bullet is NOT embedded inside the JSON template
    # (quotes in user text used to produce invalid JSON). We echo it back
    # from Python instead.
    prompt = f"""
    You are a resume coach. Rewrite this resume bullet point to be stronger.

    Original: {req.bullet}
    {"Context: " + req.context if req.context else ""}

    Rules:
    - Start with a strong action verb
    - Add numbers/metrics if possible (estimate if not given)
    - Show impact, not just tasks
    - Keep it under 20 words
    - Make it ATS-friendly

    Return ONLY JSON:
    {{
        "improved": "<rewritten bullet>",
        "alternatives": ["<another version>", "<another version>"],
        "why_better": "<one sentence explanation>"
    }}
    """

    result = await _generate_json(prompt)
    result["original"] = req.bullet
    return result


# ============================================================
# ENDPOINT 4: Check if Resume is Fresher/Placement Ready
# Frontend calls: POST /ai/resume/placement-check
# ============================================================

class PlacementCheckRequest(BaseModel):
    resume_text: str
    dream_company: str = "product-based company"


@router.post("/placement-check")
async def placement_check(req: PlacementCheckRequest):
    prompt = f"""
    A college student is preparing for campus placements at {req.dream_company}.
    Review their resume specifically for Indian tech campus placements.

    RESUME:
    {req.resume_text}

    Return ONLY JSON:
    {{
        "placement_ready_score": <0-100>,
        "checklist": {{
            "has_github_link": <true/false>,
            "has_linkedin": <true/false>,
            "has_leetcode_or_cf": <true/false>,
            "has_projects": <true/false>,
            "has_internship": <true/false>,
            "has_relevant_skills": <true/false>,
            "one_page": <true/false>,
            "cgpa_mentioned": <true/false>
        }},
        "top_3_improvements": [
            "<most impactful change for placements>",
            "<second>",
            "<third>"
        ],
        "stands_out_because": "<what makes this resume memorable, if anything>",
        "red_flags": ["<anything that could get resume rejected immediately>"],
        "estimated_interview_calls": "<Low (0-2) / Medium (3-6) / High (7+) per 10 applications>"
    }}
    """

    result = await _generate_json(prompt)
    return {"success": True, "report": result}


# ============================================================
# ENDPOINT 5: Convert an Uploaded PDF Resume to Text + JSON
# Frontend calls: POST /ai/resume/pdf-to-json  (multipart/form-data)
# ============================================================

@router.post("/pdf-to-json")
async def pdf_to_json(file: UploadFile = File(...)):
    data = await file.read()
    resume_text = _extract_pdf_text(file.filename or "upload", data)

    prompt = f"""
    Convert this resume text into structured JSON.
    Extract only what is actually present - use null for missing fields
    and [] for empty lists. Do not invent information.

    RESUME TEXT:
    {resume_text}

    Return ONLY a JSON object:
    {{
        "name": "<full name or null>",
        "email": "<email or null>",
        "phone": "<phone or null>",
        "links": {{"github": "<url or null>", "linkedin": "<url or null>", "portfolio": "<url or null>", "other": []}},
        "summary": "<profile/objective text or null>",
        "skills": ["<skill>"],
        "experience": [{{"company": "", "role": "", "duration": "", "points": [""]}}],
        "projects": [{{"name": "", "tech": [""], "points": [""]}}],
        "education": [{{"institution": "", "degree": "", "year": "", "score": ""}}],
        "certifications": ["<certification>"],
        "achievements": ["<achievement>"]
    }}
    """

    structured = await _generate_json(prompt)
    return {
        "success": True,
        "filename": file.filename,
        "resume_text": resume_text,  # feed this into the other endpoints
        "structured": structured,
    }


# ============================================================
# ENDPOINT 6: Analyze an Uploaded PDF Directly
# Frontend calls: POST /ai/resume/analyze-pdf  (multipart/form-data)
# ============================================================

@router.post("/analyze-pdf")
async def analyze_pdf(
    file: UploadFile = File(...),
    target_role: str = Form(...),
    target_companies: str = Form(""),  # comma-separated, e.g. "Google, Amazon"
):
    data = await file.read()
    resume_text = _extract_pdf_text(file.filename or "upload", data)
    companies = [c.strip() for c in target_companies.split(",") if c.strip()]
    return await analyze_resume(
        ResumeAnalyzeRequest(
            resume_text=resume_text,
            target_role=target_role,
            target_companies=companies,
        )
    )
