import re
from collections import Counter
from typing import Any

from matching_engine import compute_skill_overlap
from preprocessing import canonicalize_skill_name
from resume_parser import DEGREE_PATTERN, _split_into_sections

ACTION_VERBS = {
    "achieved", "analyzed", "architected", "automated", "built", "collaborated",
    "configured", "created", "debugged", "delivered", "deployed", "designed",
    "developed", "engineered", "enhanced", "established", "evaluated", "executed",
    "implemented", "improved", "integrated", "launched", "led", "maintained",
    "managed", "migrated", "modeled", "monitored", "optimized", "orchestrated",
    "parsed", "reduced", "refactored", "researched", "resolved", "scaled",
    "streamlined", "tested", "trained", "validated",
}

SOFT_SKILL_CATALOG: dict[str, list[str]] = {
    "Communication": [r"\bcommunication\b", r"\bpresentation\b", r"\bpublic\s+speaking\b"],
    "Leadership": [r"\bleadership\b", r"\bled\s+(?:a\s+)?team\b", r"\bmentoring\b", r"\bmentor\b"],
    "Teamwork & Collaboration": [r"\bteamwork\b", r"\bteam\s+player\b", r"\bcollaborat(?:ed|ion)\b", r"\bcross-functional\b"],
    "Problem Solving": [r"\bproblem[- ]solving\b", r"\btroubleshooting\b", r"\bdebugging\b"],
    "Analytical Thinking": [r"\banalytical\b", r"\bcritical\s+thinking\b", r"\bdecision[- ]making\b"],
    "Time Management": [r"\btime\s+management\b", r"\bmultitasking\b", r"\bdeadline\b"],
    "Adaptability": [r"\badaptability\b", r"\bquick\s+learner\b", r"\bfast\s+learner\b", r"\bflexible\b"],
    "Project Management": [r"\bproject\s+management\b", r"\bstakeholder\b", r"\bplanning\b"],
    "Attention to Detail": [r"\battention\s+to\s+detail\b", r"\bdetail[- ]oriented\b"],
}


def extract_soft_skills(text: str) -> list[str]:
    """Identify soft and interpersonal skills mentioned in resume text."""
    if not text:
        return []
    found: list[str] = []
    for name, patterns in SOFT_SKILL_CATALOG.items():
        if any(re.search(pat, text, re.IGNORECASE) for pat in patterns):
            found.append(name)
    return sorted(found, key=str.lower)

METRIC_PATTERN = re.compile(r"(\d+\s*%|\$\s*\d+|\b\d+\s*\+|\b\d+x\b|\b\d{2,}\b)", re.IGNORECASE)
YEAR_PATTERN = re.compile(r"\b(19|20)\d{2}\b|\b\d+\s*(?:years?|yrs?|months?|mos?)\b", re.IGNORECASE)


def _collect_market_skill_demand(active_jobs: list) -> Counter:
    """Count how many active jobs require each canonical skill."""
    demand: Counter = Counter()
    for job in active_jobs:
        seen_in_job: set[str] = set()
        for raw_skill in job.required_skills_list:
            canonical = canonicalize_skill_name(raw_skill)
            if canonical and canonical.lower() not in seen_in_job:
                seen_in_job.add(canonical.lower())
                demand[canonical] += 1
    return demand


def evaluate_resume_score(resume, active_jobs: list | None = None) -> dict[str, Any]:
    """
    Calculate a deterministic, explainable resume score out of 100 across five dimensions:
    1. Completeness (25)
    2. Skills Relevance (25)
    3. Experience Details (20)
    4. Education Information (15)
    5. Formatting & Structure (15)
    """
    active_jobs = active_jobs or []
    raw_text = resume.raw_text or ""
    sections = _split_into_sections(raw_text)

    summary_lines = [line for line in sections.get("summary", []) if line.strip()]
    skills = resume.skills_list
    education = resume.education_list
    experience = resume.experience_list
    projects = resume.projects_list
    certifications = resume.certifications_list
    word_count = resume.word_count or len(raw_text.split())

    # 1. Completeness (Max 25)
    completeness_items = [
        ("Candidate Name", bool(resume.candidate_name), 2.0),
        ("Contact Email", bool(resume.candidate_email), 3.0),
        ("Phone Number", bool(resume.candidate_phone), 2.0),
        ("Professional Summary", len(summary_lines) > 0, 3.0),
        ("Technical Skills", len(skills) > 0, 5.0),
        ("Education", len(education) > 0, 4.0),
        ("Work Experience", len(experience) > 0, 4.0),
        ("Projects or Certifications", len(projects) > 0 or len(certifications) > 0, 2.0),
    ]
    comp_score = sum(pts for _lbl, ok, pts in completeness_items if ok)
    missing_comp = [lbl for lbl, ok, _pts in completeness_items if not ok]
    comp_reason = (
        f"Present: {len(completeness_items) - len(missing_comp)}/{len(completeness_items)} key sections."
        + (f" Missing: {', '.join(missing_comp)}." if missing_comp else " All core sections detected.")
    )

    # 2. Skills Relevance (Max 25)
    breadth_pts = min(10.0, round((len(skills) / 8.0) * 10.0, 1))
    market_demand = _collect_market_skill_demand(active_jobs)
    market_keys = {k.lower() for k in market_demand}

    matched_market = [s for s in skills if s.lower() in market_keys]
    if active_jobs and skills:
        demand_ratio = len(matched_market) / len(skills)
        best_overlap = 0.0
        for job in active_jobs:
            overlap_pct, _m, _miss = compute_skill_overlap(skills, job.required_skills_list)
            if overlap_pct > best_overlap:
                best_overlap = overlap_pct
        relevance_pts = round(min(15.0, (demand_ratio * 7.5) + ((best_overlap / 100.0) * 7.5)), 1)
        skills_reason = (
            f"{len(skills)} canonical skills detected; {len(matched_market)} match active job demand "
            f"(peak single-job skill coverage: {best_overlap}%)."
        )
    elif skills:
        relevance_pts = min(15.0, round((len(skills) / 10.0) * 15.0, 1))
        skills_reason = f"{len(skills)} canonical technical skills detected."
    else:
        relevance_pts = 0.0
        skills_reason = "No canonical technical skills detected against the skill catalog."

    skills_score = round(min(25.0, breadth_pts + relevance_pts), 1)

    # 3. Experience Details (Max 20)
    exp_and_proj_text = " ".join(experience + projects)
    exp_words = set(re.findall(r"[a-z]+", exp_and_proj_text.lower()))
    verbs_found = sorted(exp_words.intersection(ACTION_VERBS))

    if experience:
        depth_pts = min(8.0, len(experience) * 2.0)
    elif projects:
        depth_pts = min(4.0, len(projects) * 1.0)
    else:
        depth_pts = 0.0

    verb_pts = min(6.0, len(verbs_found) * 1.5)
    has_dates = bool(YEAR_PATTERN.search(exp_and_proj_text))
    has_metrics = bool(METRIC_PATTERN.search(" ".join(experience)))
    impact_pts = (3.0 if has_dates else 0.0) + (3.0 if has_metrics else 0.0)
    exp_score = round(min(20.0, depth_pts + verb_pts + impact_pts), 1)

    exp_reason = (
        f"{len(experience)} experience line(s), {len(verbs_found)} strong action verb(s)"
        + (", dates/durations present" if has_dates else ", no durations/years detected")
        + (", quantified metrics detected." if has_metrics else ", no quantified metrics (e.g., %, numbers) detected.")
    )

    # 4. Education Information (Max 15)
    edu_text = " ".join(education)
    has_edu_section = len(education) > 0
    has_degree = bool(DEGREE_PATTERN.search(edu_text))
    has_edu_detail = bool(
        re.search(r"\b(19|20)\d{2}\b|university|college|institute|gpa|cgpa|%", edu_text, re.IGNORECASE)
    )
    edu_score = (6.0 if has_edu_section else 0.0) + (5.0 if has_degree else 0.0) + (4.0 if has_edu_detail else 0.0)
    if not has_edu_section:
        edu_reason = "No education details detected."
    else:
        edu_reason = (
            f"{len(education)} education entry line(s)"
            + ("; recognized degree keyword found" if has_degree else "; degree title unclear")
            + ("; institution/year details present." if has_edu_detail else "; add graduation year or institution.")
        )

    # 5. Formatting & Structure (Max 15)
    if 180 <= word_count <= 900:
        wc_pts = 6.0
    elif (100 <= word_count < 180) or (900 < word_count <= 1300):
        wc_pts = 4.0
    elif (50 <= word_count < 100) or word_count > 1300:
        wc_pts = 2.0
    else:
        wc_pts = 1.0

    structured_headers = sum(
        1
        for key in ("summary", "skills", "experience", "education", "projects", "certifications")
        if len(sections.get(key, [])) > 0
    )
    header_pts = min(5.0, round((structured_headers / 4.0) * 5.0, 1))

    non_empty_lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    avg_line_len = (sum(len(ln) for ln in non_empty_lines) / len(non_empty_lines)) if non_empty_lines else 0
    hygiene_pts = (2.0 if len(non_empty_lines) >= 8 else 1.0) + (2.0 if 0 < avg_line_len <= 140 else 1.0)

    fmt_score = round(min(15.0, wc_pts + header_pts + hygiene_pts), 1)
    fmt_reason = (
        f"{word_count} words, {structured_headers}/6 standard sections with clear headings, "
        f"{len(non_empty_lines)} structured lines."
    )

    breakdown = [
        {
            "category": "Completeness",
            "score": round(comp_score, 1),
            "max_score": 25.0,
            "percentage": round((comp_score / 25.0) * 100, 1),
            "reason": comp_reason,
        },
        {
            "category": "Skills Relevance",
            "score": skills_score,
            "max_score": 25.0,
            "percentage": round((skills_score / 25.0) * 100, 1),
            "reason": skills_reason,
        },
        {
            "category": "Experience Details",
            "score": exp_score,
            "max_score": 20.0,
            "percentage": round((exp_score / 20.0) * 100, 1),
            "reason": exp_reason,
        },
        {
            "category": "Education Information",
            "score": round(edu_score, 1),
            "max_score": 15.0,
            "percentage": round((edu_score / 15.0) * 100, 1),
            "reason": edu_reason,
        },
        {
            "category": "Formatting & Structure",
            "score": fmt_score,
            "max_score": 15.0,
            "percentage": round((fmt_score / 15.0) * 100, 1),
            "reason": fmt_reason,
        },
    ]

    total_score = round(min(100.0, sum(item["score"] for item in breakdown)), 1)
    if total_score >= 80:
        grade_label, grade_color = "Excellent", "success"
    elif total_score >= 65:
        grade_label, grade_color = "Strong", "primary"
    elif total_score >= 45:
        grade_label, grade_color = "Needs Improvement", "warning"
    else:
        grade_label, grade_color = "Weak", "danger"

    return {
        "total_score": total_score,
        "grade_label": grade_label,
        "grade_color": grade_color,
        "breakdown": breakdown,
        "verbs_found": verbs_found,
        "summary_present": len(summary_lines) > 0,
        "summary_word_count": len(" ".join(summary_lines).split()),
        "structured_headers": structured_headers,
    }


def generate_resume_improvements(
    resume,
    score_report: dict[str, Any],
    active_jobs: list | None = None,
) -> dict[str, Any]:
    """Generate actionable, section-specific resume improvement suggestions."""
    active_jobs = active_jobs or []
    raw_text = resume.raw_text or ""
    sections = _split_into_sections(raw_text)
    summary_lines = [line for line in sections.get("summary", []) if line.strip()]
    skills = resume.skills_list
    experience = resume.experience_list
    education = resume.education_list
    projects = resume.projects_list
    certifications = resume.certifications_list
    word_count = resume.word_count or len(raw_text.split())

    tips: list[dict[str, str]] = []

    # Contact & Missing Sections
    if not resume.candidate_email or not resume.candidate_phone:
        missing_contact = []
        if not resume.candidate_email:
            missing_contact.append("email address")
        if not resume.candidate_phone:
            missing_contact.append("phone number")
        tips.append({
            "category": "Contact & Header",
            "priority": "High",
            "issue": f"Missing {' and '.join(missing_contact)} in resume header.",
            "suggestion": "Place your full name, professional email, and reachable phone number at the top of page 1.",
        })

    # Professional Summary
    summary_words = len(" ".join(summary_lines).split())
    if not summary_lines:
        summary_advice = (
            "No Professional Summary section was detected. Adding a concise 2–3 line summary helps "
            "recruiters and NLP screeners immediately understand your target role and core strengths."
        )
        tips.append({
            "category": "Professional Summary",
            "priority": "High",
            "issue": "Missing Professional Summary / Objective section.",
            "suggestion": (
                "Add a 'SUMMARY' heading with 2–3 lines stating your target role, experience level, "
                "and top 3–4 technical skills."
            ),
        })
    elif summary_words < 18:
        summary_advice = (
            f"Your summary is brief ({summary_words} words). Expand it to 25–50 words with domain keywords "
            "and a measurable highlight."
        )
        tips.append({
            "category": "Professional Summary",
            "priority": "Medium",
            "issue": f"Professional summary is very short ({summary_words} words).",
            "suggestion": "Include your primary tech stack, years of experience or academic focus, and key outcomes.",
        })
    else:
        summary_advice = f"Good summary structure ({summary_words} words). Ensure it mirrors keywords from your target job description."

    # Technical Skills
    market_demand = _collect_market_skill_demand(active_jobs)
    existing_lower = {s.lower() for s in skills}
    top_missing_market = [
        skill for skill, _cnt in market_demand.most_common(12) if skill.lower() not in existing_lower
    ][:5]

    if len(skills) < 5:
        skills_advice = (
            f"Only {len(skills)} recognized technical skill(s) were detected. Recruiters and ATS filters "
            "typically expect a clear Technical Skills section listing languages, frameworks, databases, and tools."
        )
        tips.append({
            "category": "Technical Skills",
            "priority": "High",
            "issue": f"Low number of detected technical skills ({len(skills)}).",
            "suggestion": (
                "Add a dedicated 'TECHNICAL SKILLS' section grouping Languages, Frameworks, Databases, and Tools."
                + (f" In-demand skills across current openings include: {', '.join(top_missing_market)}." if top_missing_market else "")
            ),
        })
    else:
        skills_advice = (
            f"{len(skills)} technical skills detected. Keep them grouped cleanly by category"
            + (f"; consider learning high-demand additions such as {', '.join(top_missing_market[:3])}." if top_missing_market else ".")
        )
        if top_missing_market:
            tips.append({
                "category": "Technical Skills",
                "priority": "Low",
                "issue": "Additional high-demand skills appear frequently across open roles.",
                "suggestion": f"If you have experience with them (or plan to upskill), consider {', '.join(top_missing_market[:4])}.",
            })

    # Work Experience & Weak Descriptions
    verbs_found = score_report.get("verbs_found", [])
    has_metrics = bool(METRIC_PATTERN.search(" ".join(experience)))
    short_exp_lines = [ln for ln in experience if len(ln.split()) < 5]

    if not experience:
        experience_advice = (
            "No Work Experience section was detected. If you are a student or fresher, include internships, "
            "industrial training, or freelance work under an 'EXPERIENCE' or 'INTERNSHIPS' heading."
        )
        tips.append({
            "category": "Work Experience",
            "priority": "High",
            "issue": "No Work Experience or Internship section detected.",
            "suggestion": (
                "Add a 'WORK EXPERIENCE' or 'INTERNSHIPS' section with role title, organization, dates, and "
                "2–3 bullet points per role describing what you built."
            ),
        })
    else:
        exp_issues = []
        if len(verbs_found) < 2:
            exp_issues.append("few strong action verbs")
            tips.append({
                "category": "Work Experience",
                "priority": "Medium",
                "issue": "Experience bullets use few strong action verbs.",
                "suggestion": "Start each bullet with impactful verbs such as Built, Designed, Implemented, Optimized, or Automated.",
            })
        if not has_metrics:
            exp_issues.append("no quantified results")
            tips.append({
                "category": "Work Experience",
                "priority": "Medium",
                "issue": "Work experience descriptions lack measurable metrics.",
                "suggestion": "Quantify impact wherever possible (e.g., 'Improved query speed by 35%', 'Processed 10,000+ records').",
            })
        if len(short_exp_lines) >= max(2, len(experience) // 2):
            exp_issues.append("short or vague bullet lines")
            tips.append({
                "category": "Work Experience",
                "priority": "Medium",
                "issue": "Several experience lines are very short (under 5 words) and lack context.",
                "suggestion": "Expand short lines using the Action + Tool + Result format (what you did, which technology, and the outcome).",
            })
        if exp_issues:
            experience_advice = f"Experience section detected ({len(experience)} lines), but has {', '.join(exp_issues)}."
        else:
            experience_advice = f"Strong experience details ({len(experience)} lines with action verbs and measurable context)."

    # Education, Projects, Certifications
    if not education:
        tips.append({
            "category": "Education",
            "priority": "High",
            "issue": "Education section was not detected.",
            "suggestion": "Include an 'EDUCATION' section with degree name, institution, and graduation year.",
        })
    if not projects:
        tips.append({
            "category": "Projects",
            "priority": "Medium",
            "issue": "No Projects section detected.",
            "suggestion": "Add a 'PROJECTS' section detailing 2–3 hands-on projects with technologies used and your contribution.",
        })
    if not certifications:
        tips.append({
            "category": "Certifications",
            "priority": "Low",
            "issue": "No Certifications listed.",
            "suggestion": "Add relevant certifications (e.g., AWS, Azure, Google Cloud, Coursera, or NPTEL) if completed.",
        })

    # Length & Formatting
    if word_count < 150:
        tips.append({
            "category": "Formatting & Structure",
            "priority": "High",
            "issue": f"Resume text is too brief ({word_count} words).",
            "suggestion": "Aim for 250–650 words with clear section headings (SUMMARY, SKILLS, EXPERIENCE, EDUCATION, PROJECTS).",
        })
    elif word_count > 1000:
        tips.append({
            "category": "Formatting & Structure",
            "priority": "Low",
            "issue": f"Resume text is lengthy ({word_count} words).",
            "suggestion": "Trim older or redundant bullets so key technical achievements fit concisely within 1–2 pages.",
        })

    priority_rank = {"High": 0, "Medium": 1, "Low": 2}
    tips.sort(key=lambda item: priority_rank.get(item["priority"], 3))

    return {
        "tips": tips,
        "summary_advice": summary_advice,
        "skills_advice": skills_advice,
        "experience_advice": experience_advice,
        "missing_sections": resume.missing_sections_list,
    }


def analyze_skill_gap(resume, target_job, active_jobs: list | None = None) -> dict[str, Any]:
    """
    Compare candidate resume skills against a selected job's required skills
    and recommend prioritized skills to learn.
    """
    active_jobs = active_jobs or []
    resume_skills = resume.skills_list
    if target_job is None:
        return {
            "job": None,
            "available_skills": [],
            "missing_skills": [],
            "coverage_percentage": 0.0,
            "recommended_to_learn": [],
        }

    coverage_pct, available_skills, missing_skills = compute_skill_overlap(
        resume_skills,
        target_job.required_skills_list,
    )

    market_demand = _collect_market_skill_demand(active_jobs)
    domain_demand = _collect_market_skill_demand(
        [j for j in active_jobs if j.domain == target_job.domain]
    )

    recommended_to_learn: list[dict[str, Any]] = []
    seen_learn: set[str] = set()

    # Priority 1: Missing skills directly required by the selected job
    for skill in missing_skills:
        seen_learn.add(skill.lower())
        recommended_to_learn.append({
            "skill": skill,
            "priority": "Required for Selected Job",
            "badge_class": "danger",
            "job_demand": market_demand.get(skill, 1),
            "reason": f"Explicitly required for {target_job.title}.",
        })

    # Priority 2: High-demand skills in the same job domain not yet on the resume
    resume_keys = {s.lower() for s in resume_skills}
    for skill, cnt in domain_demand.most_common(10):
        if skill.lower() in resume_keys or skill.lower() in seen_learn:
            continue
        seen_learn.add(skill.lower())
        recommended_to_learn.append({
            "skill": skill,
            "priority": f"Popular in {target_job.domain}",
            "badge_class": "primary",
            "job_demand": market_demand.get(skill, cnt),
            "reason": f"Appears in {cnt} active {target_job.domain} job posting(s).",
        })
        if len(recommended_to_learn) >= len(missing_skills) + 4:
            break

    return {
        "job": target_job,
        "available_skills": available_skills,
        "missing_skills": missing_skills,
        "coverage_percentage": coverage_pct,
        "recommended_to_learn": recommended_to_learn,
    }
