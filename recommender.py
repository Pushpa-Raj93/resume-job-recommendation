import json

from database import db
from matching_engine import calculate_resume_job_matches
from models import Job, Recommendation, Resume


def generate_recommendations_for_resume(resume: Resume) -> list[Recommendation]:
    """Calculate and persist job recommendations for a given resume."""
    active_jobs = Job.query.filter_by(is_active=True).all()

    # Remove stale recommendations for deleted or inactive jobs
    active_job_ids = {job.id for job in active_jobs}
    existing_recs = Recommendation.query.filter_by(resume_id=resume.id).all()
    existing_by_job_id: dict[int, Recommendation] = {}

    for rec in existing_recs:
        if rec.job_id not in active_job_ids:
            db.session.delete(rec)
        else:
            existing_by_job_id[rec.job_id] = rec

    if not active_jobs:
        db.session.commit()
        return []

    matches = calculate_resume_job_matches(
        resume_cleaned_text=resume.cleaned_text or resume.raw_text,
        resume_skills=resume.skills_list,
        jobs=active_jobs,
    )

    for match in matches:
        rec = existing_by_job_id.get(match.job_id)
        if rec is None:
            rec = Recommendation(resume_id=resume.id, job_id=match.job_id)
            db.session.add(rec)

        rec.similarity_score = match.similarity_score
        rec.tfidf_score = match.tfidf_score
        rec.skill_match_score = match.skill_match_score
        rec.matching_skills = json.dumps(match.matching_skills)
        rec.missing_skills = json.dumps(match.missing_skills)

    db.session.commit()
    return (
        Recommendation.query.filter_by(resume_id=resume.id)
        .join(Job)
        .filter(Job.is_active.is_(True))
        .order_by(Recommendation.similarity_score.desc())
        .all()
    )


def get_filtered_recommendations(
    resume_id: int,
    domain: str = "",
    employment_type: str = "",
    min_score: float = 0.0,
    search_query: str = "",
) -> list[Recommendation]:
    """Retrieve ranked recommendations for a resume with optional filters."""
    query = (
        Recommendation.query.filter_by(resume_id=resume_id)
        .join(Job)
        .filter(Job.is_active.is_(True))
    )

    if domain:
        query = query.filter(Job.domain == domain)
    if employment_type:
        query = query.filter(Job.employment_type == employment_type)
    if min_score > 0:
        query = query.filter(Recommendation.similarity_score >= min_score)
    if search_query:
        pattern = f"%{search_query.strip()}%"
        query = query.filter(
            db.or_(
                Job.title.ilike(pattern),
                Job.company.ilike(pattern),
                Job.location.ilike(pattern),
                Job.required_skills.ilike(pattern),
            )
        )

    return query.order_by(Recommendation.similarity_score.desc()).all()


def refresh_all_resume_recommendations() -> None:
    """Recompute recommendations for every resume (e.g., after job updates)."""
    resumes = Resume.query.all()
    for resume in resumes:
        generate_recommendations_for_resume(resume)
