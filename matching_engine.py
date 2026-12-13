from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from preprocessing import canonicalize_skill_name, preprocess_for_matching


@dataclass
class MatchResult:
    """Calculated match metrics between a resume and a single job posting."""

    job_id: int
    similarity_score: float
    tfidf_score: float
    skill_match_score: float
    matching_skills: list[str]
    missing_skills: list[str]


def compute_skill_overlap(
    resume_skills: list[str],
    required_skills: list[str],
) -> tuple[float, list[str], list[str]]:
    """Compare candidate skills against job required skills using canonical matching."""
    canonical_resume = {
        canonicalize_skill_name(skill).lower(): canonicalize_skill_name(skill)
        for skill in resume_skills
        if skill.strip()
    }

    matching: list[str] = []
    missing: list[str] = []
    seen_req: set[str] = set()

    for raw_req in required_skills:
        canonical_req = canonicalize_skill_name(raw_req)
        key = canonical_req.lower()
        if not key or key in seen_req:
            continue
        seen_req.add(key)
        if key in canonical_resume:
            matching.append(canonical_req)
        else:
            missing.append(canonical_req)

    total_required = len(matching) + len(missing)
    if total_required == 0:
        return 0.0, matching, missing

    overlap_pct = round((len(matching) / total_required) * 100.0, 1)
    return overlap_pct, matching, missing


def calculate_resume_job_matches(
    resume_cleaned_text: str,
    resume_skills: list[str],
    jobs: list,
) -> list[MatchResult]:
    """
    Compute TF-IDF cosine similarity and skill overlap between one resume and all jobs.

    Note: Protected personal attributes (name, email, phone, demographics) are
    excluded from the text vectors and play zero role in ranking.
    """
    if not jobs:
        return []

    resume_doc = preprocess_for_matching(resume_cleaned_text)
    if not resume_doc:
        resume_doc = " ".join(s.lower() for s in resume_skills)

    job_docs = [preprocess_for_matching(job.combined_text) for job in jobs]
    corpus = [resume_doc] + job_docs

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)

    resume_vec = tfidf_matrix[0:1]
    job_vecs = tfidf_matrix[1:]
    similarities = cosine_similarity(resume_vec, job_vecs).flatten()
    similarities = np.clip(similarities, 0.0, 1.0)

    results: list[MatchResult] = []
    for idx, job in enumerate(jobs):
        tfidf_pct = round(float(similarities[idx]) * 100.0, 1)
        skill_pct, matching_skills, missing_skills = compute_skill_overlap(
            resume_skills,
            job.required_skills_list,
        )

        # Transparent weighted score: 50% TF-IDF text similarity + 50% required skill overlap
        combined_score = round((0.5 * tfidf_pct) + (0.5 * skill_pct), 1)
        combined_score = min(100.0, max(0.0, combined_score))

        results.append(
            MatchResult(
                job_id=job.id,
                similarity_score=combined_score,
                tfidf_score=tfidf_pct,
                skill_match_score=skill_pct,
                matching_skills=matching_skills,
                missing_skills=missing_skills,
            )
        )

    results.sort(key=lambda item: item.similarity_score, reverse=True)
    return results
