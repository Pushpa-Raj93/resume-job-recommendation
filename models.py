import json
from datetime import datetime, timezone
from flask_login import UserMixin
from werkzeug.security import check_password_hash, generate_password_hash

from database import db


def utc_now() -> datetime:
    """Return current UTC naive datetime compatible with SQLite."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _safe_json_loads(raw_value: str | None, default):
    """Safely deserialize JSON stored in text columns."""
    if not raw_value:
        return default
    try:
        return json.loads(raw_value)
    except (json.JSONDecodeError, TypeError):
        return default


class User(UserMixin, db.Model):
    """Registered platform user (candidate or admin)."""

    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), nullable=False, default="candidate")
    is_active = db.Column(db.Boolean, nullable=False, default=True)
    created_at = db.Column(db.DateTime, nullable=False, default=utc_now)

    resumes = db.relationship(
        "Resume",
        back_populates="user",
        cascade="all, delete-orphan",
        order_by="Resume.uploaded_at.desc()",
        lazy=True,
    )

    def set_password(self, password: str) -> None:
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        return check_password_hash(self.password_hash, password)

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    def __repr__(self) -> str:
        return f"<User {self.email} ({self.role})>"


class Resume(db.Model):
    """Uploaded candidate resume and parsed/analyzed NLP artifacts."""

    __tablename__ = "resumes"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    original_filename = db.Column(db.String(255), nullable=False)
    stored_filename = db.Column(db.String(255), nullable=False)
    file_type = db.Column(db.String(10), nullable=False)
    file_size_bytes = db.Column(db.Integer, nullable=False)

    raw_text = db.Column(db.Text, nullable=False)
    cleaned_text = db.Column(db.Text, nullable=False)

    candidate_name = db.Column(db.String(150), nullable=True)
    candidate_email = db.Column(db.String(150), nullable=True)
    candidate_phone = db.Column(db.String(50), nullable=True)

    education = db.Column(db.Text, nullable=True)
    skills = db.Column(db.Text, nullable=True)
    experience = db.Column(db.Text, nullable=True)
    certifications = db.Column(db.Text, nullable=True)
    projects = db.Column(db.Text, nullable=True)
    missing_sections = db.Column(db.Text, nullable=True)
    top_keywords = db.Column(db.Text, nullable=True)

    word_count = db.Column(db.Integer, nullable=False, default=0)
    completeness_score = db.Column(db.Float, nullable=False, default=0.0)
    uploaded_at = db.Column(db.DateTime, nullable=False, default=utc_now)

    user = db.relationship("User", back_populates="resumes")
    recommendations = db.relationship(
        "Recommendation",
        back_populates="resume",
        cascade="all, delete-orphan",
        order_by="Recommendation.similarity_score.desc()",
        lazy=True,
    )

    @property
    def skills_list(self) -> list[str]:
        return _safe_json_loads(self.skills, [])

    @property
    def education_list(self) -> list[str]:
        return _safe_json_loads(self.education, [])

    @property
    def experience_list(self) -> list[str]:
        return _safe_json_loads(self.experience, [])

    @property
    def certifications_list(self) -> list[str]:
        return _safe_json_loads(self.certifications, [])

    @property
    def projects_list(self) -> list[str]:
        return _safe_json_loads(self.projects, [])

    @property
    def missing_sections_list(self) -> list[str]:
        return _safe_json_loads(self.missing_sections, [])

    @property
    def top_keywords_list(self) -> list[dict]:
        return _safe_json_loads(self.top_keywords, [])

    @property
    def file_size_kb(self) -> float:
        return round(self.file_size_bytes / 1024.0, 1)

    def __repr__(self) -> str:
        return f"<Resume {self.id}: {self.original_filename}>"


class Job(db.Model):
    """Job opportunity managed in the platform database."""

    __tablename__ = "jobs"

    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(150), nullable=False)
    company = db.Column(db.String(150), nullable=False)
    location = db.Column(db.String(120), nullable=False)
    employment_type = db.Column(db.String(60), nullable=False, default="Full-time")
    experience_required = db.Column(db.String(80), nullable=False)
    domain = db.Column(db.String(80), nullable=False, default="Software Engineering")
    salary_range = db.Column(db.String(80), nullable=True)
    description = db.Column(db.Text, nullable=False)
    required_skills = db.Column(db.Text, nullable=False)
    is_active = db.Column(db.Boolean, nullable=False, default=True)
    created_at = db.Column(db.DateTime, nullable=False, default=utc_now)
    updated_at = db.Column(db.DateTime, nullable=False, default=utc_now, onupdate=utc_now)

    recommendations = db.relationship(
        "Recommendation",
        back_populates="job",
        cascade="all, delete-orphan",
        lazy=True,
    )

    @property
    def required_skills_list(self) -> list[str]:
        if not self.required_skills:
            return []
        return [s.strip() for s in self.required_skills.split(",") if s.strip()]

    @property
    def combined_text(self) -> str:
        """Return text representation used for TF-IDF vectorization."""
        return (
            f"{self.title} {self.domain} {self.experience_required} "
            f"{self.description} {self.required_skills}"
        )

    def __repr__(self) -> str:
        return f"<Job {self.id}: {self.title} at {self.company}>"


class Recommendation(db.Model):
    """Calculated match result between a candidate resume and a job posting."""

    __tablename__ = "recommendations"
    __table_args__ = (
        db.UniqueConstraint("resume_id", "job_id", name="uq_resume_job_recommendation"),
    )

    id = db.Column(db.Integer, primary_key=True)
    resume_id = db.Column(db.Integer, db.ForeignKey("resumes.id"), nullable=False, index=True)
    job_id = db.Column(db.Integer, db.ForeignKey("jobs.id"), nullable=False, index=True)

    similarity_score = db.Column(db.Float, nullable=False)
    tfidf_score = db.Column(db.Float, nullable=False, default=0.0)
    skill_match_score = db.Column(db.Float, nullable=False, default=0.0)

    matching_skills = db.Column(db.Text, nullable=True)
    missing_skills = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=utc_now)

    resume = db.relationship("Resume", back_populates="recommendations")
    job = db.relationship("Job", back_populates="recommendations")

    @property
    def matching_skills_list(self) -> list[str]:
        return _safe_json_loads(self.matching_skills, [])

    @property
    def missing_skills_list(self) -> list[str]:
        return _safe_json_loads(self.missing_skills, [])

    def __repr__(self) -> str:
        return f"<Recommendation resume={self.resume_id} job={self.job_id} score={self.similarity_score}%>"
