# TalentMatch AI — Complete Project Guide & Source Code (Single-File Reference)

This single document explains the architecture, database design, NLP/ML algorithms, and includes the **complete source code** of every file in the **AI-Based Resume Screening and Job Recommendation System**.

---

## Architecture & How Everything Connects

1. **Authentication & Security (`app.py`, `models.py`, `forms.py`, `config.py`)**:
   - Users register with hashed passwords (`werkzeug.security.generate_password_hash`) and sign in via `Flask-Login`.
   - Every form is protected against CSRF using `Flask-WTF`.
   - Role-based access control (`@admin_required`) blocks candidates from `/admin/*` with `403 Forbidden`, and resume/recommendation routes verify ownership (`resume.user_id == current_user.id`).

2. **Resume Upload & Parsing (`resume_parser.py`, `preprocessing.py`)**:
   - Uploaded `.pdf` and `.docx` files (max 5 MB) are saved with UUID-prefixed filenames in `uploads/`.
   - `pdfplumber` (with `PyPDF2` fallback) extracts PDF text; `python-docx` extracts DOCX paragraphs and tables.
   - Section headers and regex rules parse candidate name, email, phone, education, work experience, projects, and certifications, while computing a completeness score and listing missing sections.

3. **NLP & AI Job Matching (`preprocessing.py`, `matching_engine.py`, `recommender.py`)**:
   - Text is cleaned (URLs/emails removed; `C++`, `C#`, `.NET`, `Node.js` normalized; stopwords filtered).
   - `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` converts the resume and active job descriptions into vectors.
   - `cosine_similarity` measures text similarity (`tfidf_score`), combined 50/50 with canonical required-skill overlap (`skill_match_score`) into `similarity_score` (`0–100%`).
   - Protected personal attributes are excluded from TF-IDF vectors so they never influence rankings.

4. **Database (`database.py`, `models.py`)**:
   - SQLAlchemy manages 4 linked tables: `users` -> `resumes` -> `recommendations` <- `jobs` (using SQLite locally or PostgreSQL via `DATABASE_URL` in production).

---

## 1. Configuration & Database Setup

### `requirements.txt`

All Python dependencies for Flask, SQLAlchemy, Scikit-learn, Pandas, NumPy, PDF/DOCX extraction, and Gunicorn.

```text
Flask==3.0.3
Flask-SQLAlchemy==3.1.1
Flask-Login==0.6.3
Flask-WTF==1.2.1
Werkzeug==3.0.4
SQLAlchemy==2.0.35
gunicorn==23.0.0
psycopg2-binary==2.9.9
scikit-learn==1.5.2
pandas==2.2.3
numpy==2.1.1
pdfplumber==0.11.4
PyPDF2==3.0.1
python-docx==1.1.2
email-validator==2.2.0
python-dotenv==1.0.1
reportlab==4.2.5
```

### `config.py`

Loads environment variables, generates/persists `SECRET_KEY`, configures 5 MB upload limit, allowed extensions (`pdf`, `docx`), and normalizes `DATABASE_URL` (`postgres://` -> `postgresql://`).

```python
import os
import secrets
from datetime import timedelta
from dotenv import load_dotenv

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))


def _get_or_create_secret_key() -> str:
    """Return SECRET_KEY from environment or persist a generated dev key locally."""
    env_key = os.environ.get("SECRET_KEY")
    if env_key:
        return env_key

    instance_dir = os.path.join(BASE_DIR, "instance")
    os.makedirs(instance_dir, exist_ok=True)
    key_file = os.path.join(instance_dir, ".secret_key")
    if os.path.exists(key_file):
        with open(key_file, "r", encoding="utf-8") as fh:
            key = fh.read().strip()
            if key:
                return key

    key = secrets.token_hex(32)
    with open(key_file, "w", encoding="utf-8") as fh:
        fh.write(key)
    return key


def _get_database_uri() -> str:
    """Return DATABASE_URL (normalizing postgres://) or fallback to local SQLite."""
    db_url = os.environ.get("DATABASE_URL", "").strip()
    if db_url.startswith("postgres://"):
        db_url = db_url.replace("postgres://", "postgresql://", 1)
    if db_url:
        return db_url
    return f"sqlite:///{os.path.join(BASE_DIR, 'instance', 'resume_recommender.db')}"


class Config:
    """Application configuration loaded from environment variables with safe defaults."""

    SECRET_KEY = _get_or_create_secret_key()
    SQLALCHEMY_DATABASE_URI = _get_database_uri()
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    UPLOAD_FOLDER = os.environ.get("UPLOAD_FOLDER", os.path.join(BASE_DIR, "uploads"))
    MAX_CONTENT_LENGTH = 5 * 1024 * 1024  # 5 MB upload limit
    ALLOWED_EXTENSIONS = {"pdf", "docx"}

    WTF_CSRF_ENABLED = True
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    PERMANENT_SESSION_LIFETIME = timedelta(hours=8)

    # Matching & recommendation settings
    TOP_KEYWORDS_COUNT = 15
    DEFAULT_RECOMMENDATION_LIMIT = 10
```

### `database.py`

Initializes the shared `SQLAlchemy` instance and creates database tables and upload directories on startup.

```python
import os
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


def init_db(app) -> None:
    """Initialize SQLAlchemy with the Flask app and create database tables."""
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    instance_dir = os.path.join(os.path.abspath(os.path.dirname(__file__)), "instance")
    os.makedirs(instance_dir, exist_ok=True)

    db.init_app(app)
    with app.app_context():
        import models  # noqa: F401
        db.create_all()
```

### `models.py`

Defines the 4 relational tables: `users`, `resumes`, `jobs`, and `recommendations`, including Werkzeug password hashing and JSON helpers.

```python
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
```

## 2. Validation Forms (`forms.py`)

### `forms.py`

Defines Flask-WTF forms (`RegistrationForm`, `LoginForm`, `ResumeUploadForm`, `JobForm`) with CSRF protection and server-side field validation.

```python
from flask_wtf import FlaskForm
from flask_wtf.file import FileAllowed, FileField, FileRequired
from wtforms import BooleanField, PasswordField, SelectField, StringField, SubmitField, TextAreaField
from wtforms.validators import DataRequired, Email, EqualTo, Length, Optional


class RegistrationForm(FlaskForm):
    full_name = StringField(
        "Full Name",
        validators=[
            DataRequired(message="Full name is required."),
            Length(min=2, max=120, message="Name must be between 2 and 120 characters."),
        ],
    )
    email = StringField(
        "Email Address",
        validators=[
            DataRequired(message="Email address is required."),
            Email(message="Please enter a valid email address."),
            Length(max=150),
        ],
    )
    password = PasswordField(
        "Password",
        validators=[
            DataRequired(message="Password is required."),
            Length(min=6, max=128, message="Password must be at least 6 characters long."),
        ],
    )
    confirm_password = PasswordField(
        "Confirm Password",
        validators=[
            DataRequired(message="Please confirm your password."),
            EqualTo("password", message="Passwords do not match."),
        ],
    )
    submit = SubmitField("Create Account")


class LoginForm(FlaskForm):
    email = StringField(
        "Email Address",
        validators=[
            DataRequired(message="Email address is required."),
            Email(message="Please enter a valid email address."),
        ],
    )
    password = PasswordField(
        "Password",
        validators=[DataRequired(message="Password is required.")],
    )
    remember = BooleanField("Keep me signed in")
    submit = SubmitField("Sign In")


class ResumeUploadForm(FlaskForm):
    resume_file = FileField(
        "Resume File (PDF or DOCX)",
        validators=[
            FileRequired(message="Please choose a resume file to upload."),
            FileAllowed(["pdf", "docx"], message="Only PDF and DOCX files are allowed."),
        ],
    )
    submit = SubmitField("Upload & Analyze Resume")


class JobForm(FlaskForm):
    title = StringField(
        "Job Title",
        validators=[DataRequired(message="Job title is required."), Length(min=2, max=150)],
    )
    company = StringField(
        "Company Name",
        validators=[DataRequired(message="Company name is required."), Length(min=2, max=150)],
    )
    location = StringField(
        "Location",
        validators=[DataRequired(message="Location is required."), Length(min=2, max=120)],
    )
    employment_type = SelectField(
        "Employment Type",
        choices=[
            ("Full-time", "Full-time"),
            ("Part-time", "Part-time"),
            ("Remote", "Remote"),
            ("Contract", "Contract"),
            ("Internship", "Internship"),
        ],
        validators=[DataRequired()],
    )
    experience_required = StringField(
        "Experience Required",
        validators=[DataRequired(message="Experience requirement is required."), Length(max=80)],
    )
    domain = SelectField(
        "Domain / Category",
        choices=[
            ("Python Development", "Python Development"),
            ("Java Development", "Java Development"),
            ("Web Development", "Web Development"),
            ("Data Analytics", "Data Analytics"),
            ("Data Science & AI", "Data Science & AI"),
            ("Database & SQL", "Database & SQL"),
            ("Software Testing & QA", "Software Testing & QA"),
            ("Cloud & DevOps", "Cloud & DevOps"),
            ("Data Engineering", "Data Engineering"),
            ("Software Engineering", "Software Engineering"),
            ("Cybersecurity", "Cybersecurity"),
        ],
        validators=[DataRequired()],
    )
    salary_range = StringField(
        "Salary / Compensation Range (Optional)",
        validators=[Optional(), Length(max=80)],
    )
    required_skills = StringField(
        "Required Skills (comma-separated)",
        validators=[
            DataRequired(message="Enter at least one required skill separated by commas."),
            Length(min=2, max=1000),
        ],
    )
    description = TextAreaField(
        "Job Description",
        validators=[
            DataRequired(message="Job description is required."),
            Length(min=20, message="Please provide a meaningful job description (at least 20 characters)."),
        ],
    )
    is_active = BooleanField("Active Job Posting", default=True)
    submit = SubmitField("Save Job")
```

## 3. NLP Preprocessing & Resume Parser

### `preprocessing.py`

Cleans text (stripping URLs/emails while preserving tokens like `C++`, `C#`, `.NET`), tokenizes without stopwords, matches ~90+ canonical technical skills, and ranks TF-IDF keywords.

```python
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

# Canonical skill catalog: maps canonical display name -> list of regex/alias patterns
SKILL_CATALOG: dict[str, list[str]] = {
    # Programming Languages
    "Python": [r"\bpython\b", r"\bpy\b"],
    "Java": [r"\bjava\b"],
    "JavaScript": [r"\bjavascript\b", r"\bjs\b"],
    "TypeScript": [r"\btypescript\b", r"\bts\b"],
    "C": [r"(?<![a-zA-Z0-9+#])c(?![a-zA-Z0-9+#])"],
    "C++": [r"\bc\+\+\b", r"(?<![a-zA-Z0-9])cpp(?![a-zA-Z0-9])"],
    "C#": [r"\bc#", r"\bcsharp\b"],
    "Go": [r"\bgolang\b", r"\bgo\s+language\b"],
    "PHP": [r"\bphp\b"],
    "Ruby": [r"\bruby\b"],
    "Kotlin": [r"\bkotlin\b"],
    "Swift": [r"\bswift\b"],
    "R": [r"\br\s+programming\b", r"\brstudio\b"],
    "Scala": [r"\bscala\b"],
    "Bash": [r"\bbash\b", r"\bshell\s+scripting\b"],
    # Web & Frameworks
    "HTML5": [r"\bhtml5?\b"],
    "CSS3": [r"\bcss3?\b"],
    "Bootstrap": [r"\bbootstrap\b"],
    "Tailwind CSS": [r"\btailwind\b", r"\btailwind\s+css\b"],
    "React": [r"\breact(?:\.js|js)?\b"],
    "Angular": [r"\bangular(?:\.js|js)?\b"],
    "Vue.js": [r"\bvue(?:\.js|js)?\b"],
    "Next.js": [r"\bnext(?:\.js|js)\b"],
    "Node.js": [r"\bnode(?:\.js|js)\b"],
    "Express.js": [r"\bexpress(?:\.js|js)?\b"],
    "Flask": [r"\bflask\b"],
    "Django": [r"\bdjango\b"],
    "FastAPI": [r"\bfastapi\b"],
    "Spring Boot": [r"\bspring\s+boot\b", r"\bspring\s+framework\b", r"\bspring\s+mvc\b"],
    "Hibernate": [r"\bhibernate\b", r"\bjpa\b"],
    ".NET": [r"\.net\b", r"\basp\.net\b", r"\bdotnet\b"],
    "REST API": [r"\brest\s*api(?:s)?\b", r"\brestful\b"],
    "GraphQL": [r"\bgraphql\b"],
    "Microservices": [r"\bmicroservices?\b"],
    # Databases & Data Storage
    "SQL": [r"\bsql\b", r"\bt-sql\b", r"\bpl/sql\b"],
    "MySQL": [r"\bmysql\b"],
    "PostgreSQL": [r"\bpostgresql\b", r"\bpostgres\b"],
    "SQLite": [r"\bsqlite\b"],
    "SQL Server": [r"\bsql\s+server\b", r"\bmssql\b"],
    "Oracle": [r"\boracle\s+db\b", r"\boracle\s+database\b", r"\boracle\b"],
    "MongoDB": [r"\bmongodb\b", r"\bmongo\b"],
    "Redis": [r"\bredis\b"],
    "Elasticsearch": [r"\belasticsearch\b"],
    # Data Science, AI & ML
    "Machine Learning": [r"\bmachine\s+learning\b"],
    "Deep Learning": [r"\bdeep\s+learning\b"],
    "NLP": [r"\bnlp\b", r"\bnatural\s+language\s+processing\b"],
    "Computer Vision": [r"\bcomputer\s+vision\b", r"\bopencv\b"],
    "Scikit-learn": [r"\bscikit-learn\b", r"\bsklearn\b"],
    "TensorFlow": [r"\btensorflow\b"],
    "PyTorch": [r"\bpytorch\b"],
    "Keras": [r"\bkeras\b"],
    "Pandas": [r"\bpandas\b"],
    "NumPy": [r"\bnumpy\b"],
    "SciPy": [r"\bscipy\b"],
    "Matplotlib": [r"\bmatplotlib\b"],
    "Seaborn": [r"\bseaborn\b"],
    "Power BI": [r"\bpower\s*bi\b"],
    "Tableau": [r"\btableau\b"],
    "Excel": [r"\bexcel\b", r"\bms\s+excel\b"],
    "Data Analysis": [r"\bdata\s+analysis\b", r"\bdata\s+analytics\b"],
    "Data Visualization": [r"\bdata\s+visualization\b"],
    "Statistics": [r"\bstatistics\b", r"\bstatistical\s+analysis\b"],
    "Apache Spark": [r"\bapache\s+spark\b", r"\bpyspark\b", r"\bspark\b"],
    "Hadoop": [r"\bhadoop\b"],
    "ETL": [r"\betl\b"],
    "Data Warehousing": [r"\bdata\s+warehous(?:e|ing)\b"],
    # Cloud, DevOps & Infrastructure
    "AWS": [r"\baws\b", r"\bamazon\s+web\s+services\b"],
    "Azure": [r"\bazure\b", r"\bmicrosoft\s+azure\b"],
    "Google Cloud": [r"\bgcp\b", r"\bgoogle\s+cloud\b"],
    "Docker": [r"\bdocker\b"],
    "Kubernetes": [r"\bkubernetes\b", r"\bk8s\b"],
    "CI/CD": [r"\bci/cd\b", r"\bci\s+cd\b", r"\bjenkins\b", r"\bgithub\s+actions\b"],
    "Terraform": [r"\bterraform\b"],
    "Linux": [r"\blinux\b", r"\bubuntu\b"],
    "Git": [r"\bgit\b", r"\bgithub\b", r"\bgitlab\b"],
    # Testing & QA
    "Selenium": [r"\bselenium\b"],
    "Pytest": [r"\bpytest\b"],
    "JUnit": [r"\bjunit\b"],
    "TestNG": [r"\btestng\b"],
    "Postman": [r"\bpostman\b"],
    "Manual Testing": [r"\bmanual\s+testing\b"],
    "Automation Testing": [r"\bautomation\s+testing\b", r"\btest\s+automation\b"],
    "Playwright": [r"\bplaywright\b"],
    "Cypress": [r"\bcypress\b"],
    "JIRA": [r"\bjira\b"],
    # Engineering & Methodologies
    "Agile": [r"\bagile\b"],
    "Scrum": [r"\bscrum\b"],
    "Object-Oriented Programming": [r"\boop\b", r"\bobject[- ]oriented\b"],
    "Data Structures": [r"\bdata\s+structures\b", r"\bdsa\b"],
    "Algorithms": [r"\balgorithms\b"],
    "UI/UX Design": [r"\bui/ux\b", r"\bfigma\b"],
    "Cybersecurity": [r"\bcybersecurity\b", r"\binformation\s+security\b", r"\bowasp\b"],
}

# Precompile patterns for fast extraction
COMPILED_SKILL_PATTERNS: dict[str, list[re.Pattern]] = {
    skill: [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
    for skill, patterns in SKILL_CATALOG.items()
}

# Reference corpus used so TF-IDF keyword extraction on a single resume has meaningful IDF scores
REFERENCE_CORPUS: list[str] = [
    "python developer flask django fastapi sql postgresql rest api docker git machine learning",
    "java developer spring boot hibernate microservices mysql rest api maven junit agile",
    "web developer html5 css3 javascript bootstrap react node express mongodb responsive design",
    "data analyst sql python pandas numpy excel power bi tableau statistics data visualization etl",
    "data scientist machine learning deep learning nlp scikit-learn tensorflow pytorch pandas statistics",
    "software tester qa automation selenium pytest junit postman jira manual testing regression",
    "devops cloud engineer aws azure docker kubernetes ci cd terraform linux bash monitoring",
    "sql developer database administrator postgresql mysql sql server oracle t-sql pl/sql etl indexing",
]

EXTRA_STOPWORDS = {
    "resume", "curriculum", "vitae", "cv", "page", "email", "phone", "mobile",
    "address", "linkedin", "github", "objective", "summary", "profile",
    "references", "available", "upon", "request", "present", "current",
}
STOPWORDS = set(ENGLISH_STOP_WORDS).union(EXTRA_STOPWORDS)


def clean_text(text: str) -> str:
    """Normalize and clean text while preserving relevant technical tokens."""
    if not text:
        return ""

    text = text.lower()
    # Remove URLs and email addresses so personal identifiers do not skew NLP matching
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", " ", text)

    # Preserve common tech symbols by mapping them to safe tokens
    text = text.replace("c++", " cpp ")
    text = text.replace("c#", " csharp ")
    text = text.replace(".net", " dotnet ")
    text = text.replace("node.js", " nodejs ")
    text = text.replace("react.js", " reactjs ")
    text = text.replace("vue.js", " vuejs ")
    text = text.replace("next.js", " nextjs ")
    text = text.replace("ci/cd", " cicd ")

    # Remove non-alphanumeric characters (keeping spaces and hyphens inside words)
    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    """Clean, tokenize, and filter stopwords from input text."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    tokens = []
    for token in cleaned.split():
        token = token.strip("-")
        if len(token) < 2 and token not in {"c", "r"}:
            continue
        if token in STOPWORDS or token.isdigit():
            continue
        tokens.append(token)
    return tokens


def preprocess_for_matching(text: str) -> str:
    """Return normalized space-joined tokens suitable for TF-IDF vectorization."""
    return " ".join(tokenize(text))


def extract_skills(text: str) -> list[str]:
    """Identify canonical technical and domain skills present in text."""
    if not text:
        return []
    found: list[str] = []
    for canonical_name, patterns in COMPILED_SKILL_PATTERNS.items():
        if any(pattern.search(text) for pattern in patterns):
            found.append(canonical_name)
    return sorted(found, key=str.lower)


def canonicalize_skill_name(skill_str: str) -> str:
    """Map a free-text skill name to its canonical catalog name if matched."""
    cleaned = skill_str.strip()
    if not cleaned:
        return ""
    for canonical_name, patterns in COMPILED_SKILL_PATTERNS.items():
        if canonical_name.lower() == cleaned.lower():
            return canonical_name
        if any(pattern.search(cleaned) for pattern in patterns):
            return canonical_name
    return cleaned


def extract_top_keywords(
    text: str,
    corpus: list[str] | None = None,
    top_n: int = 15,
) -> list[dict[str, float | str]]:
    """Use TF-IDF to rank the most representative keywords in a resume."""
    processed_target = preprocess_for_matching(text)
    if not processed_target:
        return []

    reference_docs = [preprocess_for_matching(doc) for doc in (corpus or REFERENCE_CORPUS)]
    reference_docs = [doc for doc in reference_docs if doc]
    documents = [processed_target] + reference_docs

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=500,
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(documents)
    feature_names = vectorizer.get_feature_names_out()
    target_vector = tfidf_matrix[0].toarray().flatten()

    scored_indices = target_vector.argsort()[::-1]
    keywords: list[dict[str, float | str]] = []
    for idx in scored_indices:
        score = float(target_vector[idx])
        if score <= 0:
            break
        term = str(feature_names[idx])
        keywords.append({"term": term, "score": round(score, 4)})
        if len(keywords) >= top_n:
            break
    return keywords
```

### `resume_parser.py`

Extracts text from PDF (`pdfplumber` + `PyPDF2` fallback) and DOCX (`python-docx` paragraphs and tables), parses contact info, education, experience, projects, certifications, missing sections, and completeness score.

```python
import os
import re
from typing import Any

import pdfplumber
from PyPDF2 import PdfReader
from docx import Document

from preprocessing import extract_skills, extract_top_keywords, preprocess_for_matching

SECTION_HEADERS = {
    "education": [
        "education", "academic background", "academic qualifications",
        "qualifications", "educational background",
    ],
    "experience": [
        "experience", "work experience", "professional experience",
        "employment history", "work history", "career history", "internships",
    ],
    "skills": [
        "skills", "technical skills", "core competencies", "technologies",
        "key skills", "skill set",
    ],
    "certifications": [
        "certifications", "certificates", "licenses", "certifications & courses",
        "courses & certifications", "training",
    ],
    "projects": [
        "projects", "key projects", "academic projects", "personal projects",
        "selected projects",
    ],
    "summary": [
        "summary", "professional summary", "profile", "objective", "career objective",
        "about me",
    ],
}

DEGREE_PATTERN = re.compile(
    r"\b(b\.?tech|b\.?e\.?|b\.?sc|b\.?c\.?a|b\.?a\.?|m\.?tech|m\.?e\.?|m\.?sc|m\.?c\.?a|m\.?b\.?a|"
    r"ph\.?d|bachelor(?:'s)?|master(?:'s)?|diploma|associate\s+degree|university|institute\s+of\s+technology)\b",
    re.IGNORECASE,
)

CERT_PATTERN = re.compile(
    r"\b(certified|certification|aws\s+certified|azure\s+(?:fundamentals|administrator|developer)|"
    r"google\s+cloud|oracle\s+certified|pmp|scrum\s+master|comptia|cisco|ccna|coursera|udemy|nptel)\b",
    re.IGNORECASE,
)

EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERN = re.compile(
    r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3,5}[\s.-]?\d{4,6}\b"
)


def extract_text_from_pdf(filepath: str) -> str:
    """Extract text from PDF using pdfplumber with PyPDF2 fallback."""
    pages_text: list[str] = []
    try:
        with pdfplumber.open(filepath) as pdf:
            for page in pdf.pages:
                text = page.extract_text() or ""
                if text.strip():
                    pages_text.append(text)
    except Exception:
        pages_text = []

    if not "\n".join(pages_text).strip():
        try:
            reader = PdfReader(filepath)
            for page in reader.pages:
                text = page.extract_text() or ""
                if text.strip():
                    pages_text.append(text)
        except Exception as exc:
            raise ValueError(f"Could not read PDF file: {exc}") from exc

    return "\n".join(pages_text).strip()


def extract_text_from_docx(filepath: str) -> str:
    """Extract text from DOCX paragraphs and tables."""
    try:
        doc = Document(filepath)
    except Exception as exc:
        raise ValueError(f"Could not read DOCX file: {exc}") from exc

    parts: list[str] = []
    for paragraph in doc.paragraphs:
        if paragraph.text.strip():
            parts.append(paragraph.text.strip())

    for table in doc.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                parts.append(" | ".join(dict.fromkeys(row_cells)))

    return "\n".join(parts).strip()


def extract_text_from_file(filepath: str) -> str:
    """Dispatch text extraction based on file extension."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(filepath)
    if ext == ".docx":
        return extract_text_from_docx(filepath)
    raise ValueError("Unsupported file type. Only PDF and DOCX files are allowed.")


def _identify_header(line: str) -> str | None:
    """Determine if a short line corresponds to a known resume section header."""
    cleaned = re.sub(r"[:\-|•*]+$", "", line.strip()).strip().lower()
    if not cleaned or len(cleaned.split()) > 5:
        return None
    for section, aliases in SECTION_HEADERS.items():
        if cleaned in aliases:
            return section
    return None


def _split_into_sections(raw_text: str) -> dict[str, list[str]]:
    """Group resume lines under recognized section headers."""
    sections: dict[str, list[str]] = {key: [] for key in SECTION_HEADERS}
    sections["header"] = []

    current_section = "header"
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        detected = _identify_header(line)
        if detected:
            current_section = detected
            continue
        sections[current_section].append(line)

    return sections


def _extract_candidate_name(raw_text: str, email: str | None) -> str | None:
    """Heuristically identify candidate name from the top lines of the resume."""
    ignored_terms = {
        "resume", "curriculum vitae", "cv", "profile", "summary", "contact",
        "email", "phone", "mobile", "address", "linkedin", "github", "portfolio",
    }
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()][:8]
    for line in lines:
        if EMAIL_PATTERN.search(line) or "http" in line.lower() or "www." in line.lower():
            continue
        if any(char.isdigit() for char in line):
            continue
        cleaned = re.sub(r"[^A-Za-z\s.'-]", " ", line).strip()
        words = [w for w in cleaned.split() if len(w) > 1]
        if 1 < len(words) <= 4 and cleaned.lower() not in ignored_terms:
            return " ".join(w.capitalize() if w.isupper() else w for w in words)

    if email:
        local_part = email.split("@")[0]
        parts = [p for p in re.split(r"[._-]+", local_part) if p.isalpha() and len(p) > 1]
        if parts:
            return " ".join(p.capitalize() for p in parts[:3])
    return None


def _extract_email(raw_text: str) -> str | None:
    match = EMAIL_PATTERN.search(raw_text)
    return match.group(0) if match else None


def _extract_phone(raw_text: str) -> str | None:
    for match in PHONE_PATTERN.finditer(raw_text):
        candidate = match.group(0).strip()
        digits = re.sub(r"\D", "", candidate)
        # Filter out year ranges like 2020-2024 or short numbers
        if 10 <= len(digits) <= 15:
            return candidate
    return None


def _extract_education(sections: dict[str, list[str]], raw_text: str) -> list[str]:
    items = [line for line in sections.get("education", []) if len(line) > 3]
    if items:
        return items[:8]

    fallback: list[str] = []
    for line in raw_text.splitlines():
        clean_line = line.strip()
        if clean_line and DEGREE_PATTERN.search(clean_line):
            if clean_line not in fallback:
                fallback.append(clean_line)
    return fallback[:6]


def _extract_experience(sections: dict[str, list[str]], raw_text: str) -> list[str]:
    items = [line for line in sections.get("experience", []) if len(line) > 4]
    if items:
        return items[:12]

    role_pattern = re.compile(
        r"\b(intern|developer|engineer|analyst|tester|scientist|consultant|architect|manager)\b",
        re.IGNORECASE,
    )
    fallback: list[str] = []
    for line in raw_text.splitlines():
        clean_line = line.strip()
        if (
            clean_line
            and role_pattern.search(clean_line)
            and re.search(r"\b(19|20)\d{2}\b|\byears?\b|\bmonths?\b", clean_line, re.IGNORECASE)
        ):
            if clean_line not in fallback:
                fallback.append(clean_line)
    return fallback[:8]


def _extract_certifications(sections: dict[str, list[str]], raw_text: str) -> list[str]:
    items = [line for line in sections.get("certifications", []) if len(line) > 3]
    if items:
        return items[:8]

    fallback: list[str] = []
    for line in raw_text.splitlines():
        clean_line = line.strip()
        if clean_line and CERT_PATTERN.search(clean_line):
            if clean_line not in fallback:
                fallback.append(clean_line)
    return fallback[:6]


def _extract_projects(sections: dict[str, list[str]]) -> list[str]:
    items = [line for line in sections.get("projects", []) if len(line) > 4]
    return items[:10]


def parse_and_analyze_resume(filepath: str, corpus: list[str] | None = None) -> dict[str, Any]:
    """Parse a PDF/DOCX resume, extract structured entities, and run NLP analysis."""
    raw_text = extract_text_from_file(filepath)
    if not raw_text or len(raw_text.strip()) < 20:
        raise ValueError(
            "Unable to extract meaningful text from the uploaded file. "
            "Please ensure the PDF or DOCX is text-based (not a scanned image)."
        )

    cleaned_text = preprocess_for_matching(raw_text)
    sections = _split_into_sections(raw_text)

    candidate_email = _extract_email(raw_text)
    candidate_phone = _extract_phone(raw_text)
    candidate_name = _extract_candidate_name(raw_text, candidate_email)

    education = _extract_education(sections, raw_text)
    experience = _extract_experience(sections, raw_text)
    certifications = _extract_certifications(sections, raw_text)
    projects = _extract_projects(sections)
    skills = extract_skills(raw_text)
    top_keywords = extract_top_keywords(raw_text, corpus=corpus, top_n=15)

    missing_sections: list[str] = []
    checks = [
        ("Candidate Name", bool(candidate_name), 10),
        ("Contact Email", bool(candidate_email), 10),
        ("Phone Number", bool(candidate_phone), 10),
        ("Technical Skills", len(skills) > 0, 25),
        ("Education", len(education) > 0, 15),
        ("Work Experience", len(experience) > 0, 15),
        ("Projects", len(projects) > 0, 10),
        ("Certifications", len(certifications) > 0, 5),
    ]

    completeness_score = 0.0
    for label, present, weight in checks:
        if present:
            completeness_score += weight
        else:
            missing_sections.append(label)

    word_count = len(raw_text.split())
    return {
        "raw_text": raw_text,
        "cleaned_text": cleaned_text,
        "candidate_name": candidate_name,
        "candidate_email": candidate_email,
        "candidate_phone": candidate_phone,
        "education": education,
        "skills": skills,
        "experience": experience,
        "certifications": certifications,
        "projects": projects,
        "missing_sections": missing_sections,
        "top_keywords": top_keywords,
        "word_count": word_count,
        "completeness_score": round(completeness_score, 1),
    }
```

## 4. AI Matching Engine & Recommender

### `matching_engine.py`

Vectorizes resume and active job descriptions using `TfidfVectorizer(ngram_range=(1, 2))`, computes `cosine_similarity`, measures canonical skill overlap, and computes `0.5 * TF-IDF + 0.5 * Skill Overlap` while excluding protected personal attributes.

```python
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
```

### `recommender.py`

Persists ranked `Recommendation` rows in the database, supports domain/type/score/search filtering, and refreshes scores when jobs change.

```python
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
```

## 5. Sample Job Seeder & Admin CLI

### `create_sample_data.py`

Contains 22 realistic sample job records across software, data, SQL, QA, cloud, and security domains, plus CLI helpers to seed jobs and create admin accounts.

```python
import argparse
import getpass
import os

from database import db
from models import Job, User

SAMPLE_JOBS = [
    {
        "title": "Python Backend Developer",
        "company": "CloudScale Technologies",
        "location": "Bengaluru, India",
        "employment_type": "Full-time",
        "experience_required": "1-3 Years",
        "domain": "Python Development",
        "salary_range": "$70,000 - $95,000",
        "required_skills": "Python, Flask, Django, SQL, PostgreSQL, REST API, Docker, Git",
        "description": (
            "Design and build scalable backend web services and RESTful APIs using Python, Flask, "
            "and Django. Optimize PostgreSQL queries, containerize services with Docker, write unit "
            "tests with Pytest, and collaborate in an Agile engineering team."
        ),
    },
    {
        "title": "Junior Python Developer",
        "company": "BrightPath Software",
        "location": "Hyderabad, India",
        "employment_type": "Full-time",
        "experience_required": "0-2 Years",
        "domain": "Python Development",
        "salary_range": "$55,000 - $72,000",
        "required_skills": "Python, Flask, SQLite, HTML5, CSS3, REST API, Git, Pytest",
        "description": (
            "Build internal automation tools, web endpoints in Flask, and data processing scripts in "
            "Python. Work with relational databases, write clean modular code, and maintain unit tests."
        ),
    },
    {
        "title": "Java Software Engineer",
        "company": "FinEdge Systems",
        "location": "Pune, India",
        "employment_type": "Full-time",
        "experience_required": "2-4 Years",
        "domain": "Java Development",
        "salary_range": "$80,000 - $110,000",
        "required_skills": "Java, Spring Boot, Hibernate, MySQL, REST API, Microservices, JUnit, Git",
        "description": (
            "Develop enterprise banking microservices using Java and Spring Boot. Implement JPA/Hibernate "
            "persistence layers with MySQL, write JUnit test suites, and support CI/CD deployments."
        ),
    },
    {
        "title": "Senior Java Spring Boot Developer",
        "company": "NexaCore Enterprise",
        "location": "Chennai, India",
        "employment_type": "Full-time",
        "experience_required": "4-7 Years",
        "domain": "Java Development",
        "salary_range": "$105,000 - $135,000",
        "required_skills": "Java, Spring Boot, Microservices, PostgreSQL, Docker, Kubernetes, CI/CD, Agile",
        "description": (
            "Architect distributed Java microservices on Kubernetes. Lead code reviews, mentor junior "
            "engineers, tune PostgreSQL performance, and enforce clean object-oriented design patterns."
        ),
    },
    {
        "title": "Frontend Web Developer",
        "company": "PixelCraft Digital",
        "location": "Remote",
        "employment_type": "Remote",
        "experience_required": "1-3 Years",
        "domain": "Web Development",
        "salary_range": "$65,000 - $88,000",
        "required_skills": "HTML5, CSS3, JavaScript, Bootstrap, React, TypeScript, REST API, Git",
        "description": (
            "Build responsive, accessible web interfaces with HTML5, CSS3, Bootstrap, and React. "
            "Integrate frontend components with backend REST APIs and optimize page load performance."
        ),
    },
    {
        "title": "Full Stack Web Developer",
        "company": "LaunchPad Labs",
        "location": "Austin, TX (Hybrid)",
        "employment_type": "Full-time",
        "experience_required": "2-5 Years",
        "domain": "Web Development",
        "salary_range": "$90,000 - $120,000",
        "required_skills": "JavaScript, TypeScript, React, Node.js, Express.js, MongoDB, PostgreSQL, Docker",
        "description": (
            "Own end-to-end feature delivery across React frontends and Node.js/Express backends. "
            "Model data in MongoDB and PostgreSQL, build secure authentication, and deploy via Docker."
        ),
    },
    {
        "title": "Python & React Full Stack Engineer",
        "company": "VeloCity AI",
        "location": "San Francisco, CA",
        "employment_type": "Full-time",
        "experience_required": "2-4 Years",
        "domain": "Web Development",
        "salary_range": "$105,000 - $138,000",
        "required_skills": "Python, FastAPI, Flask, React, JavaScript, PostgreSQL, Docker, Git",
        "description": (
            "Create modern web applications combining FastAPI/Flask APIs with interactive React UIs. "
            "Collaborate closely with product designers and machine learning engineers."
        ),
    },
    {
        "title": "Data Analyst",
        "company": "InsightMetrics Corp",
        "location": "Chicago, IL",
        "employment_type": "Full-time",
        "experience_required": "1-3 Years",
        "domain": "Data Analytics",
        "salary_range": "$68,000 - $90,000",
        "required_skills": "SQL, Python, Pandas, Excel, Power BI, Tableau, Data Analysis, Statistics",
        "description": (
            "Analyze business KPIs, clean large datasets with SQL and Pandas, and build executive "
            "dashboards in Power BI and Tableau. Translate statistical insights into actionable business plans."
        ),
    },
    {
        "title": "Business Intelligence & Data Analyst",
        "company": "RetailPulse Analytics",
        "location": "Mumbai, India",
        "employment_type": "Full-time",
        "experience_required": "2-4 Years",
        "domain": "Data Analytics",
        "salary_range": "$65,000 - $85,000",
        "required_skills": "SQL, Power BI, Excel, Data Visualization, ETL, PostgreSQL, Python, Statistics",
        "description": (
            "Design interactive Power BI reports, maintain ETL pipelines, and partner with retail "
            "operations teams to track inventory, customer retention, and revenue forecasting."
        ),
    },
    {
        "title": "Data Scientist",
        "company": "DeepVision Analytics",
        "location": "Bengaluru, India",
        "employment_type": "Full-time",
        "experience_required": "2-5 Years",
        "domain": "Data Science & AI",
        "salary_range": "$100,000 - $140,000",
        "required_skills": "Python, Machine Learning, Scikit-learn, Pandas, NumPy, NLP, TensorFlow, SQL",
        "description": (
            "Build predictive models, NLP text classification systems, and recommendation engines using "
            "Python, Scikit-learn, Pandas, and TensorFlow. Run A/B experiments and deploy ML models."
        ),
    },
    {
        "title": "NLP & Machine Learning Engineer",
        "company": "LexiMind AI",
        "location": "Remote",
        "employment_type": "Remote",
        "experience_required": "2-4 Years",
        "domain": "Data Science & AI",
        "salary_range": "$110,000 - $145,000",
        "required_skills": "Python, NLP, Machine Learning, Deep Learning, PyTorch, Scikit-learn, FastAPI, Docker",
        "description": (
            "Develop document parsing, semantic similarity, and information extraction pipelines using "
            "NLP, Scikit-learn, and PyTorch. Serve production inference models via FastAPI microservices."
        ),
    },
    {
        "title": "SQL Database Developer",
        "company": "CoreData Banking",
        "location": "Dallas, TX",
        "employment_type": "Full-time",
        "experience_required": "2-5 Years",
        "domain": "Database & SQL",
        "salary_range": "$82,000 - $108,000",
        "required_skills": "SQL, SQL Server, PostgreSQL, Oracle, ETL, Data Warehousing, Python, Git",
        "description": (
            "Write complex stored procedures, optimize execution plans, design normalized schemas, "
            "and manage ETL workflows across SQL Server and PostgreSQL data warehouses."
        ),
    },
    {
        "title": "Database Administrator (PostgreSQL & MySQL)",
        "company": "ReliableHost Cloud",
        "location": "Noida, India",
        "employment_type": "Full-time",
        "experience_required": "3-6 Years",
        "domain": "Database & SQL",
        "salary_range": "$85,000 - $112,000",
        "required_skills": "SQL, PostgreSQL, MySQL, Linux, Bash, AWS, Data Warehousing, Git",
        "description": (
            "Administer high-availability PostgreSQL and MySQL clusters on Linux. Implement automated "
            "backups, replication monitoring, index tuning, and disaster recovery drills."
        ),
    },
    {
        "title": "Software Quality Assurance (QA) Tester",
        "company": "QualityFirst Software",
        "location": "Pune, India",
        "employment_type": "Full-time",
        "experience_required": "1-3 Years",
        "domain": "Software Testing & QA",
        "salary_range": "$55,000 - $75,000",
        "required_skills": "Manual Testing, Automation Testing, Selenium, Postman, JIRA, SQL, Agile",
        "description": (
            "Create comprehensive test plans, execute manual regression testing, validate REST APIs "
            "with Postman, track defects in JIRA, and build Selenium WebDriver test scripts."
        ),
    },
    {
        "title": "SDET / Automation Test Engineer",
        "company": "SwiftPay Tech",
        "location": "Seattle, WA",
        "employment_type": "Full-time",
        "experience_required": "2-5 Years",
        "domain": "Software Testing & QA",
        "salary_range": "$92,000 - $122,000",
        "required_skills": "Python, Java, Selenium, Pytest, Playwright, CI/CD, Postman, Git",
        "description": (
            "Architect automated end-to-end UI and API test frameworks using Selenium, Playwright, "
            "and Pytest. Integrate test suites into CI/CD pipelines for continuous quality gates."
        ),
    },
    {
        "title": "DevOps & Cloud Engineer",
        "company": "NimbusOps Inc.",
        "location": "Remote",
        "employment_type": "Remote",
        "experience_required": "2-5 Years",
        "domain": "Cloud & DevOps",
        "salary_range": "$100,000 - $132,000",
        "required_skills": "AWS, Docker, Kubernetes, Terraform, CI/CD, Linux, Bash, Python",
        "description": (
            "Automate cloud infrastructure provisioning with Terraform on AWS. Manage Kubernetes "
            "clusters, harden Linux servers, and streamline CI/CD pipelines."
        ),
    },
    {
        "title": "Azure Cloud Engineer",
        "company": "EnterpriseGrid Solutions",
        "location": "Toronto, Canada",
        "employment_type": "Full-time",
        "experience_required": "2-4 Years",
        "domain": "Cloud & DevOps",
        "salary_range": "$95,000 - $120,000",
        "required_skills": "Azure, Docker, Kubernetes, Terraform, CI/CD, .NET, SQL Server, Git",
        "description": (
            "Deploy and monitor cloud-native workloads on Microsoft Azure. Build infrastructure as code "
            "with Terraform and configure automated release pipelines."
        ),
    },
    {
        "title": "Data Engineer (Spark & ETL)",
        "company": "StreamLine Data",
        "location": "New York, NY",
        "employment_type": "Full-time",
        "experience_required": "2-5 Years",
        "domain": "Data Engineering",
        "salary_range": "$108,000 - $140,000",
        "required_skills": "Python, SQL, Apache Spark, ETL, AWS, PostgreSQL, Data Warehousing, Docker",
        "description": (
            "Build distributed batch and streaming ETL pipelines using Python and Apache Spark. "
            "Load curated datasets into cloud data warehouses and ensure data quality."
        ),
    },
    {
        "title": ".NET Backend Developer",
        "company": "ApexHealth Systems",
        "location": "Boston, MA",
        "employment_type": "Full-time",
        "experience_required": "2-4 Years",
        "domain": "Software Engineering",
        "salary_range": "$88,000 - $115,000",
        "required_skills": "C#, .NET, SQL Server, REST API, Azure, Git, Agile, Unit Testing",
        "description": (
            "Build healthcare APIs using C# and ASP.NET Core backed by SQL Server. Follow HIPAA-compliant "
            "security practices and collaborate in Scrum sprints."
        ),
    },
    {
        "title": "UI/UX & Frontend Engineer",
        "company": "DesignFlow Studio",
        "location": "Remote",
        "employment_type": "Contract",
        "experience_required": "1-4 Years",
        "domain": "Web Development",
        "salary_range": "$60 - $85 / hr",
        "required_skills": "HTML5, CSS3, JavaScript, Tailwind CSS, React, UI/UX Design, Bootstrap, Git",
        "description": (
            "Translate Figma wireframes into responsive, pixel-accurate React and Tailwind CSS interfaces. "
            "Conduct usability reviews and build reusable design system components."
        ),
    },
    {
        "title": "Cybersecurity Analyst",
        "company": "ShieldNet Security",
        "location": "Washington, DC",
        "employment_type": "Full-time",
        "experience_required": "2-4 Years",
        "domain": "Cybersecurity",
        "salary_range": "$92,000 - $120,000",
        "required_skills": "Cybersecurity, Linux, Python, Bash, AWS, SQL, Git",
        "description": (
            "Monitor security alerts, perform vulnerability assessments, review OWASP web application "
            "risks, and write Python/Bash automation scripts for incident response."
        ),
    },
    {
        "title": "Software Engineering Intern (Python & Web)",
        "company": "NextGen Academy Tech",
        "location": "Bengaluru, India",
        "employment_type": "Internship",
        "experience_required": "0-1 Years",
        "domain": "Python Development",
        "salary_range": "$25,000 - $35,000",
        "required_skills": "Python, HTML5, CSS3, JavaScript, SQL, Git, Flask",
        "description": (
            "Work alongside senior mentors to build web modules in Flask, write SQL queries, and learn "
            "software testing, version control with Git, and Agile workflows."
        ),
    },
]


def seed_jobs() -> int:
    """Insert sample jobs if they do not already exist (matched by title + company)."""
    added = 0
    for item in SAMPLE_JOBS:
        exists = Job.query.filter_by(title=item["title"], company=item["company"]).first()
        if not exists:
            job = Job(**item)
            db.session.add(job)
            added += 1
    db.session.commit()
    return added


def ensure_default_admin_from_env() -> bool:
    """Create an admin user only if explicitly configured via environment variables."""
    admin_email = os.environ.get("ADMIN_EMAIL")
    admin_password = os.environ.get("ADMIN_PASSWORD")
    admin_name = os.environ.get("ADMIN_NAME", "Platform Administrator")
    if not admin_email or not admin_password:
        return False

    existing = User.query.filter_by(email=admin_email.strip().lower()).first()
    if existing:
        return False

    admin = User(
        full_name=admin_name,
        email=admin_email.strip().lower(),
        role="admin",
    )
    admin.set_password(admin_password)
    db.session.add(admin)
    db.session.commit()
    return True


def create_admin_interactive(email: str, full_name: str, password: str) -> User:
    """Create or promote an admin user safely."""
    normalized_email = email.strip().lower()
    user = User.query.filter_by(email=normalized_email).first()
    if user:
        user.role = "admin"
        user.full_name = full_name.strip() or user.full_name
        user.set_password(password)
    else:
        user = User(full_name=full_name.strip(), email=normalized_email, role="admin")
        user.set_password(password)
        db.session.add(user)
    db.session.commit()
    return user


def main() -> None:
    from app import create_app

    parser = argparse.ArgumentParser(description="Seed sample jobs and/or create an admin user.")
    parser.add_argument("--seed-jobs", action="store_true", help="Insert sample jobs into SQLite.")
    parser.add_argument("--create-admin", action="store_true", help="Create an admin account.")
    parser.add_argument("--email", help="Admin email address.")
    parser.add_argument("--name", default="Platform Administrator", help="Admin full name.")
    parser.add_argument("--password", help="Admin password (or prompt securely if omitted).")
    args = parser.parse_args()

    app = create_app(auto_seed=False)
    with app.app_context():
        if args.seed_jobs or not args.create_admin:
            inserted = seed_jobs()
            print(f"Sample jobs check complete. Added {inserted} new job(s). Total jobs: {Job.query.count()}.")

        if args.create_admin:
            email = args.email or input("Admin email: ").strip()
            password = args.password or getpass.getpass("Admin password: ")
            if not email or len(password) < 6:
                raise SystemExit("Error: Valid email and password (min 6 chars) are required.")
            user = create_admin_interactive(email=email, full_name=args.name, password=password)
            print(f"Admin account ready for {user.email} (role={user.role}).")


if __name__ == "__main__":
    main()
```

## 6. Main Flask Application (`app.py`)

### `app.py`

Application factory, authentication (`/register`, `/login`, `/logout`), candidate workflows (`/dashboard`, `/upload-resume`, `/resume-analysis`, `/recommendations`, `/jobs/<id>`), admin RBAC routes (`/admin/dashboard`, `/admin/jobs`), and error handlers.

```python
import json
import os
import uuid
from functools import wraps
from urllib.parse import urljoin, urlparse

from flask import (
    Flask,
    abort,
    flash,
    redirect,
    render_template,
    request,
    url_for,
)
from flask_login import (
    LoginManager,
    current_user,
    login_required,
    login_user,
    logout_user,
)
from flask_wtf.csrf import CSRFProtect
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.utils import secure_filename

from config import Config
from create_sample_data import ensure_default_admin_from_env, seed_jobs
from database import db, init_db
from forms import JobForm, LoginForm, RegistrationForm, ResumeUploadForm
from models import Job, Recommendation, Resume, User
from recommender import (
    generate_recommendations_for_resume,
    get_filtered_recommendations,
    refresh_all_resume_recommendations,
)
from resume_parser import parse_and_analyze_resume


def _is_safe_url(target: str) -> bool:
    ref_url = urlparse(request.host_url)
    test_url = urlparse(urljoin(request.host_url, target))
    return test_url.scheme in ("http", "https") and ref_url.netloc == test_url.netloc


def _allowed_file(filename: str, allowed_extensions: set[str]) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_extensions


def admin_required(view_func):
    """Restrict access to authenticated users with the admin role."""

    @wraps(view_func)
    @login_required
    def wrapped_view(*args, **kwargs):
        if not current_user.is_admin:
            flash("Administrator access is required for this page.", "danger")
            abort(403)
        return view_func(*args, **kwargs)

    return wrapped_view


def create_app(config_class=Config, auto_seed: bool = True) -> Flask:
    app = Flask(__name__)
    app.config.from_object(config_class)
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)

    CSRFProtect(app)
    init_db(app)

    login_manager = LoginManager()
    login_manager.login_view = "login"
    login_manager.login_message = "Please sign in to access your dashboard."
    login_manager.login_message_category = "info"
    login_manager.init_app(app)

    @login_manager.user_loader
    def load_user(user_id: str):
        try:
            return db.session.get(User, int(user_id))
        except (TypeError, ValueError):
            return None

    if auto_seed:
        with app.app_context():
            if Job.query.count() == 0:
                seed_jobs()
            ensure_default_admin_from_env()

    if not os.path.isdir(app.template_folder):
        app.logger.error("Template folder not found at: %s", app.template_folder)

    # ------------------------------------------------------------------
    # Public & Health Routes
    # ------------------------------------------------------------------
    @app.route("/health")
    def health():
        return {"status": "ok"}, 200

    @app.route("/favicon.ico")
    def favicon():
        return "", 204

    @app.route("/")
    def index():
        total_jobs = Job.query.filter_by(is_active=True).count()
        domains = (
            db.session.query(Job.domain)
            .filter(Job.is_active.is_(True))
            .distinct()
            .order_by(Job.domain)
            .all()
        )
        sample_jobs = (
            Job.query.filter_by(is_active=True)
            .order_by(Job.created_at.desc())
            .limit(6)
            .all()
        )
        return render_template(
            "index.html",
            total_jobs=total_jobs,
            domains=[d[0] for d in domains],
            sample_jobs=sample_jobs,
        )

    @app.route("/about")
    def about():
        total_jobs = Job.query.filter_by(is_active=True).count()
        return render_template("about.html", total_jobs=total_jobs)

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if current_user.is_authenticated:
            return redirect(url_for("admin_dashboard" if current_user.is_admin else "dashboard"))

        form = RegistrationForm()
        if form.validate_on_submit():
            email = form.email.data.strip().lower()
            if User.query.filter_by(email=email).first():
                flash("An account with this email already exists. Please sign in.", "warning")
                return render_template("register.html", form=form)

            user = User(
                full_name=form.full_name.data.strip(),
                email=email,
                role="candidate",
            )
            user.set_password(form.password.data)
            db.session.add(user)
            db.session.commit()

            flash("Registration successful! You can now sign in.", "success")
            return redirect(url_for("login"))

        return render_template("register.html", form=form)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if current_user.is_authenticated:
            return redirect(url_for("admin_dashboard" if current_user.is_admin else "dashboard"))

        form = LoginForm()
        if form.validate_on_submit():
            email = form.email.data.strip().lower()
            user = User.query.filter_by(email=email).first()

            if user is None or not user.check_password(form.password.data):
                flash("Invalid email address or password.", "danger")
                return render_template("login.html", form=form)

            if not user.is_active:
                flash("Your account has been deactivated. Contact an administrator.", "danger")
                return render_template("login.html", form=form)

            login_user(user, remember=form.remember.data)
            flash(f"Welcome back, {user.full_name}!", "success")

            next_page = request.args.get("next")
            if next_page and _is_safe_url(next_page):
                return redirect(next_page)

            return redirect(url_for("admin_dashboard" if user.is_admin else "dashboard"))

        return render_template("login.html", form=form)

    @app.route("/logout", methods=["POST"])
    @login_required
    def logout():
        logout_user()
        flash("You have been signed out safely.", "info")
        return redirect(url_for("index"))

    # ------------------------------------------------------------------
    # Candidate Dashboard & Resume Workflows
    # ------------------------------------------------------------------
    @app.route("/dashboard")
    @login_required
    def dashboard():
        user_resumes = (
            Resume.query.filter_by(user_id=current_user.id)
            .order_by(Resume.uploaded_at.desc())
            .all()
        )
        total_jobs = Job.query.filter_by(is_active=True).count()

        selected_resume = None
        resume_id_param = request.args.get("resume_id", type=int)
        if resume_id_param:
            selected_resume = next((r for r in user_resumes if r.id == resume_id_param), None)
        if selected_resume is None and user_resumes:
            selected_resume = user_resumes[0]

        recommendations = []
        top_score = 0.0
        avg_score = 0.0
        chart_labels = []
        chart_scores = []
        chart_skill_scores = []

        if selected_resume:
            recommendations = (
                Recommendation.query.filter_by(resume_id=selected_resume.id)
                .join(Job)
                .filter(Job.is_active.is_(True))
                .order_by(Recommendation.similarity_score.desc())
                .all()
            )
            if not recommendations and total_jobs > 0:
                recommendations = generate_recommendations_for_resume(selected_resume)

            if recommendations:
                top_score = recommendations[0].similarity_score
                avg_score = round(
                    sum(r.similarity_score for r in recommendations) / len(recommendations), 1
                )
                top_for_chart = recommendations[:7]
                chart_labels = [rec.job.title[:26] for rec in top_for_chart]
                chart_scores = [rec.similarity_score for rec in top_for_chart]
                chart_skill_scores = [rec.skill_match_score for rec in top_for_chart]

        # Build recent activity feed from user's resumes & matches
        recent_activity = []
        for res in user_resumes[:5]:
            recent_activity.append(
                {
                    "title": f"Uploaded {res.original_filename}",
                    "detail": (
                        f"{len(res.skills_list)} skills detected • "
                        f"Completeness {res.completeness_score}%"
                    ),
                    "timestamp": res.uploaded_at,
                    "url": url_for("resume_analysis", resume_id=res.id),
                }
            )

        return render_template(
            "dashboard.html",
            resumes=user_resumes,
            selected_resume=selected_resume,
            total_resumes=len(user_resumes),
            total_jobs=total_jobs,
            recommendations=recommendations[:5],
            total_recommendations=len(recommendations),
            top_score=top_score,
            avg_score=avg_score,
            recent_activity=recent_activity,
            chart_labels=chart_labels,
            chart_scores=chart_scores,
            chart_skill_scores=chart_skill_scores,
        )

    @app.route("/upload-resume", methods=["GET", "POST"])
    @login_required
    def upload_resume():
        form = ResumeUploadForm()
        user_resumes = (
            Resume.query.filter_by(user_id=current_user.id)
            .order_by(Resume.uploaded_at.desc())
            .all()
        )

        if form.validate_on_submit():
            file = form.resume_file.data
            original_name = secure_filename(file.filename or "")
            if not original_name or not _allowed_file(original_name, app.config["ALLOWED_EXTENSIONS"]):
                flash("Invalid file. Please upload a valid PDF or DOCX resume.", "danger")
                return render_template("upload_resume.html", form=form, resumes=user_resumes)

            ext = original_name.rsplit(".", 1)[1].lower()
            stored_name = f"{uuid.uuid4().hex}_{original_name}"
            save_path = os.path.join(app.config["UPLOAD_FOLDER"], stored_name)

            try:
                file.save(save_path)
                file_size = os.path.getsize(save_path)
                if file_size == 0:
                    raise ValueError("The uploaded file is empty.")

                # Provide active jobs as reference corpus for TF-IDF keyword extraction
                job_corpus = [job.combined_text for job in Job.query.filter_by(is_active=True).all()]
                parsed = parse_and_analyze_resume(save_path, corpus=job_corpus or None)

                resume = Resume(
                    user_id=current_user.id,
                    original_filename=original_name,
                    stored_filename=stored_name,
                    file_type=ext,
                    file_size_bytes=file_size,
                    raw_text=parsed["raw_text"],
                    cleaned_text=parsed["cleaned_text"],
                    candidate_name=parsed["candidate_name"],
                    candidate_email=parsed["candidate_email"],
                    candidate_phone=parsed["candidate_phone"],
                    education=json.dumps(parsed["education"]),
                    skills=json.dumps(parsed["skills"]),
                    experience=json.dumps(parsed["experience"]),
                    certifications=json.dumps(parsed["certifications"]),
                    projects=json.dumps(parsed["projects"]),
                    missing_sections=json.dumps(parsed["missing_sections"]),
                    top_keywords=json.dumps(parsed["top_keywords"]),
                    word_count=parsed["word_count"],
                    completeness_score=parsed["completeness_score"],
                )
                db.session.add(resume)
                db.session.commit()

                generate_recommendations_for_resume(resume)
                flash(
                    f"Resume '{original_name}' analyzed successfully! "
                    f"Detected {len(parsed['skills'])} skills.",
                    "success",
                )
                return redirect(url_for("resume_analysis", resume_id=resume.id))

            except ValueError as exc:
                if os.path.exists(save_path):
                    os.remove(save_path)
                flash(str(exc), "danger")
            except Exception as exc:
                if os.path.exists(save_path):
                    os.remove(save_path)
                db.session.rollback()
                flash(f"An error occurred while processing the resume: {exc}", "danger")

        return render_template("upload_resume.html", form=form, resumes=user_resumes)

    @app.route("/resume/<int:resume_id>/delete", methods=["POST"])
    @login_required
    def delete_resume(resume_id: int):
        resume = db.session.get(Resume, resume_id)
        if resume is None:
            abort(404)
        if resume.user_id != current_user.id and not current_user.is_admin:
            abort(403)

        file_path = os.path.join(app.config["UPLOAD_FOLDER"], resume.stored_filename)
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass

        db.session.delete(resume)
        db.session.commit()
        flash("Resume deleted successfully.", "info")
        return redirect(url_for("admin_dashboard" if current_user.is_admin else "upload_resume"))

    @app.route("/resume-analysis")
    @app.route("/resume-analysis/<int:resume_id>")
    @login_required
    def resume_analysis(resume_id: int | None = None):
        user_resumes = (
            Resume.query.filter_by(user_id=current_user.id)
            .order_by(Resume.uploaded_at.desc())
            .all()
        )

        if resume_id is not None:
            resume = db.session.get(Resume, resume_id)
            if resume is None:
                abort(404)
            if resume.user_id != current_user.id and not current_user.is_admin:
                abort(403)
        else:
            if not user_resumes:
                flash("Upload a resume first to view its AI analysis report.", "info")
                return redirect(url_for("upload_resume"))
            resume = user_resumes[0]

        top_keywords = resume.top_keywords_list
        keyword_labels = [kw["term"] for kw in top_keywords[:10]]
        keyword_scores = [round(kw["score"] * 100, 1) for kw in top_keywords[:10]]

        return render_template(
            "resume_analysis.html",
            resume=resume,
            resumes=user_resumes,
            keyword_labels=keyword_labels,
            keyword_scores=keyword_scores,
        )

    @app.route("/recommendations")
    @app.route("/recommendations/<int:resume_id>")
    @login_required
    def recommendations(resume_id: int | None = None):
        user_resumes = (
            Resume.query.filter_by(user_id=current_user.id)
            .order_by(Resume.uploaded_at.desc())
            .all()
        )

        if resume_id is not None:
            resume = db.session.get(Resume, resume_id)
            if resume is None:
                abort(404)
            if resume.user_id != current_user.id and not current_user.is_admin:
                abort(403)
        else:
            if not user_resumes:
                flash("Please upload a resume to generate personalized job recommendations.", "info")
                return redirect(url_for("upload_resume"))
            resume = user_resumes[0]

        if not Recommendation.query.filter_by(resume_id=resume.id).first() and Job.query.filter_by(is_active=True).count() > 0:
            generate_recommendations_for_resume(resume)

        selected_domain = request.args.get("domain", "").strip()
        selected_type = request.args.get("employment_type", "").strip()
        min_score = request.args.get("min_score", default=0.0, type=float)
        search_query = request.args.get("q", "").strip()

        recs = get_filtered_recommendations(
            resume_id=resume.id,
            domain=selected_domain,
            employment_type=selected_type,
            min_score=min_score,
            search_query=search_query,
        )

        domains = [
            d[0]
            for d in db.session.query(Job.domain)
            .filter(Job.is_active.is_(True))
            .distinct()
            .order_by(Job.domain)
            .all()
        ]
        emp_types = [
            t[0]
            for t in db.session.query(Job.employment_type)
            .filter(Job.is_active.is_(True))
            .distinct()
            .order_by(Job.employment_type)
            .all()
        ]

        return render_template(
            "recommendations.html",
            resume=resume,
            resumes=user_resumes,
            recommendations=recs,
            domains=domains,
            employment_types=emp_types,
            selected_domain=selected_domain,
            selected_type=selected_type,
            min_score=min_score,
            search_query=search_query,
        )

    @app.route("/recommendations/<int:resume_id>/refresh", methods=["POST"])
    @login_required
    def refresh_recommendations(resume_id: int):
        resume = db.session.get(Resume, resume_id)
        if resume is None:
            abort(404)
        if resume.user_id != current_user.id and not current_user.is_admin:
            abort(403)

        generate_recommendations_for_resume(resume)
        flash("Job recommendations recalculated using the latest job listings.", "success")
        return redirect(url_for("recommendations", resume_id=resume.id))

    @app.route("/jobs/<int:job_id>")
    def job_details(job_id: int):
        job = db.session.get(Job, job_id)
        if job is None:
            abort(404)

        recommendation = None
        selected_resume = None
        if current_user.is_authenticated:
            resume_id = request.args.get("resume_id", type=int)
            if resume_id:
                cand_resume = db.session.get(Resume, resume_id)
                if cand_resume and (cand_resume.user_id == current_user.id or current_user.is_admin):
                    selected_resume = cand_resume
            else:
                selected_resume = (
                    Resume.query.filter_by(user_id=current_user.id)
                    .order_by(Resume.uploaded_at.desc())
                    .first()
                )

            if selected_resume:
                recommendation = Recommendation.query.filter_by(
                    resume_id=selected_resume.id, job_id=job.id
                ).first()
                if recommendation is None and job.is_active:
                    generate_recommendations_for_resume(selected_resume)
                    recommendation = Recommendation.query.filter_by(
                        resume_id=selected_resume.id, job_id=job.id
                    ).first()

        return render_template(
            "job_details.html",
            job=job,
            resume=selected_resume,
            recommendation=recommendation,
        )

    # ------------------------------------------------------------------
    # Admin Routes (Role-Based Access Control)
    # ------------------------------------------------------------------
    @app.route("/admin/dashboard")
    @admin_required
    def admin_dashboard():
        users = User.query.order_by(User.created_at.desc()).all()
        resumes = Resume.query.order_by(Resume.uploaded_at.desc()).all()
        jobs = Job.query.order_by(Job.created_at.desc()).all()
        top_matches = (
            Recommendation.query.join(Job)
            .join(Resume)
            .order_by(Recommendation.similarity_score.desc())
            .limit(25)
            .all()
        )

        total_recommendations = Recommendation.query.count()
        avg_match = (
            db.session.query(db.func.avg(Recommendation.similarity_score)).scalar() or 0.0
        )

        # Chart data: Jobs per domain
        domain_counts = (
            db.session.query(Job.domain, db.func.count(Job.id))
            .group_by(Job.domain)
            .order_by(db.func.count(Job.id).desc())
            .all()
        )
        domain_labels = [row[0] for row in domain_counts]
        domain_values = [int(row[1]) for row in domain_counts]

        return render_template(
            "admin_dashboard.html",
            users=users,
            resumes=resumes,
            jobs=jobs,
            top_matches=top_matches,
            total_users=len(users),
            total_resumes=len(resumes),
            total_jobs=len(jobs),
            active_jobs=sum(1 for j in jobs if j.is_active),
            total_recommendations=total_recommendations,
            avg_match=round(float(avg_match), 1),
            domain_labels=domain_labels,
            domain_values=domain_values,
        )

    @app.route("/admin/users/<int:user_id>/toggle", methods=["POST"])
    @admin_required
    def toggle_user_status(user_id: int):
        user = db.session.get(User, user_id)
        if user is None:
            abort(404)
        if user.id == current_user.id:
            flash("You cannot deactivate your own admin account.", "warning")
            return redirect(url_for("admin_dashboard"))

        user.is_active = not user.is_active
        db.session.commit()
        state = "activated" if user.is_active else "deactivated"
        flash(f"User {user.email} has been {state}.", "info")
        return redirect(url_for("admin_dashboard"))

    @app.route("/admin/jobs", methods=["GET", "POST"])
    @admin_required
    def manage_jobs():
        form = JobForm()
        edit_job_id = request.args.get("edit_id", type=int)
        editing_job = db.session.get(Job, edit_job_id) if edit_job_id else None

        if request.method == "GET" and editing_job:
            form.title.data = editing_job.title
            form.company.data = editing_job.company
            form.location.data = editing_job.location
            form.employment_type.data = editing_job.employment_type
            form.experience_required.data = editing_job.experience_required
            form.domain.data = editing_job.domain
            form.salary_range.data = editing_job.salary_range
            form.required_skills.data = editing_job.required_skills
            form.description.data = editing_job.description
            form.is_active.data = editing_job.is_active

        if form.validate_on_submit():
            target_id = request.form.get("job_id", type=int)
            if target_id:
                job = db.session.get(Job, target_id)
                if job is None:
                    abort(404)
                action_msg = "updated"
            else:
                job = Job()
                db.session.add(job)
                action_msg = "created"

            job.title = form.title.data.strip()
            job.company = form.company.data.strip()
            job.location = form.location.data.strip()
            job.employment_type = form.employment_type.data
            job.experience_required = form.experience_required.data.strip()
            job.domain = form.domain.data
            job.salary_range = form.salary_range.data.strip() if form.salary_range.data else None
            job.required_skills = form.required_skills.data.strip()
            job.description = form.description.data.strip()
            job.is_active = bool(form.is_active.data)

            db.session.commit()
            refresh_all_resume_recommendations()
            flash(f"Job '{job.title}' {action_msg} and match scores updated.", "success")
            return redirect(url_for("manage_jobs"))

        search_q = request.args.get("q", "").strip()
        query = Job.query
        if search_q:
            pattern = f"%{search_q}%"
            query = query.filter(
                db.or_(
                    Job.title.ilike(pattern),
                    Job.company.ilike(pattern),
                    Job.domain.ilike(pattern),
                    Job.required_skills.ilike(pattern),
                )
            )
        jobs = query.order_by(Job.created_at.desc()).all()

        return render_template(
            "manage_jobs.html",
            form=form,
            jobs=jobs,
            editing_job=editing_job,
            search_query=search_q,
        )

    @app.route("/admin/jobs/<int:job_id>/delete", methods=["POST"])
    @admin_required
    def delete_job(job_id: int):
        job = db.session.get(Job, job_id)
        if job is None:
            abort(404)
        title = job.title
        db.session.delete(job)
        db.session.commit()
        flash(f"Job '{title}' deleted.", "info")
        return redirect(url_for("manage_jobs"))

    # ------------------------------------------------------------------
    # Error Handlers
    # ------------------------------------------------------------------
    def _render_error(code: int, title: str, message: str):
        try:
            return render_template("error.html", code=code, title=title, message=message), code
        except Exception:
            return f"<h1>{code} — {title}</h1><p>{message}</p>", code

    @app.errorhandler(403)
    def forbidden(_error):
        return _render_error(403, "Access Denied", "You do not have permission to view this page.")

    @app.errorhandler(404)
    def not_found(_error):
        return _render_error(404, "Page Not Found", "The requested resource could not be found.")

    @app.errorhandler(413)
    def file_too_large(_error):
        flash("Uploaded file exceeds the 5 MB size limit.", "danger")
        return redirect(url_for("upload_resume"))

    @app.errorhandler(500)
    def server_error(error):
        app.logger.exception("Unhandled 500 error: %s", error)
        return _render_error(500, "Server Error", "An unexpected error occurred. Please try again.")

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    host = "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
    app.run(host=host, port=port, debug=os.environ.get("FLASK_DEBUG", "0") == "1")
```

## 7. Frontend Assets (CSS & JavaScript)

### `static/css/style.css`

Custom Bootstrap 5 theme styling (blue/white/slate palette, sidebar, stat cards, skill badges, dropzone, progress bars).

```css
:root {
    --brand-primary: #1d4ed8;
    --brand-primary-dark: #1e40af;
    --brand-primary-soft: #eff6ff;
    --brand-navy: #0f172a;
    --brand-bg: #f4f7fb;
    --brand-surface: #ffffff;
    --brand-border: #e2e8f0;
    --brand-muted: #64748b;
    --sidebar-width: 260px;
}

body {
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
    background-color: var(--brand-bg);
    color: var(--brand-navy);
    min-height: 100vh;
    display: flex;
    flex-direction: column;
}

.navbar-brand-icon {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background: linear-gradient(135deg, var(--brand-primary), #3b82f6);
    color: #fff;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 1.1rem;
}

/* Hero Section */
.hero-section {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #1d4ed8 100%);
    color: #ffffff;
    border-radius: 0 0 24px 24px;
}

.hero-badge {
    background-color: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.25);
    color: #e0f2fe;
    font-weight: 500;
}

/* Dashboard Layout */
.app-shell {
    display: flex;
    flex: 1 0 auto;
}

.app-sidebar {
    width: var(--sidebar-width);
    background-color: var(--brand-surface);
    border-right: 1px solid var(--brand-border);
    flex-shrink: 0;
}

.app-sidebar .nav-link {
    color: #334155;
    font-weight: 500;
    border-radius: 10px;
    padding: 0.65rem 0.9rem;
    margin-bottom: 0.25rem;
    display: flex;
    align-items: center;
    gap: 0.65rem;
    transition: all 0.15s ease;
}

.app-sidebar .nav-link:hover {
    background-color: var(--brand-primary-soft);
    color: var(--brand-primary);
}

.app-sidebar .nav-link.active {
    background-color: var(--brand-primary);
    color: #ffffff;
    box-shadow: 0 4px 12px rgba(29, 78, 216, 0.22);
}

.app-main {
    flex: 1;
    min-width: 0;
    padding: 1.5rem;
}

/* Cards & Metrics */
.surface-card {
    background-color: var(--brand-surface);
    border: 1px solid var(--brand-border);
    border-radius: 14px;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
}

.stat-card {
    background-color: var(--brand-surface);
    border: 1px solid var(--brand-border);
    border-radius: 14px;
    padding: 1.25rem;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}

.stat-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.06);
}

.stat-icon {
    width: 46px;
    height: 46px;
    border-radius: 12px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 1.25rem;
}

/* Skill Badges */
.skill-badge {
    display: inline-block;
    padding: 0.35rem 0.7rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 500;
    margin: 0.18rem;
}

.skill-badge-match {
    background-color: #dcfce7;
    color: #166534;
    border: 1px solid #bbf7d0;
}

.skill-badge-missing {
    background-color: #fef3c7;
    color: #92400e;
    border: 1px solid #fde68a;
}

.skill-badge-neutral {
    background-color: var(--brand-primary-soft);
    color: var(--brand-primary-dark);
    border: 1px solid #bfdbfe;
}

/* Dropzone */
.upload-dropzone {
    border: 2px dashed #93c5fd;
    border-radius: 16px;
    background-color: #f8fbff;
    padding: 2.5rem 1.5rem;
    text-align: center;
    cursor: pointer;
    transition: border-color 0.2s ease, background-color 0.2s ease;
}

.upload-dropzone:hover,
.upload-dropzone.dragover {
    border-color: var(--brand-primary);
    background-color: #eff6ff;
}

/* Progress bars */
.match-progress {
    height: 10px;
    border-radius: 999px;
    background-color: #e2e8f0;
}

.match-progress .progress-bar {
    border-radius: 999px;
}

.table > thead th {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--brand-muted);
    background-color: #f8fafc;
    border-bottom: 1px solid var(--brand-border);
}

footer.app-footer {
    background-color: #ffffff;
    border-top: 1px solid var(--brand-border);
    color: var(--brand-muted);
    font-size: 0.88rem;
}

@media (max-width: 991.98px) {
    .app-sidebar {
        display: none;
    }
    .app-main {
        padding: 1rem;
    }
}
```

### `static/js/script.js`

Drag-and-drop file upload interaction and Bootstrap client-side form validation.

```javascript
document.addEventListener("DOMContentLoaded", function () {
    // Interactive drag-and-drop file upload enhancement
    const dropzone = document.getElementById("resumeDropzone");
    const fileInput = document.getElementById("resumeFileInput");
    const fileNameLabel = document.getElementById("selectedFileName");

    if (dropzone && fileInput) {
        dropzone.addEventListener("click", function () {
            fileInput.click();
        });

        dropzone.addEventListener("dragover", function (event) {
            event.preventDefault();
            dropzone.classList.add("dragover");
        });

        dropzone.addEventListener("dragleave", function () {
            dropzone.classList.remove("dragover");
        });

        dropzone.addEventListener("drop", function (event) {
            event.preventDefault();
            dropzone.classList.remove("dragover");
            if (event.dataTransfer && event.dataTransfer.files.length > 0) {
                fileInput.files = event.dataTransfer.files;
                updateFileLabel(event.dataTransfer.files[0]);
            }
        });

        fileInput.addEventListener("change", function () {
            if (fileInput.files && fileInput.files.length > 0) {
                updateFileLabel(fileInput.files[0]);
            }
        });
    }

    function updateFileLabel(file) {
        if (!fileNameLabel) return;
        const sizeKB = (file.size / 1024).toFixed(1);
        fileNameLabel.textContent = `Selected: ${file.name} (${sizeKB} KB)`;
        fileNameLabel.classList.remove("text-muted");
        fileNameLabel.classList.add("text-primary", "fw-semibold");
    }

    // Bootstrap client-side form validation feedback
    const forms = document.querySelectorAll(".needs-validation");
    Array.from(forms).forEach(function (form) {
        form.addEventListener(
            "submit",
            function (event) {
                if (!form.checkValidity()) {
                    event.preventDefault();
                    event.stopPropagation();
                }
                form.classList.add("was-validated");
            },
            false
        );
    });
});
```

## 8. HTML Templates (Jinja2 + Bootstrap 5)

### `templates/base.html`

Master layout with responsive top navbar, offcanvas mobile sidebar, desktop sidebar, flash messages, and Chart.js/Bootstrap scripts.

```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{% block title %}TalentMatch AI — Resume Screening & Job Recommendation{% endblock %}</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.min.css" rel="stylesheet">
    <link rel="stylesheet" href="{{ url_for('static', filename='css/style.css') }}">
    {% block extra_head %}{% endblock %}
</head>
<body>
    {% set use_sidebar = current_user.is_authenticated and request.endpoint in ['dashboard', 'upload_resume', 'resume_analysis', 'recommendations', 'job_details', 'admin_dashboard', 'manage_jobs'] %}
    <!-- Top Navbar -->
    <nav class="navbar navbar-expand-lg navbar-light bg-white border-bottom sticky-top">
        <div class="container-fluid px-lg-4">
            {% if use_sidebar %}
            <button class="btn btn-outline-primary btn-sm d-lg-none me-2" type="button" data-bs-toggle="offcanvas" data-bs-target="#mobileSidebar" aria-controls="mobileSidebar">
                <i class="bi bi-list"></i>
            </button>
            {% endif %}

            <a class="navbar-brand d-flex align-items-center gap-2 fw-bold text-dark" href="{{ url_for('index') }}">
                <span class="navbar-brand-icon"><i class="bi bi-cpu-fill"></i></span>
                <span>TalentMatch <span class="text-primary">AI</span></span>
            </a>

            <button class="navbar-toggler" type="button" data-bs-toggle="collapse" data-bs-target="#topNavbar" aria-controls="topNavbar" aria-expanded="false" aria-label="Toggle navigation">
                <span class="navbar-toggler-icon"></span>
            </button>

            <div class="collapse navbar-collapse" id="topNavbar">
                <ul class="navbar-nav me-auto mb-2 mb-lg-0 ms-lg-3">
                    <li class="nav-item">
                        <a class="nav-link {% if request.endpoint == 'index' %}active fw-semibold text-primary{% endif %}" href="{{ url_for('index') }}">Home</a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link {% if request.endpoint == 'about' %}active fw-semibold text-primary{% endif %}" href="{{ url_for('about') }}">About & AI</a>
                    </li>
                    {% if current_user.is_authenticated %}
                    <li class="nav-item">
                        <a class="nav-link {% if request.endpoint == 'dashboard' %}active fw-semibold text-primary{% endif %}" href="{{ url_for('dashboard') }}">Dashboard</a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link {% if request.endpoint == 'upload_resume' %}active fw-semibold text-primary{% endif %}" href="{{ url_for('upload_resume') }}">Upload Resume</a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link {% if request.endpoint == 'recommendations' %}active fw-semibold text-primary{% endif %}" href="{{ url_for('recommendations') }}">Job Matches</a>
                    </li>
                    {% if current_user.is_admin %}
                    <li class="nav-item">
                        <a class="nav-link {% if request.endpoint in ['admin_dashboard', 'manage_jobs'] %}active fw-semibold text-primary{% endif %}" href="{{ url_for('admin_dashboard') }}">
                            <i class="bi bi-shield-lock me-1"></i>Admin
                        </a>
                    </li>
                    {% endif %}
                    {% endif %}
                </ul>

                <div class="d-flex align-items-center gap-2">
                    {% if current_user.is_authenticated %}
                        <span class="text-muted small d-none d-md-inline me-1">
                            <i class="bi bi-person-circle me-1 text-primary"></i>{{ current_user.full_name }}
                            {% if current_user.is_admin %}
                                <span class="badge bg-primary-subtle text-primary border border-primary-subtle ms-1">Admin</span>
                            {% endif %}
                        </span>
                        <form method="POST" action="{{ url_for('logout') }}" class="d-inline">
                            <input type="hidden" name="csrf_token" value="{{ csrf_token() }}">
                            <button type="submit" class="btn btn-outline-secondary btn-sm">
                                <i class="bi bi-box-arrow-right me-1"></i>Logout
                            </button>
                        </form>
                    {% else %}
                        <a href="{{ url_for('login') }}" class="btn btn-outline-primary btn-sm px-3">Login</a>
                        <a href="{{ url_for('register') }}" class="btn btn-primary btn-sm px-3">Register</a>
                    {% endif %}
                </div>
            </div>
        </div>
    </nav>

    {% if use_sidebar %}
    <!-- Mobile Offcanvas Sidebar -->
    <div class="offcanvas offcanvas-start" tabindex="-1" id="mobileSidebar" aria-labelledby="mobileSidebarLabel">
        <div class="offcanvas-header border-bottom">
            <h5 class="offcanvas-title fw-bold" id="mobileSidebarLabel">Navigation</h5>
            <button type="button" class="btn-close" data-bs-dismiss="offcanvas" aria-label="Close"></button>
        </div>
        <div class="offcanvas-body">
            {% include "_sidebar_nav.html" %}
        </div>
    </div>

    <div class="app-shell">
        <aside class="app-sidebar p-3">
            {% include "_sidebar_nav.html" %}
        </aside>
        <main class="app-main">
            {% with messages = get_flashed_messages(with_categories=true) %}
                {% if messages %}
                    {% for category, message in messages %}
                        <div class="alert alert-{{ category }} alert-dismissible fade show shadow-sm" role="alert">
                            {{ message }}
                            <button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Close"></button>
                        </div>
                    {% endfor %}
                {% endif %}
            {% endwith %}
            {% block dashboard_content %}{% endblock %}
        </main>
    </div>
    {% else %}
    <main class="flex-grow-1">
        <div class="container mt-3">
            {% with messages = get_flashed_messages(with_categories=true) %}
                {% if messages %}
                    {% for category, message in messages %}
                        <div class="alert alert-{{ category }} alert-dismissible fade show shadow-sm" role="alert">
                            {{ message }}
                            <button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Close"></button>
                        </div>
                    {% endfor %}
                {% endif %}
            {% endwith %}
        </div>
        {% block content %}{% endblock %}
    </main>
    {% endif %}

    <footer class="app-footer py-3 mt-auto">
        <div class="container d-flex flex-column flex-md-row justify-content-between align-items-center gap-2">
            <span>&copy; 2026 TalentMatch AI — Resume Screening & Job Recommendation System</span>
            <span class="small">Powered by Flask, Scikit-learn (TF-IDF + Cosine Similarity) & SQLite</span>
        </div>
    </footer>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/js/bootstrap.bundle.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
    <script src="{{ url_for('static', filename='js/script.js') }}"></script>
    {% block extra_scripts %}{% endblock %}
</body>
</html>
```

### `templates/_sidebar_nav.html`

Shared sidebar navigation partial for candidate and admin links.

```html
<div class="mb-3 px-2">
    <div class="small text-uppercase text-muted fw-semibold mb-2">Candidate Workspace</div>
    <nav class="nav flex-column">
        <a class="nav-link {% if request.endpoint == 'dashboard' %}active{% endif %}" href="{{ url_for('dashboard') }}">
            <i class="bi bi-speedometer2"></i> Dashboard
        </a>
        <a class="nav-link {% if request.endpoint == 'upload_resume' %}active{% endif %}" href="{{ url_for('upload_resume') }}">
            <i class="bi bi-cloud-arrow-up"></i> Upload Resume
        </a>
        <a class="nav-link {% if request.endpoint == 'resume_analysis' %}active{% endif %}" href="{{ url_for('resume_analysis') }}">
            <i class="bi bi-file-earmark-text"></i> Resume Analysis
        </a>
        <a class="nav-link {% if request.endpoint == 'recommendations' %}active{% endif %}" href="{{ url_for('recommendations') }}">
            <i class="bi bi-stars"></i> Job Recommendations
        </a>
    </nav>
</div>

{% if current_user.is_admin %}
<div class="mt-4 px-2 pt-3 border-top">
    <div class="small text-uppercase text-muted fw-semibold mb-2">Admin Controls</div>
    <nav class="nav flex-column">
        <a class="nav-link {% if request.endpoint == 'admin_dashboard' %}active{% endif %}" href="{{ url_for('admin_dashboard') }}">
            <i class="bi bi-shield-check"></i> Admin Dashboard
        </a>
        <a class="nav-link {% if request.endpoint == 'manage_jobs' %}active{% endif %}" href="{{ url_for('manage_jobs') }}">
            <i class="bi bi-briefcase"></i> Manage Jobs
        </a>
    </nav>
</div>
{% endif %}
```

### `templates/index.html`

Public home page with platform stats, workflow steps, and latest job cards.

```html
{% extends "base.html" %}
{% block title %}Home — TalentMatch AI{% endblock %}

{% block content %}
<section class="hero-section py-5 mb-5">
    <div class="container py-4">
        <div class="row align-items-center g-4">
            <div class="col-lg-7">
                <span class="badge hero-badge rounded-pill px-3 py-2 mb-3">
                    <i class="bi bi-stars me-1"></i> NLP-Powered Resume Screening & Job Matching
                </span>
                <h1 class="display-5 fw-bold mb-3">Find the Right Career Match Using Intelligent Resume Analysis</h1>
                <p class="lead text-light opacity-75 mb-4">
                    Upload your PDF or DOCX resume to extract structured skills, run TF-IDF keyword analysis,
                    discover skill gaps, and receive dynamically ranked job recommendations powered by Cosine Similarity.
                </p>
                <div class="d-flex flex-wrap gap-3">
                    {% if current_user.is_authenticated %}
                        <a href="{{ url_for('upload_resume') }}" class="btn btn-light btn-lg fw-semibold text-primary px-4">
                            <i class="bi bi-cloud-upload me-2"></i>Upload Resume
                        </a>
                        <a href="{{ url_for('dashboard') }}" class="btn btn-outline-light btn-lg px-4">
                            Go to Dashboard
                        </a>
                    {% else %}
                        <a href="{{ url_for('register') }}" class="btn btn-light btn-lg fw-semibold text-primary px-4">
                            <i class="bi bi-person-plus me-2"></i>Get Started Free
                        </a>
                        <a href="{{ url_for('login') }}" class="btn btn-outline-light btn-lg px-4">
                            Sign In
                        </a>
                    {% endif %}
                </div>
            </div>
            <div class="col-lg-5">
                <div class="bg-white text-dark rounded-4 p-4 shadow-lg">
                    <h5 class="fw-bold mb-3"><i class="bi bi-graph-up-arrow text-primary me-2"></i>Platform Snapshot</h5>
                    <div class="row g-3 text-center">
                        <div class="col-6">
                            <div class="p-3 rounded-3 bg-primary-subtle">
                                <div class="fs-2 fw-bold text-primary">{{ total_jobs }}</div>
                                <div class="small text-muted">Active Jobs</div>
                            </div>
                        </div>
                        <div class="col-6">
                            <div class="p-3 rounded-3 bg-light border">
                                <div class="fs-2 fw-bold text-dark">{{ domains|length }}</div>
                                <div class="small text-muted">Tech Domains</div>
                            </div>
                        </div>
                    </div>
                    <hr class="my-3">
                    <ul class="list-unstyled small mb-0">
                        <li class="mb-2"><i class="bi bi-check-circle-fill text-success me-2"></i>PDF & DOCX automatic text extraction</li>
                        <li class="mb-2"><i class="bi bi-check-circle-fill text-success me-2"></i>Scikit-learn TF-IDF & Cosine Similarity scoring</li>
                        <li class="mb-0"><i class="bi bi-check-circle-fill text-success me-2"></i>Skill gap detection & completeness report</li>
                    </ul>
                </div>
            </div>
        </div>
    </div>
</section>

<section class="container mb-5">
    <div class="text-center mb-4">
        <h2 class="fw-bold">How TalentMatch AI Works</h2>
        <p class="text-muted">Three transparent, machine-learning steps from resume upload to ranked job matches.</p>
    </div>
    <div class="row g-4">
        <div class="col-md-4">
            <div class="surface-card p-4 h-100">
                <div class="stat-icon bg-primary-subtle text-primary mb-3"><i class="bi bi-file-earmark-arrow-up"></i></div>
                <h5 class="fw-bold">1. Parse & Screen</h5>
                <p class="text-muted small mb-0">Extracts text from PDF and DOCX resumes, identifying contact info, education, work history, projects, certifications, and technical skills.</p>
            </div>
        </div>
        <div class="col-md-4">
            <div class="surface-card p-4 h-100">
                <div class="stat-icon bg-info-subtle text-info-emphasis mb-3"><i class="bi bi-braces-asterisk"></i></div>
                <h5 class="fw-bold">2. NLP & TF-IDF Analysis</h5>
                <p class="text-muted small mb-0">Normalizes tokens, removes stopwords, builds TF-IDF feature vectors, and highlights the highest-impact keywords in your profile.</p>
            </div>
        </div>
        <div class="col-md-4">
            <div class="surface-card p-4 h-100">
                <div class="stat-icon bg-success-subtle text-success mb-3"><i class="bi bi-bullseye"></i></div>
                <h5 class="fw-bold">3. Smart Recommendations</h5>
                <p class="text-muted small mb-0">Computes cosine similarity and required skill overlap against live openings, ranking opportunities with clear matching and missing skills.</p>
            </div>
        </div>
    </div>
</section>

<section class="container mb-5">
    <div class="d-flex justify-content-between align-items-center mb-3">
        <div>
            <h3 class="fw-bold mb-1">Latest Job Opportunities</h3>
            <p class="text-muted small mb-0">Sample openings across Python, Java, Web, Data Analytics, SQL, QA, and AI.</p>
        </div>
        {% if current_user.is_authenticated %}
            <a href="{{ url_for('recommendations') }}" class="btn btn-outline-primary btn-sm">View Personalized Matches</a>
        {% endif %}
    </div>
    <div class="row g-3">
        {% for job in sample_jobs %}
        <div class="col-md-6 col-lg-4">
            <div class="surface-card p-4 h-100 d-flex flex-column">
                <div class="d-flex justify-content-between align-items-start mb-2">
                    <span class="badge bg-primary-subtle text-primary">{{ job.domain }}</span>
                    <span class="badge bg-light text-dark border">{{ job.employment_type }}</span>
                </div>
                <h5 class="fw-bold mb-1">{{ job.title }}</h5>
                <div class="text-muted small mb-2">
                    <i class="bi bi-building me-1"></i>{{ job.company }} &bull; <i class="bi bi-geo-alt me-1"></i>{{ job.location }}
                </div>
                <p class="text-muted small flex-grow-1">{{ job.description[:125] }}...</p>
                <div class="mt-2">
                    <a href="{{ url_for('job_details', job_id=job.id) }}" class="btn btn-sm btn-outline-primary w-100">View Details</a>
                </div>
            </div>
        </div>
        {% endfor %}
    </div>
</section>
{% endblock %}
```

### `templates/about.html`

Explains the NLP/ML pipeline and responsible AI fairness policy.

```html
{% extends "base.html" %}
{% block title %}About & AI Methodology — TalentMatch AI{% endblock %}

{% block content %}
<div class="container py-5">
    <div class="row justify-content-center">
        <div class="col-lg-10">
            <div class="surface-card p-4 p-md-5 mb-4">
                <span class="badge bg-primary-subtle text-primary mb-2">Methodology & Architecture</span>
                <h1 class="fw-bold mb-3">About TalentMatch AI</h1>
                <p class="text-muted lead">
                    TalentMatch AI is a full-stack NLP and Machine Learning recruitment platform built with Python, Flask,
                    Scikit-learn, Pandas, NumPy, and SQLite. It automates resume screening and provides transparent,
                    skill-aware job recommendations across {{ total_jobs }} active opportunities.
                </p>

                <hr class="my-4">

                <h4 class="fw-bold mb-3">AI & NLP Pipeline</h4>
                <div class="row g-4">
                    <div class="col-md-6">
                        <div class="p-3 rounded-3 bg-light border h-100">
                            <h6 class="fw-bold text-primary"><i class="bi bi-file-text me-2"></i>1. Document Extraction</h6>
                            <p class="small text-muted mb-0">
                                Uses <code>pdfplumber</code> (with <code>PyPDF2</code> fallback) for PDF files and <code>python-docx</code>
                                for DOCX paragraphs and tables. Regex and section-header heuristics extract contact details,
                                education, experience, projects, and certifications.
                            </p>
                        </div>
                    </div>
                    <div class="col-md-6">
                        <div class="p-3 rounded-3 bg-light border h-100">
                            <h6 class="fw-bold text-primary"><i class="bi bi-funnel me-2"></i>2. Text Preprocessing</h6>
                            <p class="small text-muted mb-0">
                                Lowercases text, preserves technical terms (such as C++, C#, .NET, Node.js), strips URLs/emails,
                                filters English stopwords, and normalizes tokens into clean representations.
                            </p>
                        </div>
                    </div>
                    <div class="col-md-6">
                        <div class="p-3 rounded-3 bg-light border h-100">
                            <h6 class="fw-bold text-primary"><i class="bi bi-grid-3x3-gap me-2"></i>3. TF-IDF Vectorization</h6>
                            <p class="small text-muted mb-0">
                                Scikit-learn's <code>TfidfVectorizer</code> transforms both the candidate resume and job descriptions
                                into weighted unigram and bigram term vectors, highlighting distinctive skills and keywords.
                            </p>
                        </div>
                    </div>
                    <div class="col-md-6">
                        <div class="p-3 rounded-3 bg-light border h-100">
                            <h6 class="fw-bold text-primary"><i class="bi bi-percent me-2"></i>4. Cosine Similarity & Skill Overlap</h6>
                            <p class="small text-muted mb-0">
                                Computes Cosine Similarity between the resume vector and each job vector, then combines it
                                equally (50% / 50%) with canonical required-skill overlap to rank jobs and surface missing skills.
                            </p>
                        </div>
                    </div>
                </div>

                <div class="alert alert-info mt-4 mb-0">
                    <h6 class="fw-bold mb-1"><i class="bi bi-shield-check me-2"></i>Responsible AI & Fairness Notice</h6>
                    <p class="small mb-0">
                        Calculated matching percentages reflect <strong>text and keyword similarity</strong> between resume content and
                        job descriptions—not guaranteed job suitability or hiring eligibility. Protected personal attributes
                        (such as name, email, phone number, gender, age, or demographics) are excluded from TF-IDF vectors and
                        never used as ranking factors.
                    </p>
                </div>
            </div>
        </div>
    </div>
</div>
{% endblock %}
```

### `templates/register.html`

Candidate registration form with validation feedback.

```html
{% extends "base.html" %}
{% block title %}Register — TalentMatch AI{% endblock %}

{% block content %}
<div class="container py-5">
    <div class="row justify-content-center">
        <div class="col-md-7 col-lg-5">
            <div class="surface-card p-4 p-md-5">
                <div class="text-center mb-4">
                    <div class="stat-icon bg-primary-subtle text-primary mb-2"><i class="bi bi-person-plus-fill"></i></div>
                    <h3 class="fw-bold mb-1">Create Candidate Account</h3>
                    <p class="text-muted small mb-0">Sign up to upload resumes and discover matching jobs</p>
                </div>

                <form method="POST" action="{{ url_for('register') }}" class="needs-validation" novalidate>
                    {{ form.hidden_tag() }}

                    <div class="mb-3">
                        <label class="form-label fw-medium" for="{{ form.full_name.id }}">Full Name</label>
                        {{ form.full_name(class="form-control" + (" is-invalid" if form.full_name.errors else ""), placeholder="Jane Doe", required=true) }}
                        {% for err in form.full_name.errors %}
                            <div class="invalid-feedback d-block">{{ err }}</div>
                        {% endfor %}
                    </div>

                    <div class="mb-3">
                        <label class="form-label fw-medium" for="{{ form.email.id }}">Email Address</label>
                        {{ form.email(class="form-control" + (" is-invalid" if form.email.errors else ""), placeholder="jane@example.com", type="email", required=true) }}
                        {% for err in form.email.errors %}
                            <div class="invalid-feedback d-block">{{ err }}</div>
                        {% endfor %}
                    </div>

                    <div class="mb-3">
                        <label class="form-label fw-medium" for="{{ form.password.id }}">Password</label>
                        {{ form.password(class="form-control" + (" is-invalid" if form.password.errors else ""), placeholder="Minimum 6 characters", minlength=6, required=true) }}
                        {% for err in form.password.errors %}
                            <div class="invalid-feedback d-block">{{ err }}</div>
                        {% endfor %}
                    </div>

                    <div class="mb-4">
                        <label class="form-label fw-medium" for="{{ form.confirm_password.id }}">Confirm Password</label>
                        {{ form.confirm_password(class="form-control" + (" is-invalid" if form.confirm_password.errors else ""), placeholder="Re-enter password", required=true) }}
                        {% for err in form.confirm_password.errors %}
                            <div class="invalid-feedback d-block">{{ err }}</div>
                        {% endfor %}
                    </div>

                    <div class="d-grid">
                        {{ form.submit(class="btn btn-primary btn-lg") }}
                    </div>
                </form>

                <div class="text-center mt-4 small text-muted">
                    Already have an account? <a href="{{ url_for('login') }}" class="fw-semibold text-decoration-none">Sign in here</a>
                </div>
            </div>
        </div>
    </div>
</div>
{% endblock %}
```

### `templates/login.html`

User login form with remember-me option.

```html
{% extends "base.html" %}
{% block title %}Login — TalentMatch AI{% endblock %}

{% block content %}
<div class="container py-5">
    <div class="row justify-content-center">
        <div class="col-md-6 col-lg-5">
            <div class="surface-card p-4 p-md-5">
                <div class="text-center mb-4">
                    <div class="stat-icon bg-primary-subtle text-primary mb-2"><i class="bi bi-box-arrow-in-right"></i></div>
                    <h3 class="fw-bold mb-1">Welcome Back</h3>
                    <p class="text-muted small mb-0">Sign in to access your resume analysis and job matches</p>
                </div>

                <form method="POST" action="{{ url_for('login') }}" class="needs-validation" novalidate>
                    {{ form.hidden_tag() }}

                    <div class="mb-3">
                        <label class="form-label fw-medium" for="{{ form.email.id }}">Email Address</label>
                        {{ form.email(class="form-control" + (" is-invalid" if form.email.errors else ""), placeholder="you@example.com", type="email", required=true) }}
                        {% for err in form.email.errors %}
                            <div class="invalid-feedback d-block">{{ err }}</div>
                        {% endfor %}
                    </div>

                    <div class="mb-3">
                        <label class="form-label fw-medium" for="{{ form.password.id }}">Password</label>
                        {{ form.password(class="form-control" + (" is-invalid" if form.password.errors else ""), placeholder="Enter your password", required=true) }}
                        {% for err in form.password.errors %}
                            <div class="invalid-feedback d-block">{{ err }}</div>
                        {% endfor %}
                    </div>

                    <div class="mb-4 form-check">
                        {{ form.remember(class="form-check-input") }}
                        <label class="form-check-label small" for="{{ form.remember.id }}">Keep me signed in</label>
                    </div>

                    <div class="d-grid">
                        {{ form.submit(class="btn btn-primary btn-lg") }}
                    </div>
                </form>

                <div class="text-center mt-4 small text-muted">
                    New to TalentMatch AI? <a href="{{ url_for('register') }}" class="fw-semibold text-decoration-none">Create an account</a>
                </div>
            </div>
        </div>
    </div>
</div>
{% endblock %}
```

### `templates/dashboard.html`

Candidate dashboard with KPI cards, Chart.js match bar chart, completeness doughnut chart, skills overview, and top jobs table.

```html
{% extends "base.html" %}
{% set show_sidebar = true %}
{% block title %}Candidate Dashboard — TalentMatch AI{% endblock %}

{% block dashboard_content %}
<div class="d-flex flex-column flex-md-row justify-content-between align-items-md-center mb-4 gap-3">
    <div>
        <h2 class="fw-bold mb-1">Candidate Dashboard</h2>
        <p class="text-muted mb-0">Overview of your resumes, extracted skills, and AI-calculated job matches.</p>
    </div>
    <div class="d-flex gap-2 align-items-center">
        {% if resumes|length > 1 %}
        <form method="GET" action="{{ url_for('dashboard') }}" class="d-flex align-items-center gap-2">
            <select name="resume_id" class="form-select form-select-sm" onchange="this.form.submit()">
                {% for r in resumes %}
                <option value="{{ r.id }}" {% if selected_resume and r.id == selected_resume.id %}selected{% endif %}>
                    {{ r.original_filename }}
                </option>
                {% endfor %}
            </select>
        </form>
        {% endif %}
        <a href="{{ url_for('upload_resume') }}" class="btn btn-primary btn-sm px-3">
            <i class="bi bi-cloud-arrow-up me-1"></i>Upload New Resume
        </a>
    </div>
</div>

<!-- KPI Stat Cards -->
<div class="row g-3 mb-4">
    <div class="col-sm-6 col-xl-3">
        <div class="stat-card h-100">
            <div class="d-flex justify-content-between align-items-start">
                <div>
                    <div class="text-muted small fw-medium">Resumes Uploaded</div>
                    <div class="fs-2 fw-bold mt-1">{{ total_resumes }}</div>
                </div>
                <span class="stat-icon bg-primary-subtle text-primary"><i class="bi bi-file-earmark-person"></i></span>
            </div>
            <div class="small text-muted mt-2">
                {% if selected_resume %}Latest: {{ selected_resume.file_type|upper }}{% else %}No resume yet{% endif %}
            </div>
        </div>
    </div>
    <div class="col-sm-6 col-xl-3">
        <div class="stat-card h-100">
            <div class="d-flex justify-content-between align-items-start">
                <div>
                    <div class="text-muted small fw-medium">Available Jobs</div>
                    <div class="fs-2 fw-bold mt-1">{{ total_jobs }}</div>
                </div>
                <span class="stat-icon bg-info-subtle text-info-emphasis"><i class="bi bi-briefcase"></i></span>
            </div>
            <div class="small text-muted mt-2">Active opportunities across domains</div>
        </div>
    </div>
    <div class="col-sm-6 col-xl-3">
        <div class="stat-card h-100">
            <div class="d-flex justify-content-between align-items-start">
                <div>
                    <div class="text-muted small fw-medium">Top Job Match</div>
                    <div class="fs-2 fw-bold text-success mt-1">{{ top_score }}%</div>
                </div>
                <span class="stat-icon bg-success-subtle text-success"><i class="bi bi-graph-up-arrow"></i></span>
            </div>
            <div class="small text-muted mt-2">Average across jobs: {{ avg_score }}%</div>
        </div>
    </div>
    <div class="col-sm-6 col-xl-3">
        <div class="stat-card h-100">
            <div class="d-flex justify-content-between align-items-start">
                <div>
                    <div class="text-muted small fw-medium">Detected Skills</div>
                    <div class="fs-2 fw-bold text-primary mt-1">
                        {{ selected_resume.skills_list|length if selected_resume else 0 }}
                    </div>
                </div>
                <span class="stat-icon bg-warning-subtle text-warning-emphasis"><i class="bi bi-lightning-charge"></i></span>
            </div>
            <div class="small text-muted mt-2">
                Completeness: {{ selected_resume.completeness_score if selected_resume else 0 }}%
            </div>
        </div>
    </div>
</div>

{% if not selected_resume %}
<div class="surface-card p-5 text-center">
    <div class="stat-icon bg-primary-subtle text-primary mb-3"><i class="bi bi-cloud-upload"></i></div>
    <h4 class="fw-bold">No Resumes Uploaded Yet</h4>
    <p class="text-muted mb-4">Upload your PDF or DOCX resume to unlock AI skill extraction, analysis reports, and job recommendations.</p>
    <a href="{{ url_for('upload_resume') }}" class="btn btn-primary px-4">Upload Your First Resume</a>
</div>
{% else %}

<!-- Charts Row -->
<div class="row g-4 mb-4">
    <div class="col-lg-8">
        <div class="surface-card p-4 h-100">
            <div class="d-flex justify-content-between align-items-center mb-3">
                <div>
                    <h5 class="fw-bold mb-0">Top Job Match Percentages</h5>
                    <small class="text-muted">Overall TF-IDF + Skill Match vs Skill Overlap for {{ selected_resume.original_filename }}</small>
                </div>
                <a href="{{ url_for('recommendations', resume_id=selected_resume.id) }}" class="btn btn-sm btn-outline-primary">See All</a>
            </div>
            <div style="height: 290px;">
                <canvas id="jobMatchChart"></canvas>
            </div>
        </div>
    </div>
    <div class="col-lg-4">
        <div class="surface-card p-4 h-100">
            <h5 class="fw-bold mb-1">Resume Readiness</h5>
            <small class="text-muted d-block mb-3">Section & contact completeness score</small>
            <div style="height: 210px;">
                <canvas id="completenessChart"></canvas>
            </div>
            <div class="mt-3 text-center">
                <span class="badge bg-primary-subtle text-primary px-3 py-2">
                    Completeness: {{ selected_resume.completeness_score }}%
                </span>
            </div>
        </div>
    </div>
</div>

<!-- Analysis Summary & Skills Overview -->
<div class="row g-4 mb-4">
    <div class="col-lg-6">
        <div class="surface-card p-4 h-100">
            <div class="d-flex justify-content-between align-items-center mb-3">
                <h5 class="fw-bold mb-0">Resume Analysis Summary</h5>
                <a href="{{ url_for('resume_analysis', resume_id=selected_resume.id) }}" class="btn btn-sm btn-outline-primary">Full Report</a>
            </div>
            <div class="row g-2 small mb-3">
                <div class="col-6"><strong>Candidate:</strong> {{ selected_resume.candidate_name or "Not detected" }}</div>
                <div class="col-6"><strong>Email:</strong> {{ selected_resume.candidate_email or "Not detected" }}</div>
                <div class="col-6"><strong>Phone:</strong> {{ selected_resume.candidate_phone or "Not detected" }}</div>
                <div class="col-6"><strong>Word Count:</strong> {{ selected_resume.word_count }} words</div>
            </div>
            <div class="mb-2 fw-semibold small">Extracted Technical Skills</div>
            <div>
                {% for skill in selected_resume.skills_list %}
                    <span class="skill-badge skill-badge-neutral">{{ skill }}</span>
                {% else %}
                    <span class="text-muted small">No standard technical skills detected.</span>
                {% endfor %}
            </div>
            {% if selected_resume.missing_sections_list %}
            <div class="alert alert-warning mt-3 mb-0 py-2 small">
                <strong>Missing / Incomplete Info:</strong> {{ selected_resume.missing_sections_list|join(", ") }}
            </div>
            {% endif %}
        </div>
    </div>

    <div class="col-lg-6">
        <div class="surface-card p-4 h-100">
            <h5 class="fw-bold mb-3">Recent Activity</h5>
            <div class="list-group list-group-flush">
                {% for item in recent_activity %}
                <a href="{{ item.url }}" class="list-group-item list-group-item-action px-0 d-flex justify-content-between align-items-start">
                    <div>
                        <div class="fw-semibold text-dark">{{ item.title }}</div>
                        <small class="text-muted">{{ item.detail }}</small>
                    </div>
                    <small class="text-muted">{{ item.timestamp.strftime('%b %d, %Y') }}</small>
                </a>
                {% endfor %}
            </div>
        </div>
    </div>
</div>

<!-- Top Recommended Jobs Table -->
<div class="surface-card p-4">
    <div class="d-flex justify-content-between align-items-center mb-3">
        <div>
            <h5 class="fw-bold mb-0">Top Recommended Jobs</h5>
            <small class="text-muted">Ranked dynamically by Cosine Similarity and skill overlap</small>
        </div>
        <a href="{{ url_for('recommendations', resume_id=selected_resume.id) }}" class="btn btn-primary btn-sm">Explore All {{ total_recommendations }} Matches</a>
    </div>
    <div class="table-responsive">
        <table class="table align-middle mb-0">
            <thead>
                <tr>
                    <th>Job Title</th>
                    <th>Company</th>
                    <th>Domain</th>
                    <th>Match Score</th>
                    <th>Matching Skills</th>
                    <th>Action</th>
                </tr>
            </thead>
            <tbody>
                {% for rec in recommendations %}
                <tr>
                    <td class="fw-semibold">{{ rec.job.title }}</td>
                    <td>{{ rec.job.company }}</td>
                    <td><span class="badge bg-light text-dark border">{{ rec.job.domain }}</span></td>
                    <td style="min-width: 150px;">
                        <div class="d-flex align-items-center gap-2">
                            <div class="progress match-progress flex-grow-1">
                                <div class="progress-bar {% if rec.similarity_score >= 60 %}bg-success{% elif rec.similarity_score >= 35 %}bg-primary{% else %}bg-warning{% endif %}"
                                     style="width: {{ rec.similarity_score }}%"></div>
                            </div>
                            <span class="fw-bold small">{{ rec.similarity_score }}%</span>
                        </div>
                    </td>
                    <td>
                        {% for sk in rec.matching_skills_list[:3] %}
                            <span class="skill-badge skill-badge-match">{{ sk }}</span>
                        {% else %}
                            <span class="text-muted small">None</span>
                        {% endfor %}
                    </td>
                    <td>
                        <a href="{{ url_for('job_details', job_id=rec.job.id, resume_id=selected_resume.id) }}" class="btn btn-sm btn-outline-primary">Details</a>
                    </td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
    </div>
</div>
{% endif %}
{% endblock %}

{% block extra_scripts %}
{% if selected_resume %}
<script>
document.addEventListener("DOMContentLoaded", function () {
    const matchCtx = document.getElementById("jobMatchChart");
    if (matchCtx) {
        new Chart(matchCtx, {
            type: "bar",
            data: {
                labels: {{ chart_labels|tojson }},
                datasets: [
                    {
                        label: "Overall Match %",
                        data: {{ chart_scores|tojson }},
                        backgroundColor: "rgba(29, 78, 216, 0.85)",
                        borderRadius: 6
                    },
                    {
                        label: "Skill Overlap %",
                        data: {{ chart_skill_scores|tojson }},
                        backgroundColor: "rgba(16, 185, 129, 0.75)",
                        borderRadius: 6
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: { beginAtZero: true, max: 100, ticks: { callback: v => v + "%" } }
                }
            }
        });
    }

    const compCtx = document.getElementById("completenessChart");
    if (compCtx) {
        const compScore = {{ selected_resume.completeness_score }};
        new Chart(compCtx, {
            type: "doughnut",
            data: {
                labels: ["Present Sections", "Missing Sections"],
                datasets: [{
                    data: [compScore, Math.max(0, 100 - compScore)],
                    backgroundColor: ["#1d4ed8", "#e2e8f0"],
                    borderWidth: 0
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                cutout: "72%",
                plugins: { legend: { position: "bottom" } }
            }
        });
    }
});
</script>
{% endif %}
{% endblock %}
```

### `templates/upload_resume.html`

Drag-and-drop PDF/DOCX upload page and uploaded resumes management table.

```html
{% extends "base.html" %}
{% set show_sidebar = true %}
{% block title %}Upload Resume — TalentMatch AI{% endblock %}

{% block dashboard_content %}
<div class="mb-4">
    <h2 class="fw-bold mb-1">Upload Resume</h2>
    <p class="text-muted mb-0">Upload a PDF or DOCX resume (max 5 MB) for automatic NLP parsing and AI job matching.</p>
</div>

<div class="row g-4">
    <div class="col-lg-5">
        <div class="surface-card p-4">
            <h5 class="fw-bold mb-3">Upload New Resume</h5>
            <form method="POST" action="{{ url_for('upload_resume') }}" enctype="multipart/form-data" class="needs-validation" novalidate>
                {{ form.hidden_tag() }}

                <div id="resumeDropzone" class="upload-dropzone mb-3">
                    <i class="bi bi-cloud-arrow-up display-5 text-primary d-block mb-2"></i>
                    <div class="fw-semibold">Drag & drop your resume here</div>
                    <div class="small text-muted mb-2">or click to browse files (.pdf, .docx up to 5 MB)</div>
                    <div id="selectedFileName" class="small text-muted">No file selected</div>
                </div>

                {{ form.resume_file(id="resumeFileInput", class="form-control d-none", accept=".pdf,.docx", required=true) }}
                {% for err in form.resume_file.errors %}
                    <div class="alert alert-danger py-2 small">{{ err }}</div>
                {% endfor %}

                <div class="d-grid">
                    {{ form.submit(class="btn btn-primary btn-lg") }}
                </div>
            </form>

            <hr class="my-4">
            <div class="small text-muted">
                <div class="fw-semibold text-dark mb-1">What happens after upload?</div>
                <ul class="ps-3 mb-0">
                    <li>Text is extracted cleanly from PDF or DOCX tables/paragraphs.</li>
                    <li>Contact info, education, skills, projects, and experience are parsed.</li>
                    <li>TF-IDF & Cosine Similarity immediately rank all active jobs.</li>
                </ul>
            </div>
        </div>
    </div>

    <div class="col-lg-7">
        <div class="surface-card p-4 h-100">
            <h5 class="fw-bold mb-3">Your Uploaded Resumes ({{ resumes|length }})</h5>
            {% if resumes %}
            <div class="table-responsive">
                <table class="table align-middle mb-0">
                    <thead>
                        <tr>
                            <th>Filename</th>
                            <th>Type / Size</th>
                            <th>Skills</th>
                            <th>Completeness</th>
                            <th>Actions</th>
                        </tr>
                    </thead>
                    <tbody>
                        {% for res in resumes %}
                        <tr>
                            <td>
                                <div class="fw-semibold">{{ res.original_filename }}</div>
                                <small class="text-muted">{{ res.uploaded_at.strftime('%Y-%m-%d %H:%M') }} UTC</small>
                            </td>
                            <td>
                                <span class="badge bg-light text-dark border">{{ res.file_type|upper }}</span>
                                <small class="text-muted d-block">{{ res.file_size_kb }} KB</small>
                            </td>
                            <td><span class="badge bg-primary-subtle text-primary">{{ res.skills_list|length }} skills</span></td>
                            <td>{{ res.completeness_score }}%</td>
                            <td>
                                <div class="d-flex gap-1 flex-wrap">
                                    <a href="{{ url_for('resume_analysis', resume_id=res.id) }}" class="btn btn-sm btn-outline-primary" title="View Analysis">
                                        <i class="bi bi-eye"></i>
                                    </a>
                                    <a href="{{ url_for('recommendations', resume_id=res.id) }}" class="btn btn-sm btn-outline-success" title="Job Matches">
                                        <i class="bi bi-stars"></i>
                                    </a>
                                    <form method="POST" action="{{ url_for('delete_resume', resume_id=res.id) }}" onsubmit="return confirm('Delete this resume and its recommendations?');">
                                        <input type="hidden" name="csrf_token" value="{{ csrf_token() }}">
                                        <button type="submit" class="btn btn-sm btn-outline-danger" title="Delete Resume">
                                            <i class="bi bi-trash"></i>
                                        </button>
                                    </form>
                                </div>
                            </td>
                        </tr>
                        {% endfor %}
                    </tbody>
                </table>
            </div>
            {% else %}
            <div class="text-center py-5 text-muted">
                <i class="bi bi-inbox fs-1 d-block mb-2"></i>
                You haven't uploaded any resumes yet. Use the form on the left to get started.
            </div>
            {% endif %}
        </div>
    </div>
</div>
{% endblock %}
```

### `templates/resume_analysis.html`

Detailed AI resume analysis report: extracted profile, completeness score, missing sections, TF-IDF top keywords chart, skills, education, experience, projects, certifications, and raw text toggle.

```html
{% extends "base.html" %}
{% set show_sidebar = true %}
{% block title %}Resume Analysis Report — TalentMatch AI{% endblock %}

{% block dashboard_content %}
<div class="d-flex flex-column flex-md-row justify-content-between align-items-md-center mb-4 gap-3">
    <div>
        <h2 class="fw-bold mb-1">AI Resume Analysis Report</h2>
        <p class="text-muted mb-0">
            File: <strong>{{ resume.original_filename }}</strong> ({{ resume.file_type|upper }}, {{ resume.file_size_kb }} KB, {{ resume.word_count }} words)
        </p>
    </div>
    <div class="d-flex gap-2 align-items-center">
        {% if resumes|length > 1 %}
        <select class="form-select form-select-sm" onchange="if(this.value) window.location.href=this.value;">
            {% for r in resumes %}
            <option value="{{ url_for('resume_analysis', resume_id=r.id) }}" {% if r.id == resume.id %}selected{% endif %}>
                {{ r.original_filename }}
            </option>
            {% endfor %}
        </select>
        {% endif %}
        <a href="{{ url_for('recommendations', resume_id=resume.id) }}" class="btn btn-primary btn-sm px-3">
            <i class="bi bi-stars me-1"></i>View Job Matches
        </a>
    </div>
</div>

<!-- Profile & Completeness -->
<div class="row g-4 mb-4">
    <div class="col-lg-5">
        <div class="surface-card p-4 h-100">
            <h5 class="fw-bold mb-3"><i class="bi bi-person-badge text-primary me-2"></i>Extracted Candidate Profile</h5>
            <ul class="list-group list-group-flush mb-3">
                <li class="list-group-item px-0 d-flex justify-content-between">
                    <span class="text-muted">Candidate Name</span>
                    <span class="fw-semibold">{{ resume.candidate_name or "Not Detected" }}</span>
                </li>
                <li class="list-group-item px-0 d-flex justify-content-between">
                    <span class="text-muted">Email Address</span>
                    <span class="fw-semibold">{{ resume.candidate_email or "Not Detected" }}</span>
                </li>
                <li class="list-group-item px-0 d-flex justify-content-between">
                    <span class="text-muted">Phone Number</span>
                    <span class="fw-semibold">{{ resume.candidate_phone or "Not Detected" }}</span>
                </li>
            </ul>

            <div class="mb-2 d-flex justify-content-between small fw-semibold">
                <span>Resume Completeness Score</span>
                <span>{{ resume.completeness_score }}%</span>
            </div>
            <div class="progress match-progress mb-3">
                <div class="progress-bar {% if resume.completeness_score >= 75 %}bg-success{% elif resume.completeness_score >= 50 %}bg-primary{% else %}bg-warning{% endif %}"
                     style="width: {{ resume.completeness_score }}%"></div>
            </div>

            {% if resume.missing_sections_list %}
            <div class="alert alert-warning mb-0 small">
                <strong><i class="bi bi-exclamation-triangle me-1"></i>Missing / Undetected Information:</strong>
                <ul class="mb-0 mt-1 ps-3">
                    {% for item in resume.missing_sections_list %}
                    <li>{{ item }}</li>
                    {% endfor %}
                </ul>
            </div>
            {% else %}
            <div class="alert alert-success mb-0 small">
                <i class="bi bi-check-circle-fill me-1"></i>All key resume sections and contact details were detected!
            </div>
            {% endif %}
        </div>
    </div>

    <div class="col-lg-7">
        <div class="surface-card p-4 h-100">
            <h5 class="fw-bold mb-1"><i class="bi bi-bar-chart text-primary me-2"></i>TF-IDF Top Keywords</h5>
            <p class="text-muted small mb-3">Highest weighted terms extracted after tokenization, normalization, and stopword removal.</p>
            <div style="height: 240px;">
                <canvas id="tfidfKeywordsChart"></canvas>
            </div>
        </div>
    </div>
</div>

<!-- Extracted Skills -->
<div class="surface-card p-4 mb-4">
    <h5 class="fw-bold mb-3"><i class="bi bi-cpu text-primary me-2"></i>Identified Technical & Domain Skills ({{ resume.skills_list|length }})</h5>
    <div>
        {% for skill in resume.skills_list %}
            <span class="skill-badge skill-badge-neutral">{{ skill }}</span>
        {% else %}
            <p class="text-muted mb-0">No recognized technical skills were found in the document.</p>
        {% endfor %}
    </div>
</div>

<!-- Parsed Sections Grid -->
<div class="row g-4 mb-4">
    <div class="col-md-6">
        <div class="surface-card p-4 h-100">
            <h5 class="fw-bold mb-3"><i class="bi bi-mortarboard text-primary me-2"></i>Education</h5>
            {% if resume.education_list %}
                <ul class="small mb-0 ps-3">
                    {% for edu in resume.education_list %}
                    <li class="mb-2">{{ edu }}</li>
                    {% endfor %}
                </ul>
            {% else %}
                <p class="text-muted small mb-0">No education section detected.</p>
            {% endif %}
        </div>
    </div>
    <div class="col-md-6">
        <div class="surface-card p-4 h-100">
            <h5 class="fw-bold mb-3"><i class="bi bi-briefcase text-primary me-2"></i>Work Experience</h5>
            {% if resume.experience_list %}
                <ul class="small mb-0 ps-3">
                    {% for exp in resume.experience_list %}
                    <li class="mb-2">{{ exp }}</li>
                    {% endfor %}
                </ul>
            {% else %}
                <p class="text-muted small mb-0">No work experience lines detected.</p>
            {% endif %}
        </div>
    </div>
    <div class="col-md-6">
        <div class="surface-card p-4 h-100">
            <h5 class="fw-bold mb-3"><i class="bi bi-kanban text-primary me-2"></i>Projects</h5>
            {% if resume.projects_list %}
                <ul class="small mb-0 ps-3">
                    {% for proj in resume.projects_list %}
                    <li class="mb-2">{{ proj }}</li>
                    {% endfor %}
                </ul>
            {% else %}
                <p class="text-muted small mb-0">No projects section detected.</p>
            {% endif %}
        </div>
    </div>
    <div class="col-md-6">
        <div class="surface-card p-4 h-100">
            <h5 class="fw-bold mb-3"><i class="bi bi-award text-primary me-2"></i>Certifications</h5>
            {% if resume.certifications_list %}
                <ul class="small mb-0 ps-3">
                    {% for cert in resume.certifications_list %}
                    <li class="mb-2">{{ cert }}</li>
                    {% endfor %}
                </ul>
            {% else %}
                <p class="text-muted small mb-0">No certifications detected.</p>
            {% endif %}
        </div>
    </div>
</div>

<!-- Extracted Raw Text Preview -->
<div class="surface-card p-4">
    <div class="d-flex justify-content-between align-items-center">
        <h5 class="fw-bold mb-0"><i class="bi bi-code-square text-primary me-2"></i>Extracted Resume Text</h5>
        <button class="btn btn-sm btn-outline-secondary" type="button" data-bs-toggle="collapse" data-bs-target="#rawTextCollapse">
            Toggle Full Text
        </button>
    </div>
    <div class="collapse mt-3" id="rawTextCollapse">
        <pre class="bg-light p-3 rounded-3 border small mb-0" style="max-height: 360px; overflow-y: auto; white-space: pre-wrap;">{{ resume.raw_text }}</pre>
    </div>
</div>
{% endblock %}

{% block extra_scripts %}
<script>
document.addEventListener("DOMContentLoaded", function () {
    const ctx = document.getElementById("tfidfKeywordsChart");
    if (ctx) {
        new Chart(ctx, {
            type: "bar",
            data: {
                labels: {{ keyword_labels|tojson }},
                datasets: [{
                    label: "TF-IDF Weight (x100)",
                    data: {{ keyword_scores|tojson }},
                    backgroundColor: "rgba(29, 78, 216, 0.8)",
                    borderRadius: 5
                }]
            },
            options: {
                indexAxis: "y",
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: { x: { beginAtZero: true } }
            }
        });
    }
});
</script>
{% endblock %}
```

### `templates/recommendations.html`

Ranked job recommendations with domain/type/score/search filters, recalculate button, and matching vs missing skills.

```html
{% extends "base.html" %}
{% set show_sidebar = true %}
{% block title %}Job Recommendations — TalentMatch AI{% endblock %}

{% block dashboard_content %}
<div class="d-flex flex-column flex-md-row justify-content-between align-items-md-center mb-3 gap-3">
    <div>
        <h2 class="fw-bold mb-1">AI Job Recommendations</h2>
        <p class="text-muted mb-0">Ranked matches for <strong>{{ resume.original_filename }}</strong> ({{ resume.skills_list|length }} skills detected)</p>
    </div>
    <div class="d-flex gap-2 flex-wrap">
        {% if resumes|length > 1 %}
        <select class="form-select form-select-sm" style="width: auto;" onchange="if(this.value) window.location.href=this.value;">
            {% for r in resumes %}
            <option value="{{ url_for('recommendations', resume_id=r.id) }}" {% if r.id == resume.id %}selected{% endif %}>
                {{ r.original_filename }}
            </option>
            {% endfor %}
        </select>
        {% endif %}
        <form method="POST" action="{{ url_for('refresh_recommendations', resume_id=resume.id) }}">
            <input type="hidden" name="csrf_token" value="{{ csrf_token() }}">
            <button type="submit" class="btn btn-outline-primary btn-sm">
                <i class="bi bi-arrow-clockwise me-1"></i>Recalculate Matches
            </button>
        </form>
    </div>
</div>

<!-- Ethical AI Transparency Notice -->
<div class="alert alert-info small d-flex align-items-start gap-2 mb-4">
    <i class="bi bi-info-circle-fill fs-5 mt-1"></i>
    <div>
        <strong>How scores work:</strong> Matching percentages combine <strong>TF-IDF Cosine Similarity (50%)</strong> and
        <strong>Required Skill Overlap (50%)</strong>. Scores indicate <em>text and keyword similarity</em>—not guaranteed job suitability.
        Personal identifiers and protected attributes are never used as ranking factors.
    </div>
</div>

<!-- Filters -->
<div class="surface-card p-3 mb-4">
    <form method="GET" action="{{ url_for('recommendations', resume_id=resume.id) }}" class="row g-2 align-items-end">
        <div class="col-md-4">
            <label class="form-label small fw-semibold mb-1">Search</label>
            <input type="text" name="q" value="{{ search_query }}" class="form-control form-control-sm" placeholder="Title, company, skill, location...">
        </div>
        <div class="col-md-3">
            <label class="form-label small fw-semibold mb-1">Domain</label>
            <select name="domain" class="form-select form-select-sm">
                <option value="">All Domains</option>
                {% for d in domains %}
                <option value="{{ d }}" {% if d == selected_domain %}selected{% endif %}>{{ d }}</option>
                {% endfor %}
            </select>
        </div>
        <div class="col-md-2">
            <label class="form-label small fw-semibold mb-1">Type</label>
            <select name="employment_type" class="form-select form-select-sm">
                <option value="">All Types</option>
                {% for t in employment_types %}
                <option value="{{ t }}" {% if t == selected_type %}selected{% endif %}>{{ t }}</option>
                {% endfor %}
            </select>
        </div>
        <div class="col-md-2">
            <label class="form-label small fw-semibold mb-1">Min Score %</label>
            <select name="min_score" class="form-select form-select-sm">
                <option value="0" {% if min_score == 0 %}selected{% endif %}>Any Score</option>
                <option value="25" {% if min_score == 25 %}selected{% endif %}>25%+</option>
                <option value="40" {% if min_score == 40 %}selected{% endif %}>40%+</option>
                <option value="60" {% if min_score == 60 %}selected{% endif %}>60%+</option>
            </select>
        </div>
        <div class="col-md-1 d-grid">
            <button type="submit" class="btn btn-primary btn-sm">Filter</button>
        </div>
    </form>
</div>

<!-- Ranked Job List -->
{% if recommendations %}
<div class="row g-3">
    {% for rec in recommendations %}
    <div class="col-12">
        <div class="surface-card p-4">
            <div class="row align-items-center g-3">
                <div class="col-lg-7">
                    <div class="d-flex flex-wrap gap-2 mb-2">
                        <span class="badge bg-primary-subtle text-primary">{{ rec.job.domain }}</span>
                        <span class="badge bg-light text-dark border">{{ rec.job.employment_type }}</span>
                        <span class="badge bg-light text-dark border"><i class="bi bi-clock me-1"></i>{{ rec.job.experience_required }}</span>
                    </div>
                    <h4 class="fw-bold mb-1">
                        <a href="{{ url_for('job_details', job_id=rec.job.id, resume_id=resume.id) }}" class="text-decoration-none text-dark">
                            {{ rec.job.title }}
                        </a>
                    </h4>
                    <div class="text-muted small mb-2">
                        <i class="bi bi-building me-1"></i>{{ rec.job.company }} &bull;
                        <i class="bi bi-geo-alt me-1"></i>{{ rec.job.location }}
                        {% if rec.job.salary_range %} &bull; <i class="bi bi-cash me-1"></i>{{ rec.job.salary_range }}{% endif %}
                    </div>
                    <p class="text-muted small mb-3">{{ rec.job.description[:190] }}...</p>

                    <div class="small mb-1">
                        <strong class="text-success">Matching Skills:</strong>
                        {% for s in rec.matching_skills_list %}
                            <span class="skill-badge skill-badge-match">{{ s }}</span>
                        {% else %}
                            <span class="text-muted">None</span>
                        {% endfor %}
                    </div>
                    <div class="small">
                        <strong class="text-warning-emphasis">Missing Skills:</strong>
                        {% for s in rec.missing_skills_list %}
                            <span class="skill-badge skill-badge-missing">{{ s }}</span>
                        {% else %}
                            <span class="text-success">All required skills matched!</span>
                        {% endfor %}
                    </div>
                </div>

                <div class="col-lg-5 border-lg-start ps-lg-4">
                    <div class="d-flex justify-content-between align-items-baseline mb-1">
                        <span class="fw-semibold">Overall Match Score</span>
                        <span class="fs-3 fw-bold {% if rec.similarity_score >= 60 %}text-success{% elif rec.similarity_score >= 35 %}text-primary{% else %}text-warning-emphasis{% endif %}">
                            {{ rec.similarity_score }}%
                        </span>
                    </div>
                    <div class="progress match-progress mb-3">
                        <div class="progress-bar {% if rec.similarity_score >= 60 %}bg-success{% elif rec.similarity_score >= 35 %}bg-primary{% else %}bg-warning{% endif %}"
                             style="width: {{ rec.similarity_score }}%"></div>
                    </div>

                    <div class="row g-2 small text-muted mb-3">
                        <div class="col-6">
                            <div class="p-2 rounded bg-light border text-center">
                                <div class="fw-bold text-dark">{{ rec.tfidf_score }}%</div>
                                <div>TF-IDF Similarity</div>
                            </div>
                        </div>
                        <div class="col-6">
                            <div class="p-2 rounded bg-light border text-center">
                                <div class="fw-bold text-dark">{{ rec.skill_match_score }}%</div>
                                <div>Skill Overlap</div>
                            </div>
                        </div>
                    </div>

                    <a href="{{ url_for('job_details', job_id=rec.job.id, resume_id=resume.id) }}" class="btn btn-primary w-100">
                        View Full Job Details <i class="bi bi-arrow-right ms-1"></i>
                    </a>
                </div>
            </div>
        </div>
    </div>
    {% endfor %}
</div>
{% else %}
<div class="surface-card p-5 text-center text-muted">
    <i class="bi bi-search fs-1 d-block mb-2"></i>
    No job recommendations matched your selected filters. Try clearing filters or lowering the minimum score.
</div>
{% endif %}
{% endblock %}
```

### `templates/job_details.html`

Job details page wrapper for authenticated sidebar or public container view.

```html
{% extends "base.html" %}
{% set show_sidebar = current_user.is_authenticated %}
{% block title %}{{ job.title }} — Job Details{% endblock %}

{% block dashboard_content %}
    {% include "_job_details_body.html" %}
{% endblock %}

{% block content %}
<div class="container py-4">
    {% include "_job_details_body.html" %}
</div>
{% endblock %}
```

### `templates/_job_details_body.html`

Job description, required skills, and personalized match breakdown partial.

```html
<div class="mb-3">
    {% if current_user.is_authenticated and resume %}
    <a href="{{ url_for('recommendations', resume_id=resume.id) }}" class="btn btn-sm btn-outline-secondary">
        <i class="bi bi-arrow-left me-1"></i>Back to Recommendations
    </a>
    {% else %}
    <a href="{{ url_for('index') }}" class="btn btn-sm btn-outline-secondary">
        <i class="bi bi-arrow-left me-1"></i>Back to Home
    </a>
    {% endif %}
</div>

<div class="row g-4">
    <div class="col-lg-8">
        <div class="surface-card p-4 p-md-5">
            <div class="d-flex flex-wrap gap-2 mb-3">
                <span class="badge bg-primary-subtle text-primary">{{ job.domain }}</span>
                <span class="badge bg-light text-dark border">{{ job.employment_type }}</span>
                {% if not job.is_active %}<span class="badge bg-danger">Inactive</span>{% endif %}
            </div>
            <h2 class="fw-bold mb-2">{{ job.title }}</h2>
            <div class="text-muted mb-4">
                <span class="me-3"><i class="bi bi-building me-1"></i>{{ job.company }}</span>
                <span class="me-3"><i class="bi bi-geo-alt me-1"></i>{{ job.location }}</span>
                <span class="me-3"><i class="bi bi-briefcase me-1"></i>{{ job.experience_required }}</span>
                {% if job.salary_range %}<span><i class="bi bi-cash-stack me-1"></i>{{ job.salary_range }}</span>{% endif %}
            </div>

            <h5 class="fw-bold mb-2">Job Description</h5>
            <p class="text-secondary lh-lg mb-4">{{ job.description }}</p>

            <h5 class="fw-bold mb-2">Required Skills</h5>
            <div>
                {% for skill in job.required_skills_list %}
                    <span class="skill-badge skill-badge-neutral">{{ skill }}</span>
                {% endfor %}
            </div>
        </div>
    </div>

    <div class="col-lg-4">
        <div class="surface-card p-4">
            <h5 class="fw-bold mb-3"><i class="bi bi-stars text-primary me-2"></i>Your Match Breakdown</h5>
            {% if current_user.is_authenticated and recommendation %}
                <div class="text-center p-3 rounded-3 bg-light border mb-3">
                    <div class="small text-muted">Overall Match Score</div>
                    <div class="display-5 fw-bold text-primary">{{ recommendation.similarity_score }}%</div>
                    <div class="small text-muted">Resume: {{ resume.original_filename }}</div>
                </div>
                <div class="mb-3">
                    <div class="d-flex justify-content-between small mb-1">
                        <span>TF-IDF Cosine Similarity</span>
                        <strong>{{ recommendation.tfidf_score }}%</strong>
                    </div>
                    <div class="progress match-progress mb-2">
                        <div class="progress-bar bg-primary" style="width: {{ recommendation.tfidf_score }}%"></div>
                    </div>
                    <div class="d-flex justify-content-between small mb-1">
                        <span>Required Skill Overlap</span>
                        <strong>{{ recommendation.skill_match_score }}%</strong>
                    </div>
                    <div class="progress match-progress">
                        <div class="progress-bar bg-success" style="width: {{ recommendation.skill_match_score }}%"></div>
                    </div>
                </div>
                <div class="mb-3">
                    <div class="small fw-semibold text-success mb-1">Matching Skills</div>
                    {% for s in recommendation.matching_skills_list %}
                        <span class="skill-badge skill-badge-match">{{ s }}</span>
                    {% else %}
                        <span class="text-muted small">None detected</span>
                    {% endfor %}
                </div>
                <div class="mb-3">
                    <div class="small fw-semibold text-warning-emphasis mb-1">Missing Skills to Develop</div>
                    {% for s in recommendation.missing_skills_list %}
                        <span class="skill-badge skill-badge-missing">{{ s }}</span>
                    {% else %}
                        <span class="text-success small">No skill gaps detected!</span>
                    {% endfor %}
                </div>
                <div class="small text-muted border-top pt-2">
                    Note: Scores reflect text similarity and keyword overlap, not guaranteed suitability.
                </div>
            {% elif current_user.is_authenticated %}
                <p class="text-muted small">Upload a resume to calculate your personalized match score for this role.</p>
                <a href="{{ url_for('upload_resume') }}" class="btn btn-primary w-100">Upload Resume</a>
            {% else %}
                <p class="text-muted small">Sign in and upload your resume to see how well your skills match this opening.</p>
                <a href="{{ url_for('login') }}" class="btn btn-primary w-100 mb-2">Sign In</a>
                <a href="{{ url_for('register') }}" class="btn btn-outline-primary w-100">Create Account</a>
            {% endif %}
        </div>
    </div>
</div>
```

### `templates/admin_dashboard.html`

Admin analytics dashboard with domain distribution chart and tabs for users, resumes, and match results.

```html
{% extends "base.html" %}
{% set show_sidebar = true %}
{% block title %}Admin Dashboard — TalentMatch AI{% endblock %}

{% block dashboard_content %}
<div class="d-flex flex-column flex-md-row justify-content-between align-items-md-center mb-4 gap-3">
    <div>
        <h2 class="fw-bold mb-1">Admin Dashboard</h2>
        <p class="text-muted mb-0">Monitor registered candidates, uploaded resumes, active jobs, and AI matching outcomes.</p>
    </div>
    <a href="{{ url_for('manage_jobs') }}" class="btn btn-primary btn-sm px-3">
        <i class="bi bi-plus-circle me-1"></i>Manage & Add Jobs
    </a>
</div>

<!-- Admin KPIs -->
<div class="row g-3 mb-4">
    <div class="col-sm-6 col-xl-3">
        <div class="stat-card">
            <div class="text-muted small">Registered Users</div>
            <div class="fs-2 fw-bold mt-1">{{ total_users }}</div>
        </div>
    </div>
    <div class="col-sm-6 col-xl-3">
        <div class="stat-card">
            <div class="text-muted small">Uploaded Resumes</div>
            <div class="fs-2 fw-bold text-primary mt-1">{{ total_resumes }}</div>
        </div>
    </div>
    <div class="col-sm-6 col-xl-3">
        <div class="stat-card">
            <div class="text-muted small">Jobs (Active / Total)</div>
            <div class="fs-2 fw-bold text-success mt-1">{{ active_jobs }} / {{ total_jobs }}</div>
        </div>
    </div>
    <div class="col-sm-6 col-xl-3">
        <div class="stat-card">
            <div class="text-muted small">Match Records (Avg)</div>
            <div class="fs-2 fw-bold mt-1">{{ total_recommendations }} <small class="fs-6 text-muted">({{ avg_match }}%)</small></div>
        </div>
    </div>
</div>

<!-- Jobs by Domain Chart -->
<div class="surface-card p-4 mb-4">
    <h5 class="fw-bold mb-3">Job Distribution by Domain</h5>
    <div style="height: 240px;">
        <canvas id="domainChart"></canvas>
    </div>
</div>

<!-- Tabs for Users, Resumes, and Match Results -->
<ul class="nav nav-tabs mb-3" id="adminTabs" role="tablist">
    <li class="nav-item" role="presentation">
        <button class="nav-link active" data-bs-toggle="tab" data-bs-target="#tab-users" type="button">Users ({{ users|length }})</button>
    </li>
    <li class="nav-item" role="presentation">
        <button class="nav-link" data-bs-toggle="tab" data-bs-target="#tab-resumes" type="button">Resumes ({{ resumes|length }})</button>
    </li>
    <li class="nav-item" role="presentation">
        <button class="nav-link" data-bs-toggle="tab" data-bs-target="#tab-matches" type="button">Matching Results ({{ top_matches|length }})</button>
    </li>
</ul>

<div class="tab-content">
    <!-- Users Tab -->
    <div class="tab-pane fade show active" id="tab-users">
        <div class="surface-card p-3">
            <div class="table-responsive">
                <table class="table align-middle mb-0">
                    <thead>
                        <tr>
                            <th>Name</th>
                            <th>Email</th>
                            <th>Role</th>
                            <th>Resumes</th>
                            <th>Status</th>
                            <th>Joined</th>
                            <th>Action</th>
                        </tr>
                    </thead>
                    <tbody>
                        {% for u in users %}
                        <tr>
                            <td class="fw-semibold">{{ u.full_name }}</td>
                            <td>{{ u.email }}</td>
                            <td><span class="badge {% if u.is_admin %}bg-primary{% else %}bg-light text-dark border{% endif %}">{{ u.role }}</span></td>
                            <td>{{ u.resumes|length }}</td>
                            <td>
                                {% if u.is_active %}
                                    <span class="badge bg-success-subtle text-success">Active</span>
                                {% else %}
                                    <span class="badge bg-danger-subtle text-danger">Inactive</span>
                                {% endif %}
                            </td>
                            <td class="small text-muted">{{ u.created_at.strftime('%Y-%m-%d') }}</td>
                            <td>
                                {% if u.id != current_user.id %}
                                <form method="POST" action="{{ url_for('toggle_user_status', user_id=u.id) }}">
                                    <input type="hidden" name="csrf_token" value="{{ csrf_token() }}">
                                    <button type="submit" class="btn btn-sm btn-outline-secondary">
                                        {{ "Deactivate" if u.is_active else "Activate" }}
                                    </button>
                                </form>
                                {% else %}
                                <span class="text-muted small">Current Admin</span>
                                {% endif %}
                            </td>
                        </tr>
                        {% endfor %}
                    </tbody>
                </table>
            </div>
        </div>
    </div>

    <!-- Resumes Tab -->
    <div class="tab-pane fade" id="tab-resumes">
        <div class="surface-card p-3">
            <div class="table-responsive">
                <table class="table align-middle mb-0">
                    <thead>
                        <tr>
                            <th>File</th>
                            <th>Account Owner</th>
                            <th>Detected Candidate</th>
                            <th>Skills</th>
                            <th>Completeness</th>
                            <th>Actions</th>
                        </tr>
                    </thead>
                    <tbody>
                        {% for r in resumes %}
                        <tr>
                            <td class="fw-semibold">{{ r.original_filename }}</td>
                            <td>{{ r.user.email }}</td>
                            <td>{{ r.candidate_name or "N/A" }}</td>
                            <td>{{ r.skills_list|length }}</td>
                            <td>{{ r.completeness_score }}%</td>
                            <td class="d-flex gap-1">
                                <a href="{{ url_for('resume_analysis', resume_id=r.id) }}" class="btn btn-sm btn-outline-primary">Analysis</a>
                                <form method="POST" action="{{ url_for('delete_resume', resume_id=r.id) }}" onsubmit="return confirm('Delete this resume?');">
                                    <input type="hidden" name="csrf_token" value="{{ csrf_token() }}">
                                    <button type="submit" class="btn btn-sm btn-outline-danger">Delete</button>
                                </form>
                            </td>
                        </tr>
                        {% else %}
                        <tr><td colspan="6" class="text-center text-muted py-4">No resumes uploaded yet.</td></tr>
                        {% endfor %}
                    </tbody>
                </table>
            </div>
        </div>
    </div>

    <!-- Matching Results Tab -->
    <div class="tab-pane fade" id="tab-matches">
        <div class="surface-card p-3">
            <div class="table-responsive">
                <table class="table align-middle mb-0">
                    <thead>
                        <tr>
                            <th>Candidate</th>
                            <th>Resume</th>
                            <th>Job Title</th>
                            <th>Company</th>
                            <th>Overall %</th>
                            <th>TF-IDF %</th>
                            <th>Skill %</th>
                        </tr>
                    </thead>
                    <tbody>
                        {% for m in top_matches %}
                        <tr>
                            <td>{{ m.resume.user.full_name }}</td>
                            <td class="small text-muted">{{ m.resume.original_filename }}</td>
                            <td class="fw-semibold">{{ m.job.title }}</td>
                            <td>{{ m.job.company }}</td>
                            <td><span class="badge bg-primary">{{ m.similarity_score }}%</span></td>
                            <td>{{ m.tfidf_score }}%</td>
                            <td>{{ m.skill_match_score }}%</td>
                        </tr>
                        {% else %}
                        <tr><td colspan="7" class="text-center text-muted py-4">No matching records generated yet.</td></tr>
                        {% endfor %}
                    </tbody>
                </table>
            </div>
        </div>
    </div>
</div>
{% endblock %}

{% block extra_scripts %}
<script>
document.addEventListener("DOMContentLoaded", function () {
    const ctx = document.getElementById("domainChart");
    if (ctx) {
        new Chart(ctx, {
            type: "bar",
            data: {
                labels: {{ domain_labels|tojson }},
                datasets: [{
                    label: "Jobs",
                    data: {{ domain_values|tojson }},
                    backgroundColor: "rgba(29, 78, 216, 0.85)",
                    borderRadius: 6
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: { y: { beginAtZero: true, ticks: { stepSize: 1 } } }
            }
        });
    }
});
</script>
{% endblock %}
```

### `templates/manage_jobs.html`

Admin CRUD page to create, edit, search, activate/deactivate, and delete job postings.

```html
{% extends "base.html" %}
{% set show_sidebar = true %}
{% block title %}Manage Jobs — TalentMatch AI{% endblock %}

{% block dashboard_content %}
<div class="d-flex flex-column flex-md-row justify-content-between align-items-md-center mb-4 gap-3">
    <div>
        <h2 class="fw-bold mb-1">Manage Job Opportunities</h2>
        <p class="text-muted mb-0">Add, edit, activate, or delete job postings. Candidate match scores recalculate automatically.</p>
    </div>
    <a href="{{ url_for('admin_dashboard') }}" class="btn btn-outline-secondary btn-sm">
        <i class="bi bi-arrow-left me-1"></i>Admin Dashboard
    </a>
</div>

<div class="row g-4">
    <!-- Add / Edit Job Form -->
    <div class="col-lg-5">
        <div class="surface-card p-4">
            <div class="d-flex justify-content-between align-items-center mb-3">
                <h5 class="fw-bold mb-0">
                    {% if editing_job %}Edit Job #{{ editing_job.id }}{% else %}Add New Job{% endif %}
                </h5>
                {% if editing_job %}
                    <a href="{{ url_for('manage_jobs') }}" class="btn btn-sm btn-outline-secondary">Cancel Edit</a>
                {% endif %}
            </div>

            <form method="POST" action="{{ url_for('manage_jobs') }}" class="needs-validation" novalidate>
                {{ form.hidden_tag() }}
                {% if editing_job %}
                    <input type="hidden" name="job_id" value="{{ editing_job.id }}">
                {% endif %}

                <div class="mb-2">
                    <label class="form-label small fw-semibold" for="{{ form.title.id }}">Job Title</label>
                    {{ form.title(class="form-control form-control-sm", required=true) }}
                    {% for err in form.title.errors %}<div class="text-danger small">{{ err }}</div>{% endfor %}
                </div>

                <div class="row g-2 mb-2">
                    <div class="col-6">
                        <label class="form-label small fw-semibold" for="{{ form.company.id }}">Company</label>
                        {{ form.company(class="form-control form-control-sm", required=true) }}
                        {% for err in form.company.errors %}<div class="text-danger small">{{ err }}</div>{% endfor %}
                    </div>
                    <div class="col-6">
                        <label class="form-label small fw-semibold" for="{{ form.location.id }}">Location</label>
                        {{ form.location(class="form-control form-control-sm", required=true) }}
                        {% for err in form.location.errors %}<div class="text-danger small">{{ err }}</div>{% endfor %}
                    </div>
                </div>

                <div class="row g-2 mb-2">
                    <div class="col-6">
                        <label class="form-label small fw-semibold" for="{{ form.domain.id }}">Domain</label>
                        {{ form.domain(class="form-select form-select-sm") }}
                    </div>
                    <div class="col-6">
                        <label class="form-label small fw-semibold" for="{{ form.employment_type.id }}">Type</label>
                        {{ form.employment_type(class="form-select form-select-sm") }}
                    </div>
                </div>

                <div class="row g-2 mb-2">
                    <div class="col-6">
                        <label class="form-label small fw-semibold" for="{{ form.experience_required.id }}">Experience</label>
                        {{ form.experience_required(class="form-control form-control-sm", placeholder="e.g. 1-3 Years", required=true) }}
                    </div>
                    <div class="col-6">
                        <label class="form-label small fw-semibold" for="{{ form.salary_range.id }}">Salary Range</label>
                        {{ form.salary_range(class="form-control form-control-sm", placeholder="Optional") }}
                    </div>
                </div>

                <div class="mb-2">
                    <label class="form-label small fw-semibold" for="{{ form.required_skills.id }}">Required Skills (comma-separated)</label>
                    {{ form.required_skills(class="form-control form-control-sm", placeholder="Python, Flask, SQL, Docker", required=true) }}
                    {% for err in form.required_skills.errors %}<div class="text-danger small">{{ err }}</div>{% endfor %}
                </div>

                <div class="mb-3">
                    <label class="form-label small fw-semibold" for="{{ form.description.id }}">Job Description</label>
                    {{ form.description(class="form-control form-control-sm", rows=4, required=true) }}
                    {% for err in form.description.errors %}<div class="text-danger small">{{ err }}</div>{% endfor %}
                </div>

                <div class="form-check mb-3">
                    {{ form.is_active(class="form-check-input") }}
                    <label class="form-check-label small" for="{{ form.is_active.id }}">Active Job Posting</label>
                </div>

                <div class="d-grid">
                    {{ form.submit(class="btn btn-primary", value=("Update Job" if editing_job else "Create Job")) }}
                </div>
            </form>
        </div>
    </div>

    <!-- Job Listings Table -->
    <div class="col-lg-7">
        <div class="surface-card p-4">
            <div class="d-flex flex-column flex-sm-row justify-content-between align-items-sm-center gap-2 mb-3">
                <h5 class="fw-bold mb-0">Job Database ({{ jobs|length }})</h5>
                <form method="GET" action="{{ url_for('manage_jobs') }}" class="d-flex gap-2">
                    <input type="text" name="q" value="{{ search_query }}" class="form-control form-control-sm" placeholder="Search jobs...">
                    <button type="submit" class="btn btn-sm btn-outline-primary">Search</button>
                </form>
            </div>

            <div class="table-responsive">
                <table class="table align-middle mb-0">
                    <thead>
                        <tr>
                            <th>Title & Company</th>
                            <th>Domain</th>
                            <th>Skills</th>
                            <th>Status</th>
                            <th>Actions</th>
                        </tr>
                    </thead>
                    <tbody>
                        {% for job in jobs %}
                        <tr>
                            <td>
                                <div class="fw-semibold">{{ job.title }}</div>
                                <small class="text-muted">{{ job.company }} &bull; {{ job.location }}</small>
                            </td>
                            <td><span class="badge bg-light text-dark border">{{ job.domain }}</span></td>
                            <td class="small">{{ job.required_skills_list[:3]|join(", ") }}{% if job.required_skills_list|length > 3 %}...{% endif %}</td>
                            <td>
                                {% if job.is_active %}
                                    <span class="badge bg-success-subtle text-success">Active</span>
                                {% else %}
                                    <span class="badge bg-secondary-subtle text-secondary">Inactive</span>
                                {% endif %}
                            </td>
                            <td>
                                <div class="d-flex gap-1">
                                    <a href="{{ url_for('manage_jobs', edit_id=job.id) }}" class="btn btn-sm btn-outline-primary" title="Edit">
                                        <i class="bi bi-pencil"></i>
                                    </a>
                                    <form method="POST" action="{{ url_for('delete_job', job_id=job.id) }}" onsubmit="return confirm('Delete this job posting?');">
                                        <input type="hidden" name="csrf_token" value="{{ csrf_token() }}">
                                        <button type="submit" class="btn btn-sm btn-outline-danger" title="Delete">
                                            <i class="bi bi-trash"></i>
                                        </button>
                                    </form>
                                </div>
                            </td>
                        </tr>
                        {% else %}
                        <tr><td colspan="5" class="text-center text-muted py-4">No jobs found.</td></tr>
                        {% endfor %}
                    </tbody>
                </table>
            </div>
        </div>
    </div>
</div>
{% endblock %}
```

### `templates/error.html`

Styled error page for 403, 404, and 500 responses.

```html
{% extends "base.html" %}
{% block title %}{{ code }} — {{ title }}{% endblock %}

{% block content %}
<div class="container py-5">
    <div class="row justify-content-center">
        <div class="col-md-7 text-center">
            <div class="surface-card p-5">
                <div class="display-3 fw-bold text-primary mb-2">{{ code }}</div>
                <h3 class="fw-bold mb-2">{{ title }}</h3>
                <p class="text-muted mb-4">{{ message }}</p>
                <a href="{{ url_for('index') }}" class="btn btn-primary px-4">
                    <i class="bi bi-house me-1"></i>Return Home
                </a>
            </div>
        </div>
    </div>
</div>
{% endblock %}
```

## 9. Deployment & Automated Tests

### `gunicorn.conf.py`

Gunicorn production settings tuned for Render (`workers = 1`, `threads = 4`, `timeout = 120`).

```python
import os

bind = f"0.0.0.0:{os.environ.get('PORT', '5000')}"
workers = 1
threads = 4
timeout = 120
keepalive = 5
```

### `Procfile`

Process command for Render/Heroku Gunicorn startup.

```text
web: gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120
```

### `render.yaml`

Render Blueprint definition with build/start commands, health check, and env vars.

```yaml
services:
  - type: web
    name: talentmatch-ai
    runtime: python
    plan: free
    buildCommand: pip install -r requirements.txt
    startCommand: gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120
    healthCheckPath: /health
    envVars:
      - key: PYTHON_VERSION
        value: 3.11.9
      - key: SECRET_KEY
        generateValue: true
      - key: ADMIN_EMAIL
        sync: false
      - key: ADMIN_PASSWORD
        sync: false
      - key: ADMIN_NAME
        value: Platform Administrator
```

### `test_app.py`

End-to-end `unittest` suite testing auth, RBAC, PDF/DOCX upload & parsing, TF-IDF matching, user isolation, and admin CRUD.

```python
import io
import os
import tempfile
import unittest

from docx import Document
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app import create_app
from config import Config
from create_sample_data import create_admin_interactive, seed_jobs
from database import db
from models import Job, Recommendation, Resume, User


class TestConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = False
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"


def _build_sample_pdf_bytes() -> bytes:
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    lines = [
        "Alex Johnson",
        "alex.johnson@example.com | +1 555-234-5678",
        "SUMMARY",
        "Backend Software Engineer specializing in Python, Flask, SQL, and Docker.",
        "TECHNICAL SKILLS",
        "Python, Flask, Django, PostgreSQL, SQL, REST API, Docker, Git, Pytest",
        "WORK EXPERIENCE",
        "Python Backend Developer at TechNova (2022 - 2025)",
        "Built REST APIs in Flask and optimized PostgreSQL queries.",
        "EDUCATION",
        "B.Tech in Computer Science, State University (2018 - 2022)",
        "PROJECTS",
        "Resume Screening API using Scikit-learn and TF-IDF",
        "CERTIFICATIONS",
        "AWS Certified Cloud Practitioner",
    ]
    y = 750
    for line in lines:
        c.drawString(50, y, line)
        y -= 20
    c.save()
    buffer.seek(0)
    return buffer.read()


def _build_sample_docx_bytes() -> bytes:
    doc = Document()
    doc.add_paragraph("Priya Nair")
    doc.add_paragraph("priya.nair@example.com | +91 9876543210")
    doc.add_paragraph("SKILLS")
    doc.add_paragraph("SQL, Python, Pandas, Power BI, Excel, Tableau, Statistics")
    doc.add_paragraph("EDUCATION")
    doc.add_paragraph("B.Sc in Data Science, Metro University (2020 - 2023)")
    # Intentionally omit experience & certifications to verify missing section handling
    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer.read()


class ResumeJobPlatformTests(unittest.TestCase):
    def setUp(self):
        self.temp_uploads = tempfile.mkdtemp()
        TestConfig.UPLOAD_FOLDER = self.temp_uploads
        self.app = create_app(config_class=TestConfig, auto_seed=False)
        self.client = self.app.test_client()
        with self.app.app_context():
            db.create_all()
            seed_jobs()
            create_admin_interactive(
                email="admin@example.com",
                full_name="Test Admin",
                password="AdminPassword123",
            )

    def tearDown(self):
        with self.app.app_context():
            db.session.remove()
            db.drop_all()

    def _register_and_login(self, email="candidate@example.com", password="Password123"):
        self.client.post(
            "/register",
            data={
                "full_name": "Candidate One",
                "email": email,
                "password": password,
                "confirm_password": password,
            },
            follow_redirects=True,
        )
        return self.client.post(
            "/login",
            data={"email": email, "password": password},
            follow_redirects=True,
        )

    def test_public_pages_and_sample_jobs(self):
        resp_health = self.client.get("/health")
        self.assertEqual(resp_health.status_code, 200)

        resp_home = self.client.get("/")
        self.assertEqual(resp_home.status_code, 200)
        self.assertIn(b"TalentMatch", resp_home.data)

        resp_about = self.client.get("/about")
        self.assertEqual(resp_about.status_code, 200)
        self.assertIn(b"Cosine Similarity", resp_about.data)

        with self.app.app_context():
            self.assertGreaterEqual(Job.query.count(), 20)

    def test_auth_and_rbac(self):
        resp = self._register_and_login()
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Candidate Dashboard", resp.data)

        # Candidate must not access admin dashboard
        admin_resp = self.client.get("/admin/dashboard")
        self.assertEqual(admin_resp.status_code, 403)

    def test_pdf_upload_parsing_and_recommendations(self):
        self._register_and_login()
        pdf_bytes = _build_sample_pdf_bytes()
        resp = self.client.post(
            "/upload-resume",
            data={"resume_file": (io.BytesIO(pdf_bytes), "alex_resume.pdf")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"AI Resume Analysis Report", resp.data)
        self.assertIn(b"Python", resp.data)
        self.assertIn(b"Flask", resp.data)

        with self.app.app_context():
            resume = Resume.query.first()
            self.assertIsNotNone(resume)
            self.assertEqual(resume.candidate_email, "alex.johnson@example.com")
            self.assertIn("Python", resume.skills_list)
            self.assertIn("Flask", resume.skills_list)

            recs = (
                Recommendation.query.filter_by(resume_id=resume.id)
                .order_by(Recommendation.similarity_score.desc())
                .all()
            )
            self.assertGreaterEqual(len(recs), 20)
            # Top match for Python/Flask/PostgreSQL/Docker profile should be Python Backend Developer
            self.assertIn("Python", recs[0].job.title)
            self.assertGreater(recs[0].similarity_score, recs[-1].similarity_score)
            top_job_id = recs[0].job.id

        dash_resp = self.client.get("/dashboard")
        self.assertEqual(dash_resp.status_code, 200)
        self.assertIn(b"Candidate Dashboard", dash_resp.data)

        recs_resp = self.client.get("/recommendations")
        self.assertEqual(recs_resp.status_code, 200)
        self.assertIn(b"AI Job Recommendations", recs_resp.data)

        job_resp = self.client.get(f"/jobs/{top_job_id}")
        self.assertEqual(job_resp.status_code, 200)
        self.assertIn(b"Your Match Breakdown", job_resp.data)

    def test_docx_upload_handles_missing_sections(self):
        self._register_and_login(email="priya@example.com")
        docx_bytes = _build_sample_docx_bytes()
        resp = self.client.post(
            "/upload-resume",
            data={"resume_file": (io.BytesIO(docx_bytes), "priya_resume.docx")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        self.assertEqual(resp.status_code, 200)

        with self.app.app_context():
            resume = Resume.query.first()
            self.assertIsNotNone(resume)
            self.assertIn("Power BI", resume.skills_list)
            self.assertIn("Work Experience", resume.missing_sections_list)
            self.assertIn("Certifications", resume.missing_sections_list)

    def test_invalid_file_extension_rejected(self):
        self._register_and_login()
        resp = self.client.post(
            "/upload-resume",
            data={"resume_file": (io.BytesIO(b"hello"), "notes.txt")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Only PDF and DOCX files are allowed", resp.data)

    def test_admin_job_crud_and_user_isolation(self):
        # Candidate 1 uploads a resume
        self._register_and_login(email="c1@example.com")
        self.client.post(
            "/upload-resume",
            data={"resume_file": (io.BytesIO(_build_sample_pdf_bytes()), "c1.pdf")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        with self.app.app_context():
            c1_resume_id = Resume.query.first().id

        self.client.post("/logout", follow_redirects=True)

        # Candidate 2 cannot view Candidate 1's resume analysis
        self._register_and_login(email="c2@example.com")
        forbidden = self.client.get(f"/resume-analysis/{c1_resume_id}")
        self.assertEqual(forbidden.status_code, 403)
        self.client.post("/logout", follow_redirects=True)

        # Admin logs in and creates/edits/deletes a job
        login_admin = self.client.post(
            "/login",
            data={"email": "admin@example.com", "password": "AdminPassword123"},
            follow_redirects=True,
        )
        self.assertEqual(login_admin.status_code, 200)
        self.assertIn(b"Admin Dashboard", login_admin.data)

        create_job = self.client.post(
            "/admin/jobs",
            data={
                "title": "Senior Flask AI Architect",
                "company": "TestCorp",
                "location": "Remote",
                "employment_type": "Remote",
                "experience_required": "3-5 Years",
                "domain": "Python Development",
                "salary_range": "$120,000",
                "required_skills": "Python, Flask, Scikit-learn, Docker",
                "description": "Build and scale Flask microservices and NLP matching engines in Docker.",
                "is_active": "y",
            },
            follow_redirects=True,
        )
        self.assertEqual(create_job.status_code, 200)
        self.assertIn(b"Senior Flask AI Architect", create_job.data)

        with self.app.app_context():
            created = Job.query.filter_by(title="Senior Flask AI Architect").first()
            self.assertIsNotNone(created)
            job_id = created.id

        edit_job = self.client.post(
            "/admin/jobs",
            data={
                "job_id": str(job_id),
                "title": "Principal Flask AI Architect",
                "company": "TestCorp",
                "location": "Remote",
                "employment_type": "Remote",
                "experience_required": "5+ Years",
                "domain": "Python Development",
                "salary_range": "$135,000",
                "required_skills": "Python, Flask, Scikit-learn, Docker",
                "description": "Lead Flask microservices and NLP matching engines in Docker.",
                "is_active": "y",
            },
            follow_redirects=True,
        )
        self.assertEqual(edit_job.status_code, 200)
        self.assertIn(b"Principal Flask AI Architect", edit_job.data)

        del_resp = self.client.post(f"/admin/jobs/{job_id}/delete", follow_redirects=True)
        self.assertEqual(del_resp.status_code, 200)
        with self.app.app_context():
            self.assertIsNone(db.session.get(Job, job_id))


if __name__ == "__main__":
    unittest.main(verbosity=2)
```
