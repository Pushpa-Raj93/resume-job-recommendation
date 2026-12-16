# TalentMatch AI — Resume Screening & Job Recommendation System

A full-stack Python & Flask web application that parses candidate resumes (PDF/DOCX), performs NLP preprocessing and TF-IDF keyword extraction, evaluates skill overlap, and dynamically ranks job recommendations using Cosine Similarity.

---

## Key Features

- **User Authentication & RBAC**: Secure registration, login/logout, Werkzeug password hashing, session management, and strict role-based access control (`candidate` vs `admin`).
- **Resume Upload & Extraction**: Drag-and-drop PDF (`pdfplumber` / `PyPDF2`) and DOCX (`python-docx`) upload with extension validation and a 5 MB file size limit.
- **Resume Parsing & Screening**: Extracts candidate name, email, phone, education, work experience, projects, certifications, and canonical technical skills, while reporting missing sections and a completeness score.
- **AI & NLP Matching Engine**: Cleans and normalizes text, computes TF-IDF vectors (`ngram_range=(1, 2)`), calculates Cosine Similarity, and combines it transparently with required skill overlap (`50% TF-IDF + 50% Skill Overlap`).
- **Candidate Dashboard**: Displays resume counts, active jobs, top match score, extracted skills, recent activity, and interactive Chart.js visualizations.
- **Admin Dashboard & Job Management**: Manage 22+ realistic sample jobs (create, edit, deactivate, delete), inspect registered users, review uploaded resumes, and audit candidate-job match results.

---

## Project Structure

```text
resume-job-recommendation/
├── app.py                     # Flask application factory, routes & RBAC
├── config.py                  # Configuration, upload limits, secret key handling
├── database.py                # SQLAlchemy initialization
├── models.py                  # User, Resume, Job, Recommendation tables
├── forms.py                   # Flask-WTF validation & CSRF forms
├── preprocessing.py           # Text cleaning, tokenization, skill catalog, TF-IDF keywords
├── resume_parser.py           # PDF/DOCX extraction & structured entity parsing
├── matching_engine.py         # TF-IDF Cosine Similarity & skill overlap scoring
├── recommender.py             # Recommendation persistence & filtering
├── create_sample_data.py      # Sample job dataset (22 jobs) & admin CLI utility
├── requirements.txt
├── templates/                 # Jinja2 + Bootstrap 5 responsive UI
├── static/
│   ├── css/style.css
│   ├── js/script.js
│   └── images/
├── uploads/                   # Uploaded resume files (UUID-prefixed)
└── README.md
```

---

## One-Click Launch (Windows)

Double-click **[Start_TalentMatch_AI.bat](Start_TalentMatch_AI.bat)** inside `resume-job-recommendation/`.
It automatically sets up the virtual environment (if needed), starts Flask on `http://127.0.0.1:5000`, and opens your browser as soon as the server is ready.

---

## Setup & Installation

### 1. Navigate to the project directory
```powershell
cd resume-job-recommendation
```

### 2. Create and activate a virtual environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```
*(On macOS/Linux: `source venv/bin/activate`)*

### 3. Install dependencies
```powershell
pip install -r requirements.txt
```

### 4. Initialize Database & Seed Sample Jobs
Sample jobs are automatically seeded on first app launch, or you can run the seeding script manually:
```powershell
python create_sample_data.py --seed-jobs
```

### 5. Create an Admin Account
Run the CLI utility to create an administrator account securely:
```powershell
python create_sample_data.py --create-admin --email admin@example.com --name "Platform Admin"
```
You will be prompted to enter a password (minimum 6 characters).

Alternatively, you can set environment variables `ADMIN_EMAIL` and `ADMIN_PASSWORD` before starting the app.

### 6. Run the Application
```powershell
python app.py
```
Open your browser and visit:
**http://127.0.0.1:5000**

---

## How the AI Algorithms Work

1. **Text Extraction & Section Parsing**: PDFs are parsed with `pdfplumber` (with `PyPDF2` fallback) and DOCX files with `python-docx` (reading both paragraphs and tables). Regular expressions and header matching extract contact fields, education, experience, projects, and certifications.
2. **Preprocessing & Normalization**: Text is lowercased, URLs/emails are stripped (so personal identifiers do not affect ranking), technical tokens (`C++`, `C#`, `.NET`, `Node.js`) are normalized, and English stopwords are removed.
3. **TF-IDF Vectorization**: `TfidfVectorizer` converts the preprocessed resume and active job descriptions into weighted unigram/bigram feature vectors (`sublinear_tf=True`).
4. **Cosine Similarity & Skill Gap Analysis**:
   - `TF-IDF Score (%)` = `cosine_similarity(resume_vector, job_vector) * 100`
   - `Skill Overlap (%)` = `(matched_required_skills / total_required_skills) * 100`
   - `Overall Match (%)` = `0.5 * TF-IDF Score + 0.5 * Skill Overlap`
5. **Responsible AI Notice**: Matching percentages reflect **text and keyword similarity**, not guaranteed job suitability. Protected personal attributes are excluded from the matching vectors and never used as ranking factors.

---

## Testing Instructions

Run the automated end-to-end verification suite (after activating `venv`):
```powershell
python test_app.py
```
The test suite verifies:
- User registration, password hashing, login, and role-based access control (`403` on non-admin access to `/admin/dashboard`).
- PDF and DOCX resume upload, parsing, skill extraction, and missing-section reporting.
- Dynamic TF-IDF + Cosine Similarity scoring and job ranking persistence in SQLite.
- Admin job creation, editing, deletion, and recommendation recalculation.

---

## Deploying to Render

This project includes `Procfile`, `render.yaml`, `.gitignore`, Gunicorn, and PostgreSQL `DATABASE_URL` support for Render deployment:

1. **Push `resume-job-recommendation/` to a GitHub repository** (make sure `venv/`, `instance/`, and `uploads/*` are excluded via `.gitignore`).
2. **Create a New Web Service on Render** (`https://dashboard.render.com`) connected to your GitHub repo:
   - **Root Directory**: leave blank if `app.py` is at the repo root, or set to `resume-job-recommendation` if the parent `RCJR` folder is the repo root.
   - **Runtime**: `Python 3`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120`
   - **Health Check Path**: `/health`
3. **Add Environment Variables** in Render:
   - `PYTHON_VERSION` = `3.11.9`
   - `SECRET_KEY` = *(generate a strong random string)*
   - `ADMIN_EMAIL` = `admin@example.com` *(your chosen admin email)*
   - `ADMIN_PASSWORD` = *(your chosen admin password)*
   - `ADMIN_NAME` = `Platform Administrator`
   - `DATABASE_URL` = *(optional, recommended for persistence: attach a Render PostgreSQL database; without it, Render's free tier ephemeral filesystem resets SQLite data on redeploys/restarts)*
4. Click **Deploy Web Service**. Render will automatically install dependencies, seed the 22 sample jobs, create your configured admin account, and serve the app over HTTPS.
