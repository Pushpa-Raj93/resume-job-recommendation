# AI-Based Resume Screening and Job Recommendation System (TalentMatch AI)

## Contents
- Abstract
- 1. Introduction (Description of the Project)
- 2. Literature Survey (Existing & Proposed System, Feasibility Study, Tools & Technologies, Hardware & Software Requirements)
- 3. Software Requirement Specification (Admin & Users, Functional Requirements, Non-Functional Requirements)
- 4. System Design (System Perspective, Context Diagram)
- 5. Detailed Design (Data Flow Diagram, ER Diagram)
- 6. Implementation (6.1 Screen Shots)
- 7. Software Testing (Levels of Testing, Test Cases)
- 8. Conclusion
- 9. Future Enhancements
- 10. Bibliography

---

## Abstract
Recruitment teams and job portals receive thousands of resumes in varied layouts and file formats, making manual screening slow, error-prone, and inconsistent. At the same time, job seekers often lack transparent feedback on how well their resumes align with industry job descriptions or which technical skills they are missing.

TalentMatch AI — an AI-Based Resume Screening and Job Recommendation System — addresses this challenge using Natural Language Processing (NLP) and Machine Learning techniques. Built with Python, Flask, Scikit-learn, Pandas, NumPy, and SQLAlchemy (SQLite / PostgreSQL), the platform allows candidates to register, securely sign in, and upload resumes in PDF or DOCX format. The system automatically extracts raw text via pdfplumber (with PyPDF2 fallback) and python-docx (reading both paragraphs and tables), parses candidate contact details, education, work experience, projects, certifications, and technical skills, and evaluates resume completeness.

For intelligent job matching, the engine preprocesses text (lowercasing, URL/email removal, technical token normalization, and stopword filtering) and applies TF-IDF Vectorization (unigrams and bigrams) with Cosine Similarity, blended equally (50% / 50%) with canonical required-skill overlap across 22+ seeded job opportunities. Protected personal attributes are excluded from similarity vectors to uphold fairness, and scores are explicitly presented as text similarity indicators. Interactive Chart.js dashboards empower candidates to inspect skill gaps and empower administrators to manage jobs, users, resumes, and matching outcomes.

## 1. Introduction
In modern software and enterprise hiring, matching candidate profiles to suitable job roles is a high-volume classification and information-retrieval problem. Traditional keyword checks miss domain variations (for example, 'sklearn' vs. 'Scikit-learn' or 'reactjs' vs. 'React') and fail to quantify how closely a candidate's overall project and work experience matches a job description.

This project implements a complete, end-to-end web application that bridges resume parsing, NLP feature extraction, and machine-learning similarity ranking in a beginner-friendly, responsive web interface built with Bootstrap 5.

### 1.1 Description of the Project
TalentMatch AI consists of eight integrated functional modules:
1. User Authentication Module: Secure registration, login/logout, Werkzeug password hashing, session management via Flask-Login, and CSRF protection via Flask-WTF.
2. Resume Upload Module: Validates PDF and DOCX extensions, enforces a 5 MB file size limit, stores files with UUID-prefixed names, and persists metadata.
3. Resume Parsing and Screening Module: Extracts candidate name, email, phone, education, work experience, projects, certifications, and canonical skills while flagging missing sections.
4. AI-Based Resume Analysis Module: Preprocesses text, performs tokenization and stopword removal, computes TF-IDF keyword weights, and generates a structured resume readiness report.
5. Job Management Module: Stores and manages 22+ job postings across Python, Java, Web, Data Analytics, Data Science & AI, Database/SQL, QA/Testing, Cloud/DevOps, Data Engineering, .NET, and Cybersecurity.
6. AI Job Recommendation Module: Compares cleaned resume text with active job descriptions using TF-IDF Vectorization and Cosine Similarity combined with skill overlap, ranking jobs from highest to lowest match and identifying matching and missing skills.
7. Candidate Dashboard Module: Displays uploaded resume counts, available jobs, top match score, detected skills, recent activity, and interactive Chart.js bar and doughnut charts.
8. Admin Dashboard Module: Protected by role-based access control (@admin_required) to inspect users, uploaded resumes, match records, and perform Create/Read/Update/Delete (CRUD) operations on jobs.

## 2. Literature Survey
### 2.1 Existing and Proposed System
Existing System:
- Manual Screening: Recruiters manually read hundreds of PDFs/DOCX files, causing fatigue, slow response times, and inconsistent evaluation.
- Rigid ATS Keyword Filters: Basic string searches miss synonyms/aliases (e.g., 'PostgreSQL' vs 'postgres', 'Node.js' vs 'nodejs') and give candidates zero feedback.
- Lack of Transparency & Fairness Risks: Unstructured manual reviews may inadvertently consider personal identifiers instead of technical qualifications.

Proposed System (TalentMatch AI):
- Automated Multi-Format Parsing: Extracts text reliably from PDFs (including fallback reader) and DOCX paragraphs and tables.
- Canonical NLP & TF-IDF Matching: Normalizes technical terms across a 90+ skill catalog and uses TF-IDF + Cosine Similarity alongside skill overlap to calculate objective percentage scores.
- Actionable Skill-Gap Insights: Shows both matching skills and missing skills per job, plus missing resume sections and a completeness score.
- Fairness by Design: Strips email addresses, URLs, and personal identifiers from text vectors and excludes protected attributes from ranking.

| Feature | Existing System | Proposed System (TalentMatch AI) |
|---|---|---|
| Resume Review Speed | Slow manual review (hours/days) | Automated parsing & scoring in seconds |
| Skill Alias Handling | Exact word match only | Canonical dictionary (e.g., sklearn -> Scikit-learn) |
| Ranking Basis | Subjective human judgment | TF-IDF Cosine Similarity (50%) + Skill Overlap (50%) |
| Candidate Feedback | Usually none | Completeness score, missing sections & skill gaps |
| Bias Mitigation | Risk of personal attribute bias | Personal attributes excluded from matching vectors |
| Analytics Visualization | Static spreadsheets | Interactive Chart.js dashboards & Admin audit tabs |

### 2.2 System Feasibility Study
1. Technical Feasibility:
The system relies on mature, widely adopted Python libraries—Flask 3.0.3, SQLAlchemy 2.0.35, Scikit-learn 1.5.2, Pandas 2.2.3, NumPy 2.1.1, pdfplumber 0.11.4, and python-docx 1.1.2. TF-IDF and Cosine Similarity run efficiently on standard CPUs without requiring expensive GPUs.

2. Economic Feasibility:
All backend, ML, database, and frontend frameworks (Bootstrap 5, Chart.js) are 100% open-source with zero licensing fees. Local storage uses embedded SQLite, and cloud deployment uses free-tier Render hosting.

3. Operational Feasibility:
The web interface requires only a standard browser. On Windows, a one-click batch launcher (Start_TalentMatch_AI.bat) automatically checks the virtual environment, starts the Flask server, and opens the application in the user's browser.

### 2.3 Tools and Technologies Used
| Layer | Tools & Versions | Purpose |
|---|---|---|
| Frontend | HTML5, CSS3, JavaScript, Bootstrap 5.3.3, Bootstrap Icons, Chart.js 4.4.4 | Responsive UI, sidebar layout, interactive bar/doughnut charts |
| Backend Framework | Python 3.11.9, Flask 3.0.3, Flask-Login 0.6.3, Flask-WTF 1.2.1, Werkzeug 3.0.4 | Routing, authentication, CSRF protection, password hashing, RBAC |
| AI / ML & NLP | Scikit-learn 1.5.2, Pandas 2.2.3, NumPy 2.1.1 | Text normalization, TF-IDF vectorization, Cosine Similarity ranking |
| Resume Extraction | pdfplumber 0.11.4, PyPDF2 3.0.1, python-docx 1.1.2 | Extracting text from PDF pages and DOCX paragraphs/tables |
| Database & ORM | SQLite (local) / PostgreSQL (cloud), SQLAlchemy 2.0.35, Flask-SQLAlchemy 3.1.1 | Relational persistence for Users, Resumes, Jobs, Recommendations |
| Deployment & Testing | Gunicorn 23.0.0, unittest, ReportLab 4.2.5 | Production WSGI server and automated end-to-end test suite |

### 2.4 Hardware and Software Requirements
| Component | Minimum Requirement | Recommended Specification |
|---|---|---|
| Processor | Dual-core 2.0 GHz or higher | Intel Core i5 / AMD Ryzen 5 or higher |
| RAM | 4 GB minimum | 8 GB or higher |
| Hard Disk Space | 1 GB free space (for Python packages & uploads) | 2 GB+ free SSD space |
| Operating System | Windows 10/11, Ubuntu Linux, or macOS | Windows 11 / Linux (Render cloud) |
| Python Runtime | Python 3.10+ | Python 3.11.9 with venv |
| Web Browser | Chrome, Edge, Firefox, or Safari (JS enabled) | Latest Google Chrome / Microsoft Edge |

## 3. Software Requirement Specification
### 3.1 Admin and Users
1. Guest (Unauthenticated Visitor):
- Can view the Home page (/), About & AI Methodology page (/about), and public Job Details preview.
- Can register a new Candidate account (/register) or sign in (/login).

2. Candidate (Standard Authenticated User, role='candidate'):
- Can upload PDF/DOCX resumes (/upload-resume), delete their own resumes, and view AI Resume Analysis Reports (/resume-analysis).
- Can view personalized Job Recommendations (/recommendations), filter by domain/type/minimum score/keyword, recalculate matches, and view Candidate Dashboard charts (/dashboard).
- Strictly restricted to their own resumes and recommendations (accessing another user's resume returns 403).

3. Administrator (role='admin'):
- Has access to the Admin Dashboard (/admin/dashboard) and Manage Jobs (/admin/jobs).
- Can view all registered users, activate/deactivate non-admin user accounts, inspect all uploaded resumes, audit candidate-job matching scores, and create/edit/delete job opportunities (which automatically triggers recalculation of recommendations across existing resumes).

### 3.2 Functional Requirements
| ID | Requirement | Specification |
|---|---|---|
| FR-01 | User Authentication | Users shall register with unique emails and sign in/out using hashed passwords. |
| FR-02 | File Validation | System shall accept only .pdf and .docx resumes up to 5 MB and reject empty/invalid files. |
| FR-03 | Resume Text Extraction | System shall extract text from PDFs (pdfplumber/PyPDF2) and DOCX paragraphs/tables. |
| FR-04 | Entity & Skill Parsing | System shall extract name, email, phone, education, experience, projects, certifications, and skills. |
| FR-05 | Missing Info & Readiness | System shall identify missing resume sections and compute a 0-100% completeness score. |
| FR-06 | TF-IDF Keyword Analysis | System shall preprocess text and rank the top 15 TF-IDF keywords for each resume. |
| FR-07 | Job Recommendation Engine | System shall compute TF-IDF Cosine Similarity and required-skill overlap against active jobs. |
| FR-08 | Skill Gap & Filtering | System shall display matching skills, missing skills, and support filtering by domain, type, score, and search. |
| FR-09 | Candidate Dashboard | System shall display KPI cards, recent activity, and Chart.js visualizations for match scores and readiness. |
| FR-10 | Admin Job Management | Admins shall add, edit, activate/deactivate, search, and delete jobs with auto-refresh of matches. |
| FR-11 | Admin Monitoring & RBAC | Admins shall view users, resumes, and match records; non-admins shall receive HTTP 403 on admin routes. |

### 3.3 Non-Functional Requirements
| Category | Specification |
|---|---|
| Security | Werkzeug password hashing, Flask-WTF CSRF tokens, SQLAlchemy ORM (SQLi prevention), UUID upload filenames, RBAC. |
| Privacy & Fairness | Personal identifiers/protected attributes are excluded from TF-IDF vectors and never used to rank candidates. |
| Performance | TF-IDF vectorization and Cosine Similarity compute rankings across 22+ jobs in under 1 second. |
| Reliability | SQLite/PostgreSQL persistence across restarts, graceful handling of missing resume fields, safe error pages (403/404/500). |
| Usability | Responsive Bootstrap 5 mobile-first layout, offcanvas sidebar, drag-and-drop upload, clear flash alerts. |
| Portability | Runs locally via Start_TalentMatch_AI.bat and deploys cleanly to Render via Gunicorn and Procfile/render.yaml. |

## 4. System Design
### 4.1 System Perspective
TalentMatch AI follows a modular three-tier web architecture:

1. Presentation Tier (Templates & Static Assets): Built using Jinja2 templates, Bootstrap 5, CSS3, vanilla JavaScript, and Chart.js. Handles form input, drag-and-drop file selection, client-side validation, progress bars, and interactive charts.
2. Application & AI Processing Tier (Flask + NLP/ML Modules): app.py routes HTTP requests through Flask-WTF validation and Flask-Login authentication. Resume processing delegates to resume_parser.py and preprocessing.py, while scoring delegates to matching_engine.py and recommender.py.
3. Data Persistence Tier (SQLAlchemy + SQLite/PostgreSQL): models.py maps User, Resume, Job, and Recommendation classes to relational tables with foreign keys, unique constraints, and cascade deletes.

### 4.2 Context Diagram
The Context Diagram (Level 0 DFD) models the system boundary as a single central process (0.0 TalentMatch AI) interacting with two external entities:
- Candidate: Submits registration/login credentials and PDF/DOCX resumes; receives parsed analysis reports, completeness feedback, and ranked job recommendations.
- Administrator: Submits job postings, edits, and user status updates; receives platform analytics, user/resume inventories, and candidate-job match audits.

![Context Diagram](docs/diagrams/context_diagram.png)

```mermaid
flowchart LR
    C["Candidate (Job Seeker)"] -->|Register, Login, PDF/DOCX Resume| S["0.0 TalentMatch AI System"]
    S -->|Analysis Report & Ranked Job Matches| C
    A["Administrator"] -->|Add/Edit/Delete Jobs & Manage Users| S
    S -->|Platform Analytics & Match Audit| A
```

## 5. Detailed Design
### 5.1 Data Flow Diagram (DFD)
The Level 1 Data Flow Diagram decomposes the system into five core processes and four data stores:
- Process 1.0 (Auth & RBAC): Validates registration/login against D1 (Users) and enforces role permissions.
- Process 2.0 (Resume Parser): Validates uploaded PDF/DOCX files and extracts raw text and structural sections.
- Process 3.0 (NLP Analyzer): Cleans text, extracts canonical skills and top TF-IDF keywords, and writes parsed artifacts to D2 (Resumes).
- Process 4.0 (Matching Engine): Reads resume features from D2 and active jobs from D3 (Jobs), computes Cosine Similarity and skill overlap, and stores ranked results in D4 (Recommendations).
- Process 5.0 (Job Manager): Allows administrators to create, update, or delete records in D3 (Jobs) and trigger recommendation recalculation.

![Data Flow Diagram Level 1](docs/diagrams/dfd_level1.png)

```mermaid
flowchart TD
    C["Candidate"] -->|Credentials| P1["1.0 Auth & RBAC"]
    P1 <-->|Read/Write| D1[("D1: Users")]
    C -->|Upload PDF/DOCX| P2["2.0 Resume Parser"]
    P2 -->|Raw Text| P3["3.0 NLP Analyzer"]
    P3 -->|Skills, Keywords, Sections| D2[("D2: Resumes")]
    P3 -->|Cleaned Text & Skills| P4["4.0 Matching Engine"]
    A["Administrator"] -->|Job CRUD| P5["5.0 Job Manager"]
    P5 -->|Write Jobs| D3[("D3: Jobs")]
    D3 -->|Active Jobs| P4
    P4 -->|Ranked Scores| D4[("D4: Recommendations")]
    P4 -->|Job Matches & Skill Gaps| C
```

### 5.2 ER Diagram
The relational database schema in models.py consists of four tables:
1. users: Stores id (PK), full_name, email (Unique, Indexed), password_hash, role ('candidate'/'admin'), is_active, created_at.
2. resumes: Stores id (PK), user_id (FK -> users.id), original_filename, stored_filename, file_type, file_size_bytes, raw_text, cleaned_text, candidate_name, candidate_email, candidate_phone, education (JSON), skills (JSON), experience (JSON), certifications (JSON), projects (JSON), missing_sections (JSON), top_keywords (JSON), word_count, completeness_score, uploaded_at.
3. jobs: Stores id (PK), title, company, location, employment_type, experience_required, domain, salary_range, description, required_skills, is_active, created_at, updated_at.
4. recommendations: Stores id (PK), resume_id (FK -> resumes.id), job_id (FK -> jobs.id), similarity_score, tfidf_score, skill_match_score, matching_skills (JSON), missing_skills (JSON), created_at, with a unique constraint uq_resume_job_recommendation(resume_id, job_id).

Cardinalities:
- User (1) --- uploads ---> Resume (N) [cascade delete-orphan]
- Resume (1) --- generates ---> Recommendation (N) [cascade delete-orphan]
- Job (1) --- matched in ---> Recommendation (N) [cascade delete-orphan]

![ER Diagram](docs/diagrams/er_diagram.png)

```mermaid
erDiagram
    USERS ||--o{ RESUMES : uploads
    RESUMES ||--o{ RECOMMENDATIONS : generates
    JOBS ||--o{ RECOMMENDATIONS : matched_in
    USERS {
        int id PK
        string full_name
        string email UK
        string password_hash
        string role
        boolean is_active
        datetime created_at
    }
    RESUMES {
        int id PK
        int user_id FK
        string original_filename
        string file_type
        text raw_text
        text cleaned_text
        text skills
        float completeness_score
    }
    JOBS {
        int id PK
        string title
        string company
        string location
        string domain
        text required_skills
        text description
        boolean is_active
    }
    RECOMMENDATIONS {
        int id PK
        int resume_id FK
        int job_id FK
        float similarity_score
        float tfidf_score
        float skill_match_score
    }
```

## 6. Implementation
Key Implementation Highlights:

1. Text Extraction (resume_parser.py): PDF files are parsed page-by-page using pdfplumber, automatically falling back to PyPDF2 if needed. DOCX files iterate over both Document.paragraphs and Document.tables so multi-column or table-formatted resumes are extracted accurately.

2. NLP Preprocessing & Skill Matching (preprocessing.py): clean_text() strips URLs and email addresses so identifiers do not skew TF-IDF weights, preserves special tech tokens (c++ -> cpp, c# -> csharp, .net -> dotnet, node.js -> nodejs), and removes English stopwords plus resume boilerplate words. extract_skills() matches precompiled regex patterns across ~90 canonical skills.

3. AI Scoring Formula (matching_engine.py):
   - TF-IDF Vectorizer uses ngram_range=(1, 2) and sublinear_tf=True across [resume_doc] + job_docs.
   - tfidf_score = round(cosine_similarity(resume_vec, job_vec) * 100, 1)
   - skill_match_score = round((len(matching_skills) / len(required_skills)) * 100, 1)
   - similarity_score = round(0.5 * tfidf_score + 0.5 * skill_match_score, 1)
Results are sorted descending by similarity_score and persisted by recommender.py.

4. Sample Dataset (create_sample_data.py): Seeds 22 realistic jobs spanning Python Development, Java Development, Web Development, Data Analytics, Data Science & AI, Database & SQL, Software Testing & QA, Cloud & DevOps, Data Engineering, Software Engineering, and Cybersecurity.

### 6.1 Screen Shots
- **Figure 6.1**: Home Page (`/`) — Hero banner, platform stats, and latest job cards.
- **Figure 6.2**: About & AI Methodology Page (`/about`) — Pipeline steps and ethical AI notice.
- **Figure 6.3**: Registration & Login Pages (`/register`, `/login`) — Validated authentication forms.
- **Figure 6.4**: Candidate Dashboard (`/dashboard`) — KPI cards, match bar chart, completeness chart, and top jobs table.
- **Figure 6.5**: Upload Resume Page (`/upload-resume`) — Drag-and-drop PDF/DOCX uploader and resume history.
- **Figure 6.6**: Resume Analysis Report (`/resume-analysis`) — Extracted profile, missing sections, TF-IDF keyword chart, and skills.
- **Figure 6.7**: Job Recommendations Page (`/recommendations`) — Ranked job matches with filters and skill gap badges.
- **Figure 6.8**: Job Details Page (`/jobs/<id>`) — Job description and personalized match breakdown.
- **Figure 6.9**: Admin Dashboard (`/admin/dashboard`) — Domain distribution chart, users tab, resumes tab, and match audit tab.
- **Figure 6.10**: Manage Jobs Page (`/admin/jobs`) — Add/Edit job form and searchable job database table.

## 7. Software Testing
### 7.1 Levels of Testing
1. Unit Testing:
Verifies individual components such as text cleaning, canonical skill extraction, PDF/DOCX extraction, missing-section detection, TF-IDF keyword extraction, and Cosine Similarity + skill overlap scoring.

2. Integration Testing:
Implemented via Flask's test_client() in test_app.py using an isolated in-memory SQLite database. Tests end-to-end interactions across forms, routes, ORM persistence, file upload handling, and Jinja2 templates.

3. System Testing:
Verified live HTTP responses on http://127.0.0.1:5000 across public pages (/, /about, /login, /register, /jobs/1) and health endpoint (/health) returning HTTP 200.

4. Security & Access Control Testing:
Confirmed non-admin access to /admin/dashboard returns HTTP 403 Forbidden, Candidate 2 attempting to view Candidate 1's resume analysis returns HTTP 403 Forbidden, and invalid file extensions (.txt) are rejected.

### 7.2 Test Cases
All automated test cases in `test_app.py` executed with `Ran 6 tests in 4.127s — OK`.

| Test ID | Module | Test Scenario | Input | Expected Output | Actual Output | Status |
|---|---|---|---|---|---|---|
| TC-01 | Public Routes & Seeding | GET /health, GET /, GET /about; verify seeded jobs >= 20 | HTTP GET requests | HTTP 200; 22 seeded jobs in DB | HTTP 200; 22 jobs verified | PASS |
| TC-02 | User Registration & Login | Register new candidate and sign in with valid credentials | Name, email, password | Redirect to Candidate Dashboard | Rendered Candidate Dashboard (200) | PASS |
| TC-03 | Admin RBAC Enforcement | Candidate user requests GET /admin/dashboard | Authenticated candidate session | Access denied (HTTP 403) | Returned HTTP 403 Forbidden | PASS |
| TC-04 | PDF Resume Parsing & AI Match | Upload generated PDF resume with Python, Flask, SQL skills | alex_resume.pdf | Extract email/skills; rank Python job highest | Email & skills parsed; 20+ matches ranked | PASS |
| TC-05 | DOCX & Missing Sections | Upload DOCX omitting Experience & Certifications | priya_resume.docx | Extract skills; flag missing sections | Power BI detected; missing sections flagged | PASS |
| TC-06 | Invalid File Validation | Upload disallowed .txt file on /upload-resume | notes.txt | Reject upload with error message | Displayed 'Only PDF and DOCX files are allowed' | PASS |
| TC-07 | User Data Isolation | Candidate 2 requests Candidate 1's /resume-analysis/<id> | Cross-user resume_id | Block access (HTTP 403) | Returned HTTP 403 Forbidden | PASS |
| TC-08 | Admin Job CRUD | Admin logs in, creates job, edits title, and deletes job | Valid JobForm data | Job created, updated, then deleted in DB | All CRUD operations persisted & verified | PASS |

## 8. Conclusion
The AI-Based Resume Screening and Job Recommendation System (TalentMatch AI) successfully automates end-to-end resume parsing, NLP keyword analysis, and transparent job recommendation. By combining TF-IDF Cosine Similarity with canonical technical skill overlap, the platform delivers dynamically calculated match percentages and actionable missing-skill feedback rather than static keyword filters. Strict role-based access control, secure password hashing, CSRF protection, and exclusion of personal attributes from ranking vectors ensure both security and ethical fairness. Automated tests confirm all core candidate and administrator workflows operate reliably with persistent database storage.

## 9. Future Enhancements
1. Semantic Transformer Embeddings: Integrate sentence-transformers (e.g., SBERT) alongside TF-IDF to capture deeper semantic equivalence between resume phrasing and job requirements.
2. OCR Support for Scanned PDFs: Integrate Tesseract OCR (pytesseract) to extract text from image-only or scanned resume PDFs.
3. Learning Path Recommendations: Suggest curated courses or certifications mapped directly to each candidate's missing skills for target roles.
4. Automated Job Alerts & Notifications: Notify candidates via email when administrators post new jobs exceeding a configurable match threshold.
5. Multi-Language Resume Support: Extend preprocessing and skill dictionaries to support regional and international resume formats.

## 10. Bibliography
1. Flask Documentation (Pallets Projects) — https://flask.palletsprojects.com/
2. Scikit-learn: TfidfVectorizer & Cosine Similarity — https://scikit-learn.org/stable/modules/feature_extraction.html
3. SQLAlchemy 2.0 Documentation — https://docs.sqlalchemy.org/
4. Flask-Login & Flask-WTF Documentation — https://flask-login.readthedocs.io/ and https://flask-wtf.readthedocs.io/
5. pdfplumber & python-docx Documentation — https://github.com/jsvine/pdfplumber and https://python-docx.readthedocs.io/
6. Manning, C. D., Raghavan, P., & Schutze, H. (2008). Introduction to Information Retrieval. Cambridge University Press.
7. Bootstrap 5 & Chart.js Documentation — https://getbootstrap.com/ and https://www.chartjs.org/