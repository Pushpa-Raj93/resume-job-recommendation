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
from resume_advisor import analyze_skill_gap, evaluate_resume_score, generate_resume_improvements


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
        self.assertIn(b"Explainable Resume Score Breakdown", dash_resp.data)
        self.assertIn(b"Skill Gap Analysis", dash_resp.data)
        self.assertIn(b"Resume Improvement Suggestions", dash_resp.data)

        skill_gap_resp = self.client.get(f"/skill-gap?job_id={top_job_id}")
        self.assertEqual(skill_gap_resp.status_code, 200)
        self.assertIn(b"Available Skills", skill_gap_resp.data)
        self.assertIn(b"Missing Skills", skill_gap_resp.data)
        self.assertIn(b"Recommended Skills to Learn", skill_gap_resp.data)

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

            active_jobs = Job.query.filter_by(is_active=True).all()
            score_report = evaluate_resume_score(resume, active_jobs)
            self.assertEqual(len(score_report["breakdown"]), 5)
            breakdown_sum = round(sum(item["score"] for item in score_report["breakdown"]), 1)
            self.assertAlmostEqual(score_report["total_score"], breakdown_sum, places=1)

            improvements = generate_resume_improvements(resume, score_report, active_jobs)
            tip_categories = [t["category"] for t in improvements["tips"]]
            self.assertIn("Professional Summary", tip_categories)
            self.assertIn("Work Experience", tip_categories)

            # Verify Skill Gap calculations against a Java job (candidate has 0 Java skills) and Data Analyst job
            data_job = Job.query.filter_by(title="Data Analyst").first()
            gap = analyze_skill_gap(resume, data_job, active_jobs)
            self.assertGreater(gap["coverage_percentage"], 50.0)
            self.assertIn("Power BI", gap["available_skills"])
            self.assertEqual(
                len(gap["available_skills"]) + len(gap["missing_skills"]),
                len(data_job.required_skills_list),
            )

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
