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
from resume_advisor import (
    analyze_skill_gap,
    evaluate_resume_score,
    extract_soft_skills,
    generate_resume_improvements,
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
        active_jobs = Job.query.filter_by(is_active=True).order_by(Job.title).all()
        total_jobs = len(active_jobs)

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
        score_report = None
        improvements = None
        skill_gap = None
        selected_job = None
        soft_skills = []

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

            score_report = evaluate_resume_score(selected_resume, active_jobs)
            improvements = generate_resume_improvements(selected_resume, score_report, active_jobs)
            soft_skills = extract_soft_skills(selected_resume.raw_text)

            job_id_param = request.args.get("job_id", type=int)
            if job_id_param:
                selected_job = next((j for j in active_jobs if j.id == job_id_param), None)
            if selected_job is None and recommendations:
                selected_job = recommendations[0].job
            if selected_job is None and active_jobs:
                selected_job = active_jobs[0]

            skill_gap = analyze_skill_gap(selected_resume, selected_job, active_jobs)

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
            active_jobs=active_jobs,
            selected_job=selected_job,
            recommendations=recommendations[:5],
            total_recommendations=len(recommendations),
            top_score=top_score,
            avg_score=avg_score,
            recent_activity=recent_activity,
            chart_labels=chart_labels,
            chart_scores=chart_scores,
            chart_skill_scores=chart_skill_scores,
            score_report=score_report,
            improvements=improvements,
            skill_gap=skill_gap,
            soft_skills=soft_skills,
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

        active_jobs = Job.query.filter_by(is_active=True).order_by(Job.title).all()
        score_report = evaluate_resume_score(resume, active_jobs)
        improvements = generate_resume_improvements(resume, score_report, active_jobs)
        soft_skills = extract_soft_skills(resume.raw_text)

        return render_template(
            "resume_analysis.html",
            resume=resume,
            resumes=user_resumes,
            keyword_labels=keyword_labels,
            keyword_scores=keyword_scores,
            score_report=score_report,
            improvements=improvements,
            soft_skills=soft_skills,
        )

    @app.route("/skill-gap")
    @app.route("/skill-gap/<int:resume_id>")
    @login_required
    def skill_gap(resume_id: int | None = None):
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
                flash("Upload a resume first to run Skill Gap Analysis.", "info")
                return redirect(url_for("upload_resume"))
            resume = user_resumes[0]

        active_jobs = Job.query.filter_by(is_active=True).order_by(Job.title).all()
        selected_job = None
        job_id_param = request.args.get("job_id", type=int)
        if job_id_param:
            selected_job = next((j for j in active_jobs if j.id == job_id_param), None)
        if selected_job is None:
            top_rec = (
                Recommendation.query.filter_by(resume_id=resume.id)
                .join(Job)
                .filter(Job.is_active.is_(True))
                .order_by(Recommendation.similarity_score.desc())
                .first()
            )
            selected_job = top_rec.job if top_rec else (active_jobs[0] if active_jobs else None)

        gap_report = analyze_skill_gap(resume, selected_job, active_jobs)
        return render_template(
            "skill_gap.html",
            resume=resume,
            resumes=user_resumes,
            active_jobs=active_jobs,
            selected_job=selected_job,
            gap_report=gap_report,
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
