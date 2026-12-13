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
