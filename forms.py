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
