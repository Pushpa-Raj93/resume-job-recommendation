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
