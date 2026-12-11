"""
AI-Based Resume Screening and Job Recommendation - Enhanced Dataset & Model Trainer (v2)
Preserves the 25 job categories and 1,000-resume distribution from the research paper while:
1. Removing verbatim target-label leakage from resume text.
2. Adding realistic cross-domain skill overlap and varied phrasing.
3. Applying improved NLP preprocessing (tech-token preservation, PII scrubbing, lemmatization).
4. Training the 4 classifiers (SVM, Random Forest, Logistic Regression, Decision Tree) into models_v2/.
"""

import os
import re
import json
import random
import hashlib
import numpy as np
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

from dataset_builder import STOPWORDS, CATEGORY_COUNTS, DOMAIN_PROFILES

EXTRA_RESUME_STOPWORDS = STOPWORDS | {
    'curriculum', 'vitae', 'resume', 'years', 'year', 'experience', 'experienced',
    'professional', 'certified', 'accredited', 'university', 'company', 'techcorp',
    'responsibilities', 'spearheaded', 'collaborated', 'ensured', 'adherence',
    'industry', 'standards', 'scrum', 'master', 'title', 'summary', 'work'
}

TECH_REPLACEMENTS = [
    (r'c\+\+', ' cpp '),
    (r'c#', ' csharp '),
    (r'\.net', ' dotnet '),
    (r'node\.js', ' nodejs '),
    (r'vue\.js', ' vuejs '),
    (r'web3\.js', ' web3js '),
    (r'ethers\.js', ' ethersjs '),
    (r'ci/cd', ' cicd '),
    (r'ui/ux', ' uiux '),
    (r's/4hana', ' s4hana '),
    (r'pl/sql', ' plsql '),
    (r'tcp/ip', ' tcpip '),
    (r'cpr/aed', ' cpraed '),
]

ADJACENT_DOMAINS = {
    "Java Developer": ["DotNet Developer", "Python Developer", "Automation Testing"],
    "Testing": ["Automation Testing", "Business Analyst"],
    "DevOps Engineer": ["Python Developer", "Network Security Engineer", "Hadoop"],
    "Python Developer": ["Data Science", "DevOps Engineer", "ETL Developer"],
    "Web Designing": ["Arts", "DotNet Developer", "Python Developer"],
    "HR": ["PMO", "Operations Manager"],
    "Hadoop": ["ETL Developer", "Data Science", "Database"],
    "Blockchain": ["Python Developer", "Network Security Engineer", "Java Developer"],
    "Mechanical Engineer": ["Electrical Engineering", "Civil Engineer"],
    "Data Science": ["Python Developer", "Business Analyst", "Hadoop"],
    "ETL Developer": ["Database", "Hadoop", "Business Analyst"],
    "Operations Manager": ["PMO", "Business Analyst", "Sales"],
    "Sales": ["Business Analyst", "Operations Manager"],
    "Arts": ["Web Designing"],
    "Database": ["ETL Developer", "Java Developer", "DotNet Developer"],
    "Health and fitness": ["HR", "Operations Manager"],
    "PMO": ["Operations Manager", "Business Analyst", "HR"],
    "Electrical Engineering": ["Mechanical Engineer", "Network Security Engineer"],
    "Business Analyst": ["PMO", "Data Science", "ETL Developer"],
    "Automation Testing": ["Testing", "Java Developer", "DevOps Engineer"],
    "DotNet Developer": ["Java Developer", "Web Designing", "Database"],
    "Network Security Engineer": ["DevOps Engineer", "Database"],
    "Civil Engineer": ["Mechanical Engineer", "Operations Manager"],
    "SAP Developer": ["ETL Developer", "Database", "Business Analyst"],
    "Advocate": ["HR", "Operations Manager"]
}

GENERAL_WORK_SKILLS = [
    "Git", "Agile", "Scrum", "Communication", "Problem Solving", "Team Leadership",
    "Documentation", "MS Excel", "Jira", "Stakeholder Collaboration", "Code Review", "SQL"
]

ACTION_VERBS = [
    "Designed", "Architected", "Implemented", "Developed", "Engineered", "Maintained",
    "Delivered", "Optimized", "Automated", "Led", "Coordinated", "Built", "Streamlined"
]

DELIVERABLE_OUTCOMES = [
    "improving throughput by {pct}%",
    "reducing manual turnaround by {pct}%",
    "supporting {users}k+ active monthly users",
    "cutting operational latency by {pct}%",
    "ensuring {sla}% service reliability",
    "accelerating delivery cycles across {teams} cross-functional squads",
    "migrating legacy workflows to modern scalable tooling",
    "mentoring junior team members and establishing best practices"
]

SUMMARY_INTROS = [
    "Results-driven specialist with {exp} years of hands-on experience in",
    "Detail-oriented practitioner bringing {exp}+ years delivering production solutions across",
    "Versatile contributor with {exp} years building reliable workflows centered on",
    "Dedicated professional with {exp} years of progressive industry background in",
    "Analytical problem-solver with {exp} years applying technical expertise across"
]

DEGREES = [
    "B.Tech in Computer Science", "B.E. in Information Technology", "B.Sc in Applied Sciences",
    "M.Tech in Engineering", "MCA", "MBA", "Bachelor of Arts", "LL.B.", "B.Sc in Kinesiology",
    "Master of Science", "Diploma in Technical Studies"
]


def _get_lemmatizer():
    try:
        import nltk
        from nltk.stem import WordNetLemmatizer
        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('wordnet', quiet=True)
            nltk.download('omw-1.4', quiet=True)
        lem = WordNetLemmatizer()
        lem.lemmatize("testing")
        return lem
    except Exception:
        return None


_LEMMATIZER = _get_lemmatizer()


def clean_text_v2(text: str) -> str:
    """Enhanced preprocessing: preserve tech tokens, strip PII/URLs, lemmatize, filter boilerplate."""
    if not isinstance(text, str) or not text:
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', ' ', text, flags=re.MULTILINE)
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}', ' ', text)
    for pat, rep in TECH_REPLACEMENTS:
        text = re.sub(pat, rep, text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    tokens = text.split()
    cleaned_tokens = []
    for t in tokens:
        if len(t) > 2 and t not in EXTRA_RESUME_STOPWORDS:
            lemma = _LEMMATIZER.lemmatize(t) if _LEMMATIZER is not None else t
            if lemma not in EXTRA_RESUME_STOPWORDS:
                cleaned_tokens.append(lemma)
    return " ".join(cleaned_tokens)


def generate_dataset_v2() -> pd.DataFrame:
    """Build deterministic N=1000 cross-domain dataset without target label leakage."""
    np.random.seed(42)
    random.seed(42)
    rows = []
    for category, count in CATEGORY_COUNTS.items():
        core_skills = DOMAIN_PROFILES[category]["skills"]
        adjacent_cats = ADJACENT_DOMAINS.get(category, [])

        for _ in range(count):
            exp = np.random.randint(1, 14)
            is_borderline = (np.random.rand() < 0.28)
            n_core = (
                np.random.randint(3, min(len(core_skills), 5) + 1)
                if is_borderline
                else np.random.randint(5, min(len(core_skills), 8) + 1)
            )
            picked_core = list(np.random.choice(core_skills, size=min(len(core_skills), n_core), replace=False))

            picked_adj = []
            if adjacent_cats:
                adj_cat = np.random.choice(adjacent_cats)
                adj_pool = DOMAIN_PROFILES[adj_cat]["skills"]
                n_adj = np.random.randint(2, 5) if is_borderline else np.random.randint(0, 2)
                if n_adj > 0:
                    picked_adj = list(np.random.choice(adj_pool, size=min(len(adj_pool), n_adj), replace=False))

            picked_gen = list(np.random.choice(GENERAL_WORK_SKILLS, size=np.random.randint(2, 5), replace=False))
            all_skills = picked_core + picked_adj + picked_gen
            np.random.shuffle(all_skills)

            bullets = []
            for _ in range(np.random.randint(2, 5)):
                verb = np.random.choice(ACTION_VERBS)
                s_sub = np.random.choice(all_skills, size=min(len(all_skills), np.random.randint(2, 4)), replace=False)
                outcome = np.random.choice(DELIVERABLE_OUTCOMES).format(
                    pct=np.random.randint(12, 48),
                    users=np.random.randint(5, 250),
                    sla=np.random.choice(["99.5", "99.9", "99.95"]),
                    teams=np.random.randint(2, 7)
                )
                bullets.append(f"- {verb} systems using {', '.join(s_sub)}, {outcome}.")

            intro = np.random.choice(SUMMARY_INTROS).format(exp=exp)
            degree = np.random.choice(DEGREES)
            raw_text = f"""SUMMARY
{intro} {', '.join(picked_core[:2])}.

SKILLS
{', '.join(all_skills)}

EXPERIENCE ({exp} years)
{chr(10).join(bullets)}

EDUCATION
{degree}"""
            rows.append({
                "category": category,
                "raw_text": raw_text.strip(),
                "cleaned_text": clean_text_v2(raw_text)
            })
    return pd.DataFrame(rows).sample(frac=1.0, random_state=42).reset_index(drop=True)


def build_models_v2(models_dir="models_v2"):
    """Generate dataset v2 (if missing) and train/save all 4 models without overwriting metadata.json."""
    os.makedirs(models_dir, exist_ok=True)
    csv_path = os.path.join(models_dir, "resumes_dataset_v2.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        df = generate_dataset_v2()
        df.to_csv(csv_path, index=False, lineterminator="\n")

    sha = hashlib.sha256(open(csv_path, "rb").read()).hexdigest()
    print(f"Dataset v2 ready ({len(df)} rows) | SHA256={sha}")

    le = LabelEncoder()
    y = le.fit_transform(df["category"])
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_df=0.80, max_features=3000)
    X = vec.fit_transform(df["cleaned_text"].fillna(""))

    models = {
        "Support Vector Machine": CalibratedClassifierCV(LinearSVC(C=0.4, class_weight="balanced", random_state=42, max_iter=3000), cv=5),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=36, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1),
        "Logistic Regression": LogisticRegression(C=0.45, max_iter=1000, class_weight="balanced", random_state=42),
        "Decision Tree": DecisionTreeClassifier(criterion="gini", min_samples_leaf=1, random_state=42),
    }
    for name, m in models.items():
        m.fit(X, y)
        print(f" -> Fitted {name}")

    joblib.dump(vec, os.path.join(models_dir, "tfidf_vectorizer.joblib"))
    joblib.dump(le, os.path.join(models_dir, "label_encoder.joblib"))
    joblib.dump(models["Support Vector Machine"], os.path.join(models_dir, "svm_model.joblib"))
    joblib.dump(models["Random Forest"], os.path.join(models_dir, "rf_model.joblib"))
    joblib.dump(models["Logistic Regression"], os.path.join(models_dir, "lr_model.joblib"))
    joblib.dump(models["Decision Tree"], os.path.join(models_dir, "dt_model.joblib"))
    print(f"Saved all v2 artifacts to {models_dir}/")


if __name__ == "__main__":
    build_models_v2()
