"""
AI-Based Resume Screening and Job Recommendation - Inference & Analytics Engine
"""

import os
import re
import io
import json
import numpy as np
import joblib
from pypdf import PdfReader
from sklearn.metrics.pairwise import cosine_similarity

STOPWORDS = set([
    'a', 'about', 'above', 'after', 'again', 'against', 'all', 'am', 'an', 'and', 'any', 'are', 'aren\'t', 'as', 'at',
    'be', 'because', 'been', 'before', 'being', 'below', 'between', 'both', 'but', 'by', 'can\'t', 'cannot', 'could',
    'couldn\'t', 'did', 'didn\'t', 'do', 'does', 'doesn\'t', 'doing', 'don\'t', 'down', 'during', 'each', 'few', 'for',
    'from', 'further', 'had', 'hadn\'t', 'has', 'hasn\'t', 'have', 'haven\'t', 'having', 'he', 'he\'d', 'he\'ll', 'he\'s',
    'her', 'here', 'here\'s', 'hers', 'herself', 'him', 'himself', 'his', 'how', 'how\'s', 'i', 'i\'d', 'i\'ll', 'i\'m',
    'i\'ve', 'if', 'in', 'into', 'is', 'isn\'t', 'it', 'it\'s', 'its', 'itself', 'let\'s', 'me', 'more', 'most', 'mustn\'t',
    'my', 'myself', 'no', 'nor', 'not', 'of', 'off', 'on', 'once', 'only', 'or', 'other', 'ought', 'our', 'ours', 'ourselves',
    'out', 'over', 'own', 'same', 'shan\'t', 'she', 'she\'d', 'she\'ll', 'she\'s', 'should', 'shouldn\'t', 'so', 'some', 'such',
    'than', 'that', 'that\'s', 'the', 'their', 'theirs', 'them', 'themselves', 'then', 'there', 'there\'s', 'these', 'they',
    'they\'d', 'they\'ll', 'they\'re', 'they\'ve', 'this', 'those', 'through', 'to', 'too', 'under', 'until', 'up', 'very',
    'was', 'wasn\'t', 'we', 'we\'d', 'we\'ll', 'we\'re', 'we\'ve', 'were', 'weren\'t', 'what', 'what\'s', 'when', 'when\'s',
    'where', 'where\'s', 'which', 'while', 'who', 'who\'s', 'whom', 'why', 'why\'s', 'with', 'won\'t', 'would', 'wouldn\'t',
    'you', 'you\'d', 'you\'ll', 'you\'re', 'you\'ve', 'your', 'yours', 'yourself', 'yourselves'
])

COMMON_SKILLS_DICTIONARY = [
    # Programming & Tech
    "Python", "Java", "C++", "C#", ".NET", "JavaScript", "TypeScript", "HTML5", "CSS3", "React", "Vue.js", "Angular",
    "Node.js", "Django", "FastAPI", "Flask", "Spring Boot", "Hibernate", "Microservices", "REST APIs", "GraphQL", "SQL",
    "PostgreSQL", "MySQL", "Oracle", "MongoDB", "Redis", "Elasticsearch", "Hadoop", "HDFS", "Hive", "Apache Spark",
    "Kafka", "Docker", "Kubernetes", "AWS", "Azure", "GCP", "CI/CD", "Jenkins", "Terraform", "Ansible", "Linux",
    "Git", "Solidity", "Blockchain", "Smart Contracts", "Web3.js", "Ethereum", "Machine Learning", "Deep Learning",
    "NLP", "Data Science", "Scikit-learn", "TensorFlow", "PyTorch", "Pandas", "NumPy", "Matplotlib", "Seaborn",
    "Tableau", "Power BI", "ETL", "Informatica", "Snowflake", "Talend", "Selenium WebDriver", "TestNG", "Jira",
    "Manual Testing", "Automation Testing", "Postman", "Appium", "Cucumber", "BDD", "SAP ABAP", "SAP HANA", "SAP Fiori",
    # Engineering & Operations
    "AutoCAD", "SolidWorks", "CATIA", "ANSYS", "FEA", "Thermodynamics", "GD&T", "PLC", "SCADA", "Circuit Design",
    "PCB Design", "STAAD Pro", "Civil Engineering", "Project Management", "Agile", "Scrum", "PMO", "Six Sigma",
    # Business, Sales & Legal
    "Business Analysis", "Requirements Gathering", "BRD", "FRD", "B2B Sales", "Lead Generation", "Salesforce",
    "CRM", "Talent Acquisition", "Recruitment", "HRIS", "Payroll", "Litigation", "Contract Drafting", "Due Diligence",
    "Corporate Law", "Financial Analysis", "Vendor Management", "Risk Management"
]

class ResumeScreeningEngine:
    def __init__(self, models_dir="models"):
        self.models_dir = models_dir
        self.load_models()
        
    def load_models(self):
        """Load trained models, vectorizer, and metadata; rebuild from dataset if unpickling fails."""
        self.vectorizer = None
        self.label_encoder = None
        self.models = {}
        self.metadata = {}
        self.categories = {}

        metadata_path = os.path.join(self.models_dir, "metadata.json")
        if os.path.exists(metadata_path):
            try:
                with open(metadata_path, "r", encoding="utf-8") as f:
                    self.metadata = json.load(f)
                self.categories = self.metadata.get("categories", {})
            except Exception as e:
                print(f"Error loading metadata.json: {e}")

        try:
            self.vectorizer = joblib.load(os.path.join(self.models_dir, "tfidf_vectorizer.joblib"))
            self.label_encoder = joblib.load(os.path.join(self.models_dir, "label_encoder.joblib"))
            self.models = {
                "Support Vector Machine": joblib.load(os.path.join(self.models_dir, "svm_model.joblib")),
                "Random Forest": joblib.load(os.path.join(self.models_dir, "rf_model.joblib")),
                "Logistic Regression": joblib.load(os.path.join(self.models_dir, "lr_model.joblib")),
                "Decision Tree": joblib.load(os.path.join(self.models_dir, "dt_model.joblib")),
            }
            print("ResumeScreeningEngine successfully loaded all models and metadata.")
        except Exception as e:
            print(f"Warning: could not unpickle prebuilt models ({e}). Rebuilding from dataset CSV...")
            self._rebuild_models_from_dataset()

    def _rebuild_models_from_dataset(self):
        """Train and persist classifiers from models/resumes_dataset.csv for the current scikit-learn version."""
        import pandas as pd
        from sklearn.model_selection import train_test_split
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.svm import LinearSVC
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.preprocessing import LabelEncoder

        csv_path = os.path.join(self.models_dir, "resumes_dataset.csv")
        if not os.path.exists(csv_path):
            print(f"Error: dataset file not found at {csv_path}")
            return

        df = pd.read_csv(csv_path)
        X = df["cleaned_text"].fillna("")
        y = df["category"]

        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)

        X_train, _, y_train, _ = train_test_split(
            X, y_encoded, test_size=0.20, random_state=42, stratify=y_encoded
        )

        vectorizer = TfidfVectorizer(
            sublinear_tf=True,
            stop_words="english",
            max_features=3500,
            ngram_range=(1, 2),
        )
        X_train_vec = vectorizer.fit_transform(X_train)

        models = {
            "Support Vector Machine": CalibratedClassifierCV(LinearSVC(random_state=42, max_iter=2000)),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=15),
        }
        for model in models.values():
            model.fit(X_train_vec, y_train)

        self.vectorizer = vectorizer
        self.label_encoder = label_encoder
        self.models = models

        os.makedirs(self.models_dir, exist_ok=True)
        joblib.dump(vectorizer, os.path.join(self.models_dir, "tfidf_vectorizer.joblib"))
        joblib.dump(label_encoder, os.path.join(self.models_dir, "label_encoder.joblib"))
        joblib.dump(models["Support Vector Machine"], os.path.join(self.models_dir, "svm_model.joblib"))
        joblib.dump(models["Random Forest"], os.path.join(self.models_dir, "rf_model.joblib"))
        joblib.dump(models["Logistic Regression"], os.path.join(self.models_dir, "lr_model.joblib"))
        joblib.dump(models["Decision Tree"], os.path.join(self.models_dir, "dt_model.joblib"))
        print("ResumeScreeningEngine rebuilt and saved all models for current scikit-learn version.")

    @staticmethod
    def extract_text_from_pdf(pdf_bytes_or_path) -> str:
        """Extract clean text from PDF using pypdf."""
        try:
            if isinstance(pdf_bytes_or_path, (bytes, bytearray)):
                stream = io.BytesIO(pdf_bytes_or_path)
                reader = PdfReader(stream)
            else:
                reader = PdfReader(pdf_bytes_or_path)
            
            text = []
            for page in reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text.append(extracted)
            return "\n".join(text)
        except Exception as e:
            print(f"Error extracting PDF: {e}")
            return ""

    @staticmethod
    def clean_text(text: str) -> str:
        """Text preprocessing as per Section 5.2 of the research paper."""
        if not text:
            return ""
        text = text.lower()
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', ' ', text, flags=re.MULTILINE)
        # Remove emails & phone numbers
        text = re.sub(r'\S+@\S+', ' ', text)
        text = re.sub(r'\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}', ' ', text)
        # Remove special characters, punctuations and numbers
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        # Tokenization & Stopword removal
        tokens = text.split()
        tokens = [t for t in tokens if len(t) > 2 and t not in STOPWORDS]
        return " ".join(tokens)

    def extract_skills(self, text: str):
        """Extract matched technical and domain skills from raw resume text."""
        text_lower = text.lower()
        matched = []
        for skill in COMMON_SKILLS_DICTIONARY:
            pattern = r'\b' + re.escape(skill.lower()) + r'\b'
            if re.search(pattern, text_lower):
                matched.append(skill)
        return sorted(list(set(matched)))

    def classify_resume(self, text: str, model_name: str = "Support Vector Machine"):
        """Classify resume text into job roles with probability rankings."""
        cleaned = self.clean_text(text)
        if not cleaned:
            return {"error": "No readable text extracted from resume."}
            
        model = self.models.get(model_name, self.models.get("Support Vector Machine"))
        vec = self.vectorizer.transform([cleaned])
        
        # Predict class
        pred_idx = model.predict(vec)[0]
        predicted_category = self.label_encoder.inverse_transform([pred_idx])[0]
        
        # Probabilities
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(vec)[0]
            top_indices = np.argsort(probs)[::-1][:5]
            top_roles = [
                {
                    "role": self.label_encoder.inverse_transform([idx])[0],
                    "confidence": round(float(probs[idx]) * 100, 1)
                }
                for idx in top_indices
            ]
        else:
            top_roles = [{"role": predicted_category, "confidence": 100.0}]
            
        return {
            "predicted_category": predicted_category,
            "top_roles": top_roles,
            "cleaned_word_count": len(cleaned.split()),
            "raw_word_count": len(text.split()),
            "model_used": model_name
        }

    def compute_ats_score(self, resume_text: str, target_role: str = None, target_job_desc: str = None):
        """
        Calculate ATS compatibility score, matched/missing skills, and actionable feedback.
        """
        resume_clean = self.clean_text(resume_text)
        resume_vec = self.vectorizer.transform([resume_clean])
        
        # If target job description is provided, compare directly; otherwise use target role profile
        if target_job_desc and target_job_desc.strip():
            job_clean = self.clean_text(target_job_desc)
            job_vec = self.vectorizer.transform([job_clean])
            sim = float(cosine_similarity(resume_vec, job_vec)[0][0])
            # Extract target skills from JD
            target_skills = self.extract_skills(target_job_desc)
            if not target_skills and target_role and target_role in self.categories:
                target_skills = self.categories[target_role]["skills"]
        elif target_role and target_role in self.categories:
            role_data = self.categories[target_role]
            target_skills = role_data["skills"]
            # Create a synthetic JD from role profile
            synthetic_desc = f"{target_role} requirements: " + " ".join(target_skills)
            job_clean = self.clean_text(synthetic_desc)
            job_vec = self.vectorizer.transform([job_clean])
            sim = float(cosine_similarity(resume_vec, job_vec)[0][0])
        else:
            # Default to top classified role
            classification = self.classify_resume(resume_text)
            target_role = classification["predicted_category"]
            target_skills = self.categories.get(target_role, {}).get("skills", [])
            synthetic_desc = f"{target_role} requirements: " + " ".join(target_skills)
            job_vec = self.vectorizer.transform([self.clean_text(synthetic_desc)])
            sim = float(cosine_similarity(resume_vec, job_vec)[0][0])

        # Skills analysis
        candidate_skills = self.extract_skills(resume_text)
        matched_skills = [s for s in target_skills if s in candidate_skills]
        missing_skills = [s for s in target_skills if s not in candidate_skills]
        
        skill_ratio = (len(matched_skills) / max(len(target_skills), 1)) if target_skills else 0.5
        
        # Section checks
        sections_found = {
            "Experience": bool(re.search(r'(experience|employment|work history|professional background)', resume_text, re.I)),
            "Education": bool(re.search(r'(education|degree|bachelor|master|university|college|b\.tech|mca)', resume_text, re.I)),
            "Skills": bool(re.search(r'(skills|competencies|technologies|proficiencies)', resume_text, re.I)),
            "Projects": bool(re.search(r'(projects|portfolio|achievements|deliverables)', resume_text, re.I)),
            "Contact Info": bool(re.search(r'(@|phone|email|linkedin|github|mobile)', resume_text, re.I))
        }
        completeness = sum(sections_found.values()) / len(sections_found)
        
        # Calibrated ATS Score (0 - 100)
        raw_score = (sim * 45) + (skill_ratio * 40) + (completeness * 15)
        ats_score = min(99, max(28, int(round(raw_score))))
        
        # Readiness Tier
        if ats_score >= 82:
            verdict = "Exceptional Fit"
            verdict_badge = "success"
            summary_desc = "Outstanding alignment with role requirements and strong keyword density."
        elif ats_score >= 68:
            verdict = "Strong Match"
            verdict_badge = "primary"
            summary_desc = "Good candidate match. Minor skill additions will optimize ATS ranking further."
        elif ats_score >= 50:
            verdict = "Moderate Match"
            verdict_badge = "warning"
            summary_desc = "Partial alignment. Important domain keywords and technical proficiencies are missing."
        else:
            verdict = "Low Alignment"
            verdict_badge = "danger"
            summary_desc = "Significant gaps detected between resume content and job specifications."

        # Actionable AI suggestions
        recommendations = []
        if missing_skills:
            recommendations.append(f"Incorporate missing core skills: {', '.join(missing_skills[:5])}.")
        if not sections_found["Projects"]:
            recommendations.append("Add a dedicated 'Projects' or 'Key Achievements' section with quantified metrics.")
        if completeness < 0.8:
            recommendations.append("Ensure standard resume headings (Experience, Education, Skills, Contact) are clearly labeled.")
        if len(resume_clean.split()) < 120:
            recommendations.append("Expand role descriptions with specific achievements, tools utilized, and measurable outcomes.")
        if not recommendations:
            recommendations.append("Profile is well optimized for modern ATS parsers. Ready for submission.")

        return {
            "ats_score": ats_score,
            "verdict": verdict,
            "verdict_badge": verdict_badge,
            "verdict_description": summary_desc,
            "cosine_similarity": round(sim * 100, 1),
            "skill_match_percentage": round(skill_ratio * 100, 1),
            "completeness_score": round(completeness * 100, 1),
            "target_role": target_role,
            "candidate_skills": candidate_skills,
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "sections_found": sections_found,
            "recommendations": recommendations
        }

    def evaluate_full_pipeline(self, resume_text: str, target_role: str = None, target_job_desc: str = None, model_name: str = "Support Vector Machine"):
        """Full end-to-end evaluation pipeline matching Figure 1 system architecture."""
        classification = self.classify_resume(resume_text, model_name=model_name)
        ats_analysis = self.compute_ats_score(
            resume_text=resume_text,
            target_role=target_role or classification.get("predicted_category"),
            target_job_desc=target_job_desc
        )
        
        # Recommendations for related roles
        all_roles_scored = []
        resume_vec = self.vectorizer.transform([self.clean_text(resume_text)])
        for role, data in self.categories.items():
            role_vec = self.vectorizer.transform([self.clean_text(f"{role} " + " ".join(data["skills"]))])
            score = float(cosine_similarity(resume_vec, role_vec)[0][0]) * 100
            all_roles_scored.append({
                "role": role,
                "fit_score": round(score, 1),
                "matched_skills_count": len([s for s in data["skills"] if s in ats_analysis["candidate_skills"]])
            })
        all_roles_scored.sort(key=lambda x: x["fit_score"], reverse=True)
        
        return {
            "classification": classification,
            "ats_analysis": ats_analysis,
            "recommended_roles": all_roles_scored[:5],
            "raw_text_preview": (resume_text[:400] + "...") if len(resume_text) > 400 else resume_text
        }

    def batch_screen_candidates(self, candidates: list, target_role: str = None, target_job_desc: str = None):
        """Recruiter module: rank a batch of candidate resumes against a job description."""
        ranked = []
        for cand in candidates:
            name = cand.get("name", "Applicant")
            text = cand.get("text", "")
            eval_res = self.evaluate_full_pipeline(text, target_role, target_job_desc)
            ranked.append({
                "name": name,
                "predicted_role": eval_res["classification"]["predicted_category"],
                "ats_score": eval_res["ats_analysis"]["ats_score"],
                "verdict": eval_res["ats_analysis"]["verdict"],
                "verdict_badge": eval_res["ats_analysis"]["verdict_badge"],
                "matched_skills": eval_res["ats_analysis"]["matched_skills"],
                "missing_skills": eval_res["ats_analysis"]["missing_skills"],
                "status": "Shortlisted" if eval_res["ats_analysis"]["ats_score"] >= 68 else ("Under Review" if eval_res["ats_analysis"]["ats_score"] >= 50 else "Rejected")
            })
        ranked.sort(key=lambda x: x["ats_score"], reverse=True)
        return ranked

# Singleton instance
engine = ResumeScreeningEngine()
