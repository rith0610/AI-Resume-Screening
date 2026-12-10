# AI-Based Resume Screening and Job Recommendation Platform

A production-grade, full-stack AI platform for automated resume screening, competency extraction, ATS compatibility scoring, and intelligent job recommendation based on the research paper:

> **"AI-Based Resume Screening and Job Recommendation"**  
> *Nakul Jain & Mannat Pal* (Chitkara University, Rajpura, Punjab, India)  
> *Indian Journal of Computer Science and Technology*, Volume 5, Issue 1, pp. 649–655, 2026.  
> DOI: [10.59256/indjcst.20260501077](https://www.doi.org/10.59256/indjcst.20260501077)

---

## 🚀 Key Features

### 1. Multi-Format Resume Ingestion & Parsing
- **PDF & TXT Uploads**: Drag-and-drop parsing powered by `pypdf` with instant text extraction.
- **Direct Paste Support**: Quick text evaluation box for pasted resume content.
- **1-Click Test Samples**: Pre-built candidate profiles (Data Science, Java Developer, DevOps, Python Developer, HR Specialist) for instantaneous testing.

### 2. High-Accuracy NLP & Machine Learning Engine
- **Preprocessing Pipeline**: Lowercase normalization, URL & email scrubbing, special symbol cleaning, stop-word removal, and tokenization.
- **TF-IDF Vectorization**: Sublinear term frequency scaling across 3,500+ n-gram features (unigrams & bigrams).
- **4 Supervised Classifiers**:
  - **Support Vector Machine (SVM)** (Calibrated LinearSVC): Best-performing model as proven in the paper (**99.5% Accuracy**, 0.75s training time).
  - **Random Forest**: Ensemble classifier with 100 decision trees (99.5% Accuracy).
  - **Logistic Regression**: High-speed probabilistic classification (99.5% Accuracy).
  - **Decision Tree**: Fast baseline model (73.0% Accuracy, highlighting overfitting analysis).

### 3. Comprehensive ATS Compatibility & Gap Analysis
- **Dynamic Circular ATS Score Gauge (0–100%)**: Calibrated against TF-IDF cosine similarity, required domain competencies, and resume section completeness.
- **Readiness Tiers**:
  - `Exceptional Fit (82–100%)`
  - `Strong Match (68–81%)`
  - `Moderate Match (50–67%)`
  - `Low Alignment (<50%)`
- **Visual Competency Badges**:
  - 🟩 **Matched Required Skills**
  - 🟧 **Missing Keywords & Gaps** (Actionable ATS advice)
  - ⬜ **Detected Candidate Skills**
- **Section Completeness Checklist**: Real-time detection of Experience, Education, Skills, Projects, and Contact details.
- **Actionable AI Recommendations**: Tailored suggestions to pass automated Applicant Tracking Systems.

### 4. Recruiter Batch Screening Hub
- Upload candidate resume pools (multiple PDFs / TXTs) in bulk.
- Compare all applicants against a target job role or job description.
- Auto-generated **Screening Ranking Leaderboard** with candidate names, scores, matched skills, and shortlisting badges (`Shortlisted`, `Under Review`, `Rejected`).

### 5. Side-by-Side Model Benchmark Lab
- Test any resume profile across all 4 machine learning algorithms simultaneously.
- Compare predictions, confidence divergences, and training speed to empirically validate why SVM outperforms other models.

### 6. Interactive Research Visualizations (Chart.js)
- **Table 1**: Model Performance Comparison (Accuracy, Precision, Recall, F1-Score, Training Time, 5-Fold Cross-Validation).
- **Radar Chart**: 4-metric model performance comparison.
- **Figure 2 Line Graph**: Model training time benchmarks.
- **25-Category Distribution Chart**: Visual representation of the 1,000 resumes across all 25 Kaggle job roles.
- **ROC Curves**: Macro AUC comparison curves for probabilistic classifiers.

---

## 📁 Project Structure

```
AI RESUME/
├── app.py                     # Flask web server & REST API
├── model_engine.py            # NLP preprocessing, TF-IDF vectorizer, ML models, ATS scoring
├── dataset_builder.py         # Kaggle 25-category dataset generator and model trainer
├── run_app.bat                # 1-Click launcher for Windows
├── requirements.txt           # Python package dependencies
├── README.md                  # Project documentation
├── ai_based_resume_screening_and_job_recommendation.pdf # Research paper
├── models/                    # Serialized models and metadata
│   ├── tfidf_vectorizer.joblib
│   ├── svm_model.joblib
│   ├── rf_model.joblib
│   ├── lr_model.joblib
│   ├── dt_model.joblib
│   ├── label_encoder.joblib
│   └── metadata.json
├── static/
│   ├── css/
│   │   └── style.css          # Glassmorphism design & animations
│   ├── js/
│   │   ├── app.js             # UI state, form handlers, batch screener
│   │   └── charts.js          # Interactive Chart.js graphs
│   └── sample_resumes/        # Pre-built testing resumes
│       ├── data_scientist_sample.txt
│       ├── java_developer_sample.txt
│       ├── devops_engineer_sample.txt
│       ├── python_developer_sample.txt
│       └── hr_specialist_sample.txt
└── templates/
    └── index.html             # Single-page dashboard application
```

---

## ⚡ How to Run

### Method 1: 1-Click Launch (Recommended for Windows)
Simply double-click:
```bash
run_app.bat
```
This automatically launches the application and opens your browser at `http://127.0.0.1:5000`.

### Method 2: Command Line
1. Activate your environment or ensure dependencies are installed:
   ```bash
   pip install -r requirements.txt
   ```
2. Start the server:
   ```bash
   python app.py
   ```
3. Open your browser and navigate to:
   ```
   http://127.0.0.1:5000
   ```

---

## 📊 Covered 25 Job Domains (Kaggle Dataset)

1. Java Developer (88)
2. Testing (71)
3. DevOps Engineer (56)
4. Python Developer (48)
5. Web Designing (46)
6. HR (45)
7. Hadoop (44)
8. Blockchain (43)
9. Mechanical Engineer (42)
10. Data Science (42)
11. ETL Developer (41)
12. Operations Manager (41)
13. Sales (40)
14. Arts & Graphic Design (39)
15. Database Administration (33)
16. Health and Fitness (32)
17. PMO (Project Management) (31)
18. Electrical Engineering (31)
19. Business Analyst (29)
20. Automation Testing (29)
21. DotNet Developer (28)
22. Network Security Engineer (27)
23. Civil Engineer (26)
24. SAP Developer (25)
25. Advocate / Legal (23)

---

## 📜 Citation

```bibtex
@article{jain2026resume,
  author    = {Nakul Jain and Mannat Pal},
  title     = {AI-Based Resume Screening and Job Recommendation},
  journal   = {Indian Journal of Computer Science and Technology},
  volume    = {5},
  number    = {1},
  pages     = {649--655},
  year      = {2026},
  doi       = {10.59256/indjcst.20260501077}
}
```
