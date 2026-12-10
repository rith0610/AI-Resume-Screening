"""
AI-Based Resume Screening and Job Recommendation - Flask Web Application & API
Research Reference: Nakul Jain & Mannat Pal, Indian Journal of Computer Science and Technology, 2026.
"""

import os
import io
import json
from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
from model_engine import engine

app = Flask(__name__)
CORS(app)

# Max upload size: 16 MB
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

@app.route('/')
def index():
    """Render the main single page application."""
    return render_template('index.html', metadata=engine.metadata)

@app.route('/health', methods=['GET'])
def health_check():
    """Lightweight health check endpoint for Render and UptimeRobot."""
    ready = engine.vectorizer is not None and len(engine.models) == 4
    status_code = 200 if ready else 503
    return jsonify({"status": "ok" if ready else "error", "models_loaded": len(engine.models)}), status_code

@app.route('/api/metadata', methods=['GET'])
def get_metadata():
    """Return model benchmark metrics, categories, and research information."""
    return jsonify(engine.metadata)

@app.route('/api/analyze', methods=['POST'])
def analyze_resume():
    """
    Analyze resume via text upload or file upload (PDF/TXT).
    Parameters:
      - file: uploaded PDF/TXT file (optional)
      - resume_text: raw text (optional if file provided)
      - target_role: string (optional)
      - target_job_desc: string (optional)
      - model_name: Support Vector Machine | Random Forest | Logistic Regression | Decision Tree
    """
    resume_text = ""
    filename = ""
    
    # Check if a file was uploaded
    if 'file' in request.files:
        uploaded_file = request.files['file']
        if uploaded_file.filename != '':
            filename = uploaded_file.filename
            ext = os.path.splitext(filename)[1].lower()
            if ext == '.pdf':
                file_bytes = uploaded_file.read()
                resume_text = engine.extract_text_from_pdf(file_bytes)
            else:
                # Text or other format
                resume_text = uploaded_file.read().decode('utf-8', errors='ignore')

    # Fallback to text passed in form or JSON body
    if not resume_text:
        if request.is_json:
            data = request.get_json() or {}
            resume_text = data.get('resume_text', '')
            target_role = data.get('target_role')
            target_job_desc = data.get('target_job_desc')
            model_name = data.get('model_name', 'Support Vector Machine')
        else:
            resume_text = request.form.get('resume_text', '')
            target_role = request.form.get('target_role')
            target_job_desc = request.form.get('target_job_desc')
            model_name = request.form.get('model_name', 'Support Vector Machine')
    else:
        target_role = request.form.get('target_role')
        target_job_desc = request.form.get('target_job_desc')
        model_name = request.form.get('model_name', 'Support Vector Machine')

    if not resume_text or not resume_text.strip():
        return jsonify({"error": "No resume text could be found or extracted. Please paste text or upload a valid PDF/TXT file."}), 400

    results = engine.evaluate_full_pipeline(
        resume_text=resume_text,
        target_role=target_role,
        target_job_desc=target_job_desc,
        model_name=model_name
    )
    results["filename"] = filename or "Pasted Resume Text"
    return jsonify(results)

@app.route('/api/compare-models', methods=['POST'])
def compare_models():
    """Run text against all 4 models simultaneously for comparative insight."""
    if request.is_json:
        data = request.get_json() or {}
        text = data.get('resume_text', '')
    else:
        text = request.form.get('resume_text', '')
        
    if not text.strip():
        return jsonify({"error": "Empty text provided"}), 400
        
    results = {}
    for model_name in ["Support Vector Machine", "Random Forest", "Logistic Regression", "Decision Tree"]:
        classification = engine.classify_resume(text, model_name=model_name)
        metrics = engine.metadata.get("metrics_table", {}).get(model_name, {})
        results[model_name] = {
            "predicted_category": classification.get("predicted_category"),
            "top_roles": classification.get("top_roles", []),
            "accuracy": metrics.get("accuracy"),
            "f1_score": metrics.get("f1_score"),
            "training_time": metrics.get("training_time_sec")
        }
    return jsonify(results)

@app.route('/api/batch-screen', methods=['POST'])
def batch_screen():
    """Recruiter tool: screen and rank multiple candidates."""
    target_role = request.form.get('target_role')
    target_job_desc = request.form.get('target_job_desc')
    
    candidates = []
    
    # Multiple files uploaded
    if 'files' in request.files:
        files = request.files.getlist('files')
        for f in files:
            if f.filename:
                ext = os.path.splitext(f.filename)[1].lower()
                if ext == '.pdf':
                    txt = engine.extract_text_from_pdf(f.read())
                else:
                    txt = f.read().decode('utf-8', errors='ignore')
                name = os.path.splitext(f.filename)[0].replace('_', ' ').title()
                candidates.append({"name": name, "text": txt})
                
    # If JSON list of candidates passed
    if request.is_json:
        data = request.get_json() or {}
        target_role = data.get('target_role')
        target_job_desc = data.get('target_job_desc')
        candidates = data.get('candidates', [])

    if not candidates:
        return jsonify({"error": "No candidate resumes received for batch screening."}), 400

    ranked_results = engine.batch_screen_candidates(candidates, target_role, target_job_desc)
    return jsonify({
        "target_role": target_role or "Best Matching Roles",
        "total_screened": len(ranked_results),
        "candidates": ranked_results
    })

@app.route('/api/sample-resume/<name>', methods=['GET'])
def get_sample_resume(name):
    """Fetch sample resume content by name."""
    sample_files = {
        "data_science": "static/sample_resumes/data_scientist_sample.txt",
        "java_developer": "static/sample_resumes/java_developer_sample.txt",
        "devops_engineer": "static/sample_resumes/devops_engineer_sample.txt",
        "python_developer": "static/sample_resumes/python_developer_sample.txt",
        "hr_specialist": "static/sample_resumes/hr_specialist_sample.txt"
    }
    file_path = sample_files.get(name)
    if not file_path or not os.path.exists(file_path):
        return jsonify({"error": "Sample resume not found"}), 404
        
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    return jsonify({"name": name, "content": content})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"Starting AI Resume Screening Platform on http://127.0.0.1:{port} ...")
    app.run(host='0.0.0.0', port=port, debug=False)
