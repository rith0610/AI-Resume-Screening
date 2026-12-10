/**
 * Main Application Logic for AI Resume Screening & Recommendation Platform
 */

let selectedFile = null;
let currentActiveTab = 'screenerTab';

document.addEventListener('DOMContentLoaded', () => {
  initDropzone();
  initTabNavigation();
  initSampleResumes();
  initFormSubmit();
  initBatchScreening();
  initModelComparison();
  initAllCharts(); // from charts.js
});

// Tab Navigation
function initTabNavigation() {
  const tabs = [
    { btnId: 'tabBtnScreener', contentId: 'viewScreener' },
    { btnId: 'tabBtnRecruiter', contentId: 'viewRecruiter' },
    { btnId: 'tabBtnComparison', contentId: 'viewComparison' },
    { btnId: 'tabBtnAnalytics', contentId: 'viewAnalytics' },
    { btnId: 'tabBtnMethodology', contentId: 'viewMethodology' }
  ];

  tabs.forEach(tab => {
    const btn = document.getElementById(tab.btnId);
    if (!btn) return;
    btn.addEventListener('click', () => {
      // Deactivate all
      tabs.forEach(t => {
        document.getElementById(t.btnId)?.classList.remove('active', 'text-indigo-600', 'border-indigo-600');
        document.getElementById(t.btnId)?.classList.add('text-slate-500', 'border-transparent');
        document.getElementById(t.contentId)?.classList.add('hidden');
      });

      // Activate clicked
      btn.classList.add('active', 'text-indigo-600', 'border-indigo-600');
      btn.classList.remove('text-slate-500', 'border-transparent');
      document.getElementById(tab.contentId)?.classList.remove('hidden');

      // Re-render charts if analytics view opened
      if (tab.contentId === 'viewAnalytics') {
        setTimeout(initAllCharts, 50);
      }
    });
  });
}

// Drag & Drop Zone Setup
function initDropzone() {
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('resumeFileInput');
  const fileInfo = document.getElementById('fileInfoBadge');
  const fileNameDisplay = document.getElementById('uploadedFileName');
  const removeFileBtn = document.getElementById('removeFileBtn');

  if (!dropzone || !fileInput) return;

  dropzone.addEventListener('click', () => fileInput.click());

  ['dragenter', 'dragover'].forEach(eventName => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add('dragover', 'border-indigo-500', 'bg-indigo-50/50');
    });
  });

  ['dragleave', 'drop'].forEach(eventName => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove('dragover', 'border-indigo-500', 'bg-indigo-50/50');
    });
  });

  dropzone.addEventListener('drop', (e) => {
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFileSelected(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFileSelected(e.target.files[0]);
    }
  });

  removeFileBtn?.addEventListener('click', (e) => {
    e.stopPropagation();
    selectedFile = null;
    fileInput.value = '';
    fileInfo.classList.add('hidden');
    dropzone.classList.remove('hidden');
  });

  function handleFileSelected(file) {
    selectedFile = file;
    fileNameDisplay.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
    fileInfo.classList.remove('hidden');
    dropzone.classList.add('hidden');
  }
}

// Sample Resumes Fast Loader
function initSampleResumes() {
  const sampleBtns = document.querySelectorAll('.sample-resume-btn');
  const textArea = document.getElementById('resumeTextInput');
  const fileInfo = document.getElementById('fileInfoBadge');
  const dropzone = document.getElementById('dropzone');

  sampleBtns.forEach(btn => {
    btn.addEventListener('click', async () => {
      const sampleKey = btn.getAttribute('data-sample');
      try {
        btn.classList.add('opacity-75');
        const res = await fetch(`/api/sample-resume/${sampleKey}`);
        const data = await res.json();
        
        if (data.content) {
          // Switch to text mode and populate
          textArea.value = data.content;
          selectedFile = null;
          fileInfo?.classList.add('hidden');
          dropzone?.classList.remove('hidden');

          // Smooth scroll to analyze button
          document.getElementById('analyzeBtn')?.scrollIntoView({ behavior: 'smooth', block: 'center' });
        }
      } catch (err) {
        console.error("Error loading sample resume:", err);
      } finally {
        btn.classList.remove('opacity-75');
      }
    });
  });
}

// Form Submission & Analysis
function initFormSubmit() {
  const form = document.getElementById('screeningForm');
  const analyzeBtn = document.getElementById('analyzeBtn');
  const btnSpinner = document.getElementById('btnSpinner');
  const btnText = document.getElementById('btnText');
  const resultsSection = document.getElementById('resultsSection');

  if (!form) return;

  form.addEventListener('submit', async (e) => {
    e.preventDefault();

    const resumeText = document.getElementById('resumeTextInput').value.trim();
    if (!selectedFile && !resumeText) {
      alert("Please upload a resume file (PDF/TXT) or paste your resume text.");
      return;
    }

    const targetRole = document.getElementById('targetRoleSelect').value;
    const targetJobDesc = document.getElementById('targetJobDescInput').value.trim();
    const modelName = document.querySelector('input[name="modelChoice"]:checked')?.value || 'Support Vector Machine';

    const formData = new FormData();
    if (selectedFile) {
      formData.append('file', selectedFile);
    } else {
      formData.append('resume_text', resumeText);
    }
    if (targetRole) formData.append('target_role', targetRole);
    if (targetJobDesc) formData.append('target_job_desc', targetJobDesc);
    formData.append('model_name', modelName);

    // Show loading UI
    btnSpinner.classList.remove('hidden');
    btnText.textContent = "Analyzing with AI...";
    analyzeBtn.disabled = true;

    try {
      const response = await fetch('/api/analyze', {
        method: 'POST',
        body: formData
      });
      const data = await response.json();

      if (data.error) {
        alert("Analysis Error: " + data.error);
        return;
      }

      displayResults(data);
      resultsSection.classList.remove('hidden');
      resultsSection.scrollIntoView({ behavior: 'smooth' });
    } catch (err) {
      console.error("Submission failed:", err);
      alert("Failed to connect to the analysis engine. Please try again.");
    } finally {
      btnSpinner.classList.add('hidden');
      btnText.textContent = "Run AI Resume Screening";
      analyzeBtn.disabled = false;
    }
  });
}

function displayResults(data) {
  const { classification, ats_analysis, recommended_roles, filename } = data;

  // Header details
  document.getElementById('resFileName').textContent = filename || 'Candidate Resume';
  document.getElementById('resModelUsed').textContent = classification.model_used;
  document.getElementById('resPredictedRole').textContent = classification.predicted_category;

  // ATS Score Circle with dynamic gradient
  const score = ats_analysis.ats_score;
  const scoreNumber = document.getElementById('resAtsScore');
  scoreNumber.textContent = score;

  const scoreCircle = document.getElementById('scoreCircleRing');
  let strokeColor = '#10b981'; // Green
  if (score < 50) strokeColor = '#ef4444'; // Red
  else if (score < 70) strokeColor = '#f59e0b'; // Amber
  else if (score < 82) strokeColor = '#3b82f6'; // Blue

  scoreCircle.style.background = `conic-gradient(${strokeColor} ${score * 3.6}deg, #e2e8f0 0deg)`;

  // Verdict Pill
  const verdictBadge = document.getElementById('resVerdictBadge');
  verdictBadge.textContent = ats_analysis.verdict;
  verdictBadge.className = `px-3 py-1 rounded-full text-xs font-semibold uppercase tracking-wider ${getBadgeClass(ats_analysis.verdict_badge)}`;
  document.getElementById('resVerdictDesc').textContent = ats_analysis.verdict_description;

  // Key Submetrics
  document.getElementById('resCosineSim').textContent = `${ats_analysis.cosine_similarity}%`;
  document.getElementById('resSkillMatch').textContent = `${ats_analysis.skill_match_percentage}%`;
  document.getElementById('resCompleteness').textContent = `${ats_analysis.completeness_score}%`;

  // Extracted Skills
  renderSkillChips('containerMatchedSkills', ats_analysis.matched_skills, 'badge-matched', '<i class="fa-solid fa-check text-xs"></i>');
  renderSkillChips('containerMissingSkills', ats_analysis.missing_skills, 'badge-missing', '<i class="fa-solid fa-plus text-xs"></i>');
  renderSkillChips('containerCandidateSkills', ats_analysis.candidate_skills, 'badge-general', '<i class="fa-solid fa-code text-xs"></i>');

  // Recommendations List
  const recContainer = document.getElementById('containerRecommendations');
  recContainer.innerHTML = '';
  (ats_analysis.recommendations || []).forEach(rec => {
    const li = document.createElement('li');
    li.className = 'flex items-start gap-2.5 text-sm text-slate-700';
    li.innerHTML = `<span class="mt-0.5 text-indigo-600"><i class="fa-solid fa-circle-arrow-right"></i></span><span>${rec}</span>`;
    recContainer.appendChild(li);
  });

  // Section Checklist
  const checkContainer = document.getElementById('containerSectionChecklist');
  checkContainer.innerHTML = '';
  for (const [section, found] of Object.entries(ats_analysis.sections_found || {})) {
    const div = document.createElement('div');
    div.className = `flex items-center justify-between p-2 rounded-lg text-xs font-medium ${found ? 'bg-emerald-50 text-emerald-800' : 'bg-rose-50 text-rose-800'}`;
    div.innerHTML = `
      <span>${section}</span>
      <i class="fa-solid ${found ? 'fa-circle-check text-emerald-600' : 'fa-circle-xmark text-rose-500'}"></i>
    `;
    checkContainer.appendChild(div);
  }

  // Recommended Alternate Roles
  const rolesContainer = document.getElementById('containerRecommendedRoles');
  rolesContainer.innerHTML = '';
  (recommended_roles || []).forEach(roleItem => {
    const roleDiv = document.createElement('div');
    roleDiv.className = 'p-3 bg-slate-50 border border-slate-200/80 rounded-xl flex items-center justify-between';
    roleDiv.innerHTML = `
      <div>
        <h5 class="text-sm font-semibold text-slate-800">${roleItem.role}</h5>
        <span class="text-xs text-slate-500">${roleItem.matched_skills_count} matching core skills</span>
      </div>
      <div class="text-right">
        <span class="text-sm font-bold text-indigo-600">${roleItem.fit_score}%</span>
        <div class="w-20 bg-slate-200 h-1.5 rounded-full mt-1 overflow-hidden">
          <div class="bg-indigo-600 h-full rounded-full" style="width: ${Math.min(roleItem.fit_score, 100)}%"></div>
        </div>
      </div>
    `;
    rolesContainer.appendChild(roleDiv);
  });
}

function renderSkillChips(containerId, skillsList, badgeClass, iconHtml = '') {
  const container = document.getElementById(containerId);
  if (!container) return;
  container.innerHTML = '';

  if (!skillsList || skillsList.length === 0) {
    container.innerHTML = '<span class="text-xs text-slate-400 italic">None detected</span>';
    return;
  }

  skillsList.forEach(skill => {
    const span = document.createElement('span');
    span.className = `badge-skill ${badgeClass}`;
    span.innerHTML = `${iconHtml} ${skill}`;
    container.appendChild(span);
  });
}

function getBadgeClass(badge) {
  switch (badge) {
    case 'success': return 'bg-emerald-100 text-emerald-800 border border-emerald-300';
    case 'primary': return 'bg-blue-100 text-blue-800 border border-blue-300';
    case 'warning': return 'bg-amber-100 text-amber-800 border border-amber-300';
    case 'danger': return 'bg-rose-100 text-rose-800 border border-rose-300';
    default: return 'bg-slate-100 text-slate-800 border border-slate-300';
  }
}

// Recruiter Batch Screening Module
function initBatchScreening() {
  const batchFilesInput = document.getElementById('batchFilesInput');
  const batchSubmitBtn = document.getElementById('batchSubmitBtn');
  const batchResultsTable = document.getElementById('batchResultsTable');
  const batchTableBody = document.getElementById('batchTableBody');
  const batchCountBadge = document.getElementById('batchCountBadge');

  if (!batchSubmitBtn) return;

  batchSubmitBtn.addEventListener('click', async () => {
    const files = batchFilesInput.files;
    if (!files || files.length === 0) {
      alert("Please select one or more resume files for bulk screening.");
      return;
    }

    const targetRole = document.getElementById('batchTargetRoleSelect').value;
    const targetJobDesc = document.getElementById('batchTargetJobDescInput').value.trim();

    const formData = new FormData();
    for (let i = 0; i < files.length; i++) {
      formData.append('files', files[i]);
    }
    if (targetRole) formData.append('target_role', targetRole);
    if (targetJobDesc) formData.append('target_job_desc', targetJobDesc);

    batchSubmitBtn.disabled = true;
    batchSubmitBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin mr-2"></i> Screening Candidate Pool...';

    try {
      const res = await fetch('/api/batch-screen', {
        method: 'POST',
        body: formData
      });
      const data = await res.json();

      if (data.error) {
        alert("Batch Screening Error: " + data.error);
        return;
      }

      batchTableBody.innerHTML = '';
      batchCountBadge.textContent = `${data.total_screened} candidates screened`;

      data.candidates.forEach((cand, idx) => {
        const tr = document.createElement('tr');
        tr.className = 'hover:bg-slate-50 transition border-b border-slate-100';
        
        let statusBadge = 'bg-emerald-100 text-emerald-800';
        if (cand.status === 'Under Review') statusBadge = 'bg-amber-100 text-amber-800';
        if (cand.status === 'Rejected') statusBadge = 'bg-rose-100 text-rose-800';

        tr.innerHTML = `
          <td class="py-3 px-4 text-xs font-bold text-slate-400">#${idx + 1}</td>
          <td class="py-3 px-4 font-semibold text-slate-800 text-sm">${cand.name}</td>
          <td class="py-3 px-4 text-xs text-slate-600">${cand.predicted_role}</td>
          <td class="py-3 px-4">
            <span class="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-bold ${cand.ats_score >= 70 ? 'bg-indigo-50 text-indigo-700' : 'bg-slate-100 text-slate-700'}">
              ${cand.ats_score}%
            </span>
          </td>
          <td class="py-3 px-4 text-xs">
            <span class="text-emerald-700 font-medium">${cand.matched_skills.slice(0, 3).join(', ') || 'None'}</span>
            ${cand.matched_skills.length > 3 ? `<span class="text-slate-400"> +${cand.matched_skills.length - 3}</span>` : ''}
          </td>
          <td class="py-3 px-4">
            <span class="px-2.5 py-1 rounded-full text-xs font-semibold ${statusBadge}">
              ${cand.status}
            </span>
          </td>
        `;
        batchTableBody.appendChild(tr);
      });

      batchResultsTable.classList.remove('hidden');
    } catch (err) {
      console.error("Batch screening failed:", err);
      alert("Failed to process candidate resumes.");
    } finally {
      batchSubmitBtn.disabled = false;
      batchSubmitBtn.innerHTML = '<i class="fa-solid fa-layer-group mr-2"></i> Screen All Candidates';
    }
  });
}

// Side-by-Side Model Comparison Module
function initModelComparison() {
  const compBtn = document.getElementById('runComparisonBtn');
  const compText = document.getElementById('comparisonTextInput');
  const compContainer = document.getElementById('comparisonResultsGrid');

  if (!compBtn) return;

  compBtn.addEventListener('click', async () => {
    const text = compText.value.trim();
    if (!text) {
      alert("Please provide resume text to benchmark across the 4 models.");
      return;
    }

    compBtn.disabled = true;
    compBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin mr-2"></i> Benchmarking Models...';

    try {
      const res = await fetch('/api/compare-models', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ resume_text: text })
      });
      const data = await res.json();

      compContainer.innerHTML = '';
      for (const [modelName, info] of Object.entries(data)) {
        const isBest = modelName === 'Support Vector Machine';
        const card = document.createElement('div');
        card.className = `p-5 rounded-2xl border transition-all ${isBest ? 'bg-indigo-50/70 border-indigo-300 ring-2 ring-indigo-500/20 shadow-md' : 'bg-white border-slate-200'}`;
        card.innerHTML = `
          <div class="flex items-center justify-between mb-3">
            <h4 class="font-bold text-slate-800 text-sm">${modelName}</h4>
            ${isBest ? '<span class="px-2 py-0.5 bg-indigo-600 text-white text-[10px] font-bold rounded-full uppercase">Best Model</span>' : ''}
          </div>
          <div class="mb-3">
            <span class="text-xs text-slate-500 block">Classified Prediction:</span>
            <span class="text-base font-bold text-indigo-700">${info.predicted_category}</span>
          </div>
          <div class="grid grid-cols-3 gap-2 pt-3 border-t border-slate-200/60 text-center">
            <div>
              <span class="text-[11px] text-slate-400 block">Accuracy</span>
              <span class="text-xs font-bold text-slate-700">${info.accuracy}%</span>
            </div>
            <div>
              <span class="text-[11px] text-slate-400 block">F1 Score</span>
              <span class="text-xs font-bold text-slate-700">${info.f1_score}%</span>
            </div>
            <div>
              <span class="text-[11px] text-slate-400 block">Train Time</span>
              <span class="text-xs font-bold text-slate-700">${info.training_time}s</span>
            </div>
          </div>
        `;
        compContainer.appendChild(card);
      }
      compContainer.classList.remove('hidden');
    } catch (err) {
      console.error("Comparison error:", err);
    } finally {
      compBtn.disabled = false;
      compBtn.innerHTML = '<i class="fa-solid fa-code-compare mr-2"></i> Compare All 4 Models';
    }
  });
}
