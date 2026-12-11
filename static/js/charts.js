/**
 * Interactive Chart.js Initializations for AI Resume Screening Platform
 * Reproducing exact charts & metrics from:
 * "AI-Based Resume Screening and Job Recommendation" (Nakul Jain & Mannat Pal, 2026)
 */

let radarChartInstance = null;
let trainTimeChartInstance = null;
let categoryDistChartInstance = null;
let rocChartInstance = null;

async function initAllCharts() {
  try {
    const res = await fetch('/api/metadata');
    const data = await res.json();
    
    renderRadarChart(data.metrics_table);
    renderTrainTimeChart(data.metrics_table);
    renderCategoryDistChart(data.category_counts);
    renderROCChart(data.roc_data);
  } catch (err) {
    console.error("Failed to load metadata for charts:", err);
  }
}

function renderRadarChart(metrics) {
  const ctx = document.getElementById('modelRadarChart');
  if (!ctx) return;
  if (radarChartInstance) radarChartInstance.destroy();

  const labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score'];
  
  const getMetricsArray = (modelName, fallbackAcc, fallbackPrec, fallbackRec, fallbackF1) => {
    const m = metrics && metrics[modelName];
    if (m) {
      return [m.accuracy, m.precision, m.recall, m.f1_score];
    }
    return [fallbackAcc, fallbackPrec, fallbackRec, fallbackF1];
  };

  radarChartInstance = new Chart(ctx, {
    type: 'radar',
    data: {
      labels: labels,
      datasets: [
        {
          label: 'Support Vector Machine (SVM)',
          data: getMetricsArray('Support Vector Machine', 95.6, 95.8, 95.6, 95.6),
          borderColor: '#4f46e5',
          backgroundColor: 'rgba(79, 70, 229, 0.25)',
          borderWidth: 2.5,
          pointBackgroundColor: '#4f46e5',
          pointHoverRadius: 6
        },
        {
          label: 'Random Forest',
          data: getMetricsArray('Random Forest', 91.9, 92.2, 91.9, 91.9),
          borderColor: '#10b981',
          backgroundColor: 'rgba(16, 185, 129, 0.2)',
          borderWidth: 2,
          pointBackgroundColor: '#10b981'
        },
        {
          label: 'Logistic Regression',
          data: getMetricsArray('Logistic Regression', 94.8, 95.1, 94.8, 94.8),
          borderColor: '#06b6d4',
          backgroundColor: 'rgba(6, 182, 212, 0.2)',
          borderWidth: 2,
          pointBackgroundColor: '#06b6d4'
        },
        {
          label: 'Decision Tree',
          data: getMetricsArray('Decision Tree', 75.5, 76.3, 75.5, 75.7),
          borderColor: '#ef4444',
          backgroundColor: 'rgba(239, 68, 68, 0.18)',
          borderWidth: 2,
          pointBackgroundColor: '#ef4444'
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          position: 'bottom',
          labels: { boxWidth: 14, font: { family: 'Plus Jakarta Sans', size: 12 } }
        },
        tooltip: {
          callbacks: {
            label: (ctx) => `${ctx.dataset.label}: ${ctx.raw}%`
          }
        }
      },
      scales: {
        r: {
          min: 65,
          max: 100,
          ticks: { stepSize: 5, backdropColor: 'transparent', font: { size: 11 } },
          grid: { color: 'rgba(226, 232, 240, 0.8)' },
          angleLines: { color: 'rgba(226, 232, 240, 0.8)' },
          pointLabels: { font: { family: 'Plus Jakarta Sans', size: 13, weight: '600' } }
        }
      }
    }
  });
}

function renderTrainTimeChart(metrics) {
  const ctx = document.getElementById('trainTimeChart');
  if (!ctx) return;
  if (trainTimeChartInstance) trainTimeChartInstance.destroy();

  const models = ['Decision Tree', 'Support Vector Machine', 'Logistic Regression', 'Random Forest'];
  const times = models.map(m => {
    if (metrics && metrics[m] && metrics[m].training_time_sec !== undefined) {
      return metrics[m].training_time_sec;
    }
    // Defaults from Paper Table 1 / Fig 2
    const defs = { 'Decision Tree': 0.23, 'Support Vector Machine': 0.416, 'Logistic Regression': 0.101, 'Random Forest': 0.714 };
    return defs[m] || 1.0;
  });

  trainTimeChartInstance = new Chart(ctx, {
    type: 'line',
    data: {
      labels: models,
      datasets: [{
        label: 'Training Time (seconds)',
        data: times,
        borderColor: '#4f46e5',
        backgroundColor: 'rgba(79, 70, 229, 0.1)',
        borderWidth: 3,
        pointBackgroundColor: '#4f46e5',
        pointBorderColor: '#fff',
        pointBorderWidth: 2,
        pointRadius: 6,
        pointHoverRadius: 8,
        tension: 0.35,
        fill: true
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (ctx) => ` Training Duration: ${ctx.raw}s`
          }
        }
      },
      scales: {
        y: {
          beginAtZero: true,
          title: { display: true, text: 'Time (seconds)', font: { family: 'Plus Jakarta Sans', size: 12 } },
          grid: { color: 'rgba(226, 232, 240, 0.6)' }
        },
        x: {
          grid: { display: false },
          ticks: { font: { family: 'Plus Jakarta Sans', weight: '500' } }
        }
      }
    }
  });
}

function renderCategoryDistChart(categoryCounts) {
  const ctx = document.getElementById('categoryDistChart');
  if (!ctx) return;
  if (categoryDistChartInstance) categoryDistChartInstance.destroy();

  const labels = Object.keys(categoryCounts || {});
  const values = Object.values(categoryCounts || {});

  // Sort by count descending
  const combined = labels.map((label, i) => ({ label, count: values[i] }));
  combined.sort((a, b) => b.count - a.count);

  categoryDistChartInstance = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: combined.map(c => c.label),
      datasets: [{
        label: 'Resumes Count',
        data: combined.map(c => c.count),
        backgroundColor: combined.map((_, idx) => {
          const colors = [
            '#6366f1', '#3b82f6', '#0ea5e9', '#06b6d4', '#14b8a6',
            '#10b981', '#84cc16', '#eab308', '#f97316', '#ef4444',
            '#ec4899', '#d946ef', '#a855f7', '#8b5cf6', '#6366f1'
          ];
          return colors[idx % colors.length];
        }),
        borderRadius: 4
      }]
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (ctx) => ` ${ctx.raw} resumes (${((ctx.raw / 1000) * 100).toFixed(1)}% of total)`
          }
        }
      },
      scales: {
        x: {
          beginAtZero: true,
          max: 100,
          title: { display: true, text: 'Number of Resumes (Total N=1000)', font: { size: 11 } },
          grid: { color: 'rgba(226, 232, 240, 0.6)' }
        },
        y: {
          ticks: { font: { size: 11, family: 'Plus Jakarta Sans' } },
          grid: { display: false }
        }
      }
    }
  });
}

function renderROCChart(rocData) {
  const ctx = document.getElementById('rocChart');
  if (!ctx) return;
  if (rocChartInstance) rocChartInstance.destroy();

  const datasets = [];
  const palette = {
    'Support Vector Machine': { color: '#4f46e5', width: 2.5 },
    'Random Forest': { color: '#10b981', width: 2 },
    'Logistic Regression': { color: '#06b6d4', width: 2 },
    'Decision Tree': { color: '#ef4444', width: 2 }
  };

  if (rocData) {
    for (const [modelName, info] of Object.entries(rocData)) {
      const pts = (info.fpr || []).map((x, i) => ({ x: x, y: (info.tpr || [])[i] }));
      const style = palette[modelName] || { color: '#6366f1', width: 2 };
      datasets.push({
        label: `${modelName} (AUC = ${info.auc})`,
        data: pts,
        borderColor: style.color,
        borderWidth: style.width,
        pointRadius: 0,
        fill: false,
        tension: 0.2
      });
    }
  }

  // Baseline diagonal (random classifier)
  datasets.push({
    label: 'Random Guess (AUC = 0.50)',
    data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
    borderColor: '#94a3b8',
    borderWidth: 1.5,
    borderDash: [5, 5],
    pointRadius: 0,
    fill: false
  });

  rocChartInstance = new Chart(ctx, {
    type: 'line',
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          position: 'bottom',
          labels: { boxWidth: 14, font: { family: 'Plus Jakarta Sans', size: 12 } }
        }
      },
      scales: {
        x: {
          type: 'linear',
          min: 0,
          max: 1,
          title: { display: true, text: 'False Positive Rate (FPR)' },
          grid: { color: 'rgba(226, 232, 240, 0.6)' }
        },
        y: {
          type: 'linear',
          min: 0,
          max: 1,
          title: { display: true, text: 'True Positive Rate (TPR)' },
          grid: { color: 'rgba(226, 232, 240, 0.6)' }
        }
      }
    }
  });
}
