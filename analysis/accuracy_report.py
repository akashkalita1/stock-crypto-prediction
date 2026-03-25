"""
Interactive HTML accuracy report generator.
Produces a self-contained HTML file with Chart.js visualizations and a
sortable accuracy log table that can be opened directly in any browser.
"""

import json
import os

import pandas as pd


def generate_accuracy_report(
    log_path: str,
    summary: dict,
    ticker: str,
    output_dir: str,
) -> None:
    """Read the accuracy CSV and produce an interactive HTML report.

    Parameters
    ----------
    log_path : str
        Path to the per-day accuracy CSV written by
        :func:`analysis.accuracy_tracker.save_accuracy_log`.
    summary : dict
        Accuracy summary dict from
        :func:`analysis.accuracy_tracker.compute_accuracy_summary`.
    ticker : str
        Ticker symbol used in the report title and filename.
    output_dir : str
        Directory where ``accuracy_report_{ticker}.html`` is saved.
    """
    df = pd.read_csv(log_path)

    dates = df["date"].astype(str).tolist()
    date_range_start = dates[0]
    date_range_end = dates[-1]

    records = []
    for _, row in df.iterrows():
        records.append({
            "date": str(row["date"]),
            "actual": round(float(row["actual"]), 4),
            "predicted": round(float(row["predicted"]), 4),
            "direction_actual": _direction_label(row["direction_actual"]),
            "direction_pred": _direction_label(row["direction_pred"]),
            "direction_correct": _nan_safe(row["direction_correct"]),
            "pct_error": round(float(row["pct_error"]), 4),
            "within_1pct": bool(row["within_1pct"]),
            "within_5pct": bool(row["within_5pct"]),
        })

    data_json = json.dumps(records)
    summary_json = json.dumps(summary)

    html = _build_html(ticker, date_range_start, date_range_end,
                       data_json, summary_json)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"accuracy_report_{ticker}.html")
    with open(out_path, "w") as f:
        f.write(html)


def _direction_label(val) -> str:
    """Convert numeric direction to a human-readable string."""
    if pd.isna(val):
        return "N/A"
    if float(val) > 0:
        return "UP"
    if float(val) < 0:
        return "DOWN"
    return "FLAT"


def _nan_safe(val):
    """Return None for NaN so JSON encodes it as null."""
    if pd.isna(val):
        return None
    return bool(float(val) == 1.0)


def _build_html(ticker: str, date_start: str, date_end: str,
                data_json: str, summary_json: str) -> str:
    """Return the full HTML string for the accuracy report."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{ticker} Prediction Accuracy Report</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<script src="https://cdn.jsdelivr.net/npm/chartjs-plugin-annotation"></script>
<style>
*, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
  background: #0f0f0f;
  color: #e0e0e0;
  font-family: 'SF Mono', 'Fira Code', 'Cascadia Code', 'Consolas', monospace;
  line-height: 1.6;
  padding: 2rem;
}}
.container {{ max-width: 1400px; margin: 0 auto; }}

/* Header */
.report-header {{
  border-bottom: 2px solid #00ff88;
  padding-bottom: 1rem;
  margin-bottom: 2rem;
}}
.report-header h1 {{
  font-size: 2rem;
  color: #00ff88;
  letter-spacing: 0.04em;
}}
.report-header .subtitle {{
  font-size: 0.9rem;
  color: #888;
  margin-top: 0.25rem;
}}

/* Stat tiles */
.tiles {{
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 1rem;
  margin-bottom: 2rem;
}}
.tile {{
  background: #1a1a1a;
  border: 1px solid #2a2a2a;
  border-radius: 6px;
  padding: 1.25rem;
  text-align: center;
}}
.tile .label {{
  font-size: 0.75rem;
  color: #888;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  margin-bottom: 0.5rem;
}}
.tile .value {{
  font-size: 1.6rem;
  font-weight: 700;
}}

/* Charts */
.chart-card {{
  background: #1a1a1a;
  border: 1px solid #2a2a2a;
  border-left: 3px solid #00ff88;
  border-radius: 6px;
  padding: 1.5rem;
  margin-bottom: 2rem;
}}
.chart-card h2 {{
  color: #00ff88;
  font-size: 1.1rem;
  margin-bottom: 1rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
}}
.chart-wrapper {{
  position: relative;
  width: 100%;
  max-height: 450px;
}}

/* Table */
.table-wrapper {{
  max-height: 600px;
  overflow-y: auto;
  border: 1px solid #2a2a2a;
  border-radius: 6px;
}}
table {{
  width: 100%;
  border-collapse: collapse;
}}
th, td {{
  text-align: left;
  padding: 0.55rem 0.8rem;
  border-bottom: 1px solid #2a2a2a;
  font-size: 0.85rem;
  white-space: nowrap;
}}
th {{
  position: sticky;
  top: 0;
  background: #1a1a1a;
  color: #00ff88;
  font-weight: 600;
  font-size: 0.75rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  cursor: pointer;
  user-select: none;
  z-index: 1;
}}
th:hover {{ color: #fff; }}
th .sort-arrow {{ margin-left: 4px; font-size: 0.65rem; }}

@media (max-width: 900px) {{
  .tiles {{ grid-template-columns: repeat(2, 1fr); }}
  body {{ padding: 1rem; }}
}}
</style>
</head>
<body>
<div class="container">

<!-- Header -->
<div class="report-header">
  <h1>{ticker} Prediction Accuracy Report</h1>
  <div class="subtitle">{date_start} &mdash; {date_end}</div>
</div>

<!-- Stat Tiles -->
<div class="tiles" id="tiles"></div>

<!-- Chart 1: Actual vs Predicted -->
<div class="chart-card">
  <h2>Actual vs Predicted Price</h2>
  <div class="chart-wrapper">
    <canvas id="priceChart"></canvas>
  </div>
</div>

<!-- Chart 2: Daily % Error -->
<div class="chart-card">
  <h2>Daily % Error</h2>
  <div class="chart-wrapper">
    <canvas id="errorChart"></canvas>
  </div>
</div>

<!-- Accuracy Log Table -->
<div class="chart-card">
  <h2>Accuracy Log</h2>
  <div class="table-wrapper">
    <table id="logTable">
      <thead>
        <tr>
          <th data-col="date">Date <span class="sort-arrow"></span></th>
          <th data-col="actual">Actual <span class="sort-arrow"></span></th>
          <th data-col="predicted">Predicted <span class="sort-arrow"></span></th>
          <th data-col="direction_actual">Dir Actual <span class="sort-arrow"></span></th>
          <th data-col="direction_pred">Dir Predicted <span class="sort-arrow"></span></th>
          <th data-col="direction_correct">Correct <span class="sort-arrow"></span></th>
          <th data-col="pct_error">% Error <span class="sort-arrow"></span></th>
          <th data-col="within_1pct">Within 1% <span class="sort-arrow"></span></th>
          <th data-col="within_5pct">Within 5% <span class="sort-arrow"></span></th>
        </tr>
      </thead>
      <tbody id="logBody"></tbody>
    </table>
  </div>
</div>

</div>

<script>
const DATA = {data_json};
const SUMMARY = {summary_json};

/* ── Stat Tiles ──────────────────────────────────────────── */
(function() {{
  const tilesEl = document.getElementById('tiles');
  const tiles = [
    {{
      label: 'Direction Accuracy',
      value: SUMMARY.direction_accuracy.toFixed(2) + '%',
      color: SUMMARY.direction_accuracy >= 55 ? '#00ff88' : '#ff4444'
    }},
    {{
      label: 'Within 5% Rate',
      value: SUMMARY.within_5pct_rate.toFixed(2) + '%',
      color: SUMMARY.within_5pct_rate >= 40 ? '#00ff88' : '#ffd700'
    }},
    {{
      label: 'Mean % Error',
      value: SUMMARY.mean_pct_error.toFixed(2) + '%',
      color: SUMMARY.mean_pct_error <= 3 ? '#00ff88' : '#ff4444'
    }},
    {{
      label: 'Total Days Tracked',
      value: DATA.length,
      color: '#e0e0e0'
    }}
  ];
  tiles.forEach(t => {{
    const div = document.createElement('div');
    div.className = 'tile';
    div.innerHTML = '<div class="label">' + t.label + '</div>'
                  + '<div class="value" style="color:' + t.color + '">' + t.value + '</div>';
    tilesEl.appendChild(div);
  }});
}})();

/* ── Chart 1: Actual vs Predicted ────────────────────────── */
(function() {{
  const labels = DATA.map(r => r.date);
  const actual = DATA.map(r => r.actual);
  const predicted = DATA.map(r => r.predicted);
  new Chart(document.getElementById('priceChart').getContext('2d'), {{
    type: 'line',
    data: {{
      labels: labels,
      datasets: [
        {{
          label: 'Actual',
          data: actual,
          borderColor: '#4e8cff',
          borderWidth: 2,
          pointRadius: 1,
          fill: false,
          tension: 0.1
        }},
        {{
          label: 'Predicted',
          data: predicted,
          borderColor: '#ff9f40',
          borderWidth: 2,
          pointRadius: 1,
          fill: false,
          tension: 0.1
        }}
      ]
    }},
    options: {{
      responsive: true,
      maintainAspectRatio: true,
      plugins: {{
        legend: {{ labels: {{ color: '#e0e0e0', font: {{ family: 'monospace' }} }} }}
      }},
      scales: {{
        x: {{
          ticks: {{ color: '#888', maxRotation: 45, font: {{ size: 10 }} }},
          grid: {{ color: '#2a2a2a' }}
        }},
        y: {{
          ticks: {{ color: '#888' }},
          grid: {{ color: '#2a2a2a' }},
          title: {{ display: true, text: 'Price (USD)', color: '#888' }}
        }}
      }}
    }}
  }});
}})();

/* ── Chart 2: Daily % Error ──────────────────────────────── */
(function() {{
  const labels = DATA.map(r => r.date);
  const errors = DATA.map(r => r.pct_error);
  const colors = errors.map(e => {{
    const a = Math.abs(e);
    if (a <= 1) return '#00ff88';
    if (a <= 5) return '#ffd700';
    return '#ff4444';
  }});

  new Chart(document.getElementById('errorChart').getContext('2d'), {{
    type: 'bar',
    data: {{
      labels: labels,
      datasets: [{{
        label: '% Error',
        data: errors,
        backgroundColor: colors,
        borderWidth: 0
      }}]
    }},
    options: {{
      responsive: true,
      maintainAspectRatio: true,
      plugins: {{
        legend: {{ labels: {{ color: '#e0e0e0', font: {{ family: 'monospace' }} }} }},
        annotation: {{
          annotations: {{
            line1p: {{
              type: 'line', yMin: 1, yMax: 1,
              borderColor: '#00ff8866', borderWidth: 1, borderDash: [6, 4],
              label: {{ display: false }}
            }},
            line1n: {{
              type: 'line', yMin: -1, yMax: -1,
              borderColor: '#00ff8866', borderWidth: 1, borderDash: [6, 4],
              label: {{ display: false }}
            }},
            line5p: {{
              type: 'line', yMin: 5, yMax: 5,
              borderColor: '#ffd70066', borderWidth: 1, borderDash: [6, 4],
              label: {{ display: false }}
            }},
            line5n: {{
              type: 'line', yMin: -5, yMax: -5,
              borderColor: '#ffd70066', borderWidth: 1, borderDash: [6, 4],
              label: {{ display: false }}
            }}
          }}
        }}
      }},
      scales: {{
        x: {{
          ticks: {{ color: '#888', maxRotation: 45, font: {{ size: 10 }} }},
          grid: {{ color: '#2a2a2a' }}
        }},
        y: {{
          ticks: {{ color: '#888' }},
          grid: {{ color: '#2a2a2a' }},
          title: {{ display: true, text: '% Error', color: '#888' }}
        }}
      }}
    }}
  }});
}})();

/* ── Sortable Table ──────────────────────────────────────── */
(function() {{
  const tbody = document.getElementById('logBody');
  let sortCol = null;
  let sortAsc = true;

  function pctColor(e) {{
    const a = Math.abs(e);
    if (a <= 1) return '#00ff88';
    if (a <= 5) return '#ffd700';
    return '#ff4444';
  }}

  function rowBg(dc) {{
    if (dc === true)  return '#1a3a1a';
    if (dc === false) return '#3a1a1a';
    return '#2a2a2a';
  }}

  function render(data) {{
    tbody.innerHTML = '';
    data.forEach(r => {{
      const tr = document.createElement('tr');
      tr.style.background = rowBg(r.direction_correct);
      tr.innerHTML =
        '<td>' + r.date + '</td>' +
        '<td>' + r.actual.toFixed(2) + '</td>' +
        '<td>' + r.predicted.toFixed(2) + '</td>' +
        '<td>' + r.direction_actual + '</td>' +
        '<td>' + r.direction_pred + '</td>' +
        '<td>' + (r.direction_correct === null ? 'N/A' : (r.direction_correct ? 'Yes' : 'No')) + '</td>' +
        '<td style="color:' + pctColor(r.pct_error) + '">' + r.pct_error.toFixed(2) + '%</td>' +
        '<td>' + (r.within_1pct ? 'Yes' : 'No') + '</td>' +
        '<td>' + (r.within_5pct ? 'Yes' : 'No') + '</td>';
      tbody.appendChild(tr);
    }});
  }}

  document.querySelectorAll('#logTable th').forEach(th => {{
    th.addEventListener('click', function() {{
      const col = this.dataset.col;
      if (sortCol === col) {{ sortAsc = !sortAsc; }}
      else {{ sortCol = col; sortAsc = true; }}

      document.querySelectorAll('#logTable th .sort-arrow').forEach(s => s.textContent = '');
      this.querySelector('.sort-arrow').textContent = sortAsc ? '▲' : '▼';

      const sorted = [...DATA].sort((a, b) => {{
        let va = a[col], vb = b[col];
        if (va === null) return 1;
        if (vb === null) return -1;
        if (typeof va === 'string') return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
        return sortAsc ? va - vb : vb - va;
      }});
      render(sorted);
    }});
  }});

  render(DATA);
}})();
</script>
</body>
</html>"""
