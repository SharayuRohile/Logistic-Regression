import os
import pickle
import numpy as np
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

MODEL_PATH = os.environ.get("MODEL_PATH", "logisticregression.pkl")

FALLBACK_FEATURES = [
    "age",
    "ethnicity",
    "education_level",
    "employment_status",
    "family_history_diabetes",
    "bmi",
    "waist_to_hip_ratio",
    "systolic_bp",
    "cholesterol_total",
    "ldl_cholesterol",
    "triglycerides",
    "glucose_fasting",
    "glucose_postprandial",
    "insulin_level",
    "hba1c",
    "diabetes_risk_score",
    "diabetes_stage",
]

FEATURE_GROUPS = [
    {
        "title": "Profile & Background",
        "accent": "card-coral",
        "badge": "01",
        "fields": [
            ("age", "Age (years)", "46", "1"),
            ("ethnicity", "Ethnicity (code)", "1", "1"),
            ("education_level", "Education Level (code)", "3", "1"),
            ("employment_status", "Employment Status (code)", "1", "1"),
            ("family_history_diabetes", "Family History (0/1)", "1", "1"),
        ],
    },
    {
        "title": "Body & Blood Pressure",
        "accent": "card-mango",
        "badge": "02",
        "fields": [
            ("bmi", "BMI", "28.4", "0.1"),
            ("waist_to_hip_ratio", "Waist-to-Hip Ratio", "0.92", "0.01"),
            ("systolic_bp", "Systolic BP (mmHg)", "132", "0.5"),
            ("diabetes_stage", "Diabetes Stage (code)", "1", "1"),
        ],
    },
    {
        "title": "Lipids & Glycemic Panel",
        "accent": "card-cyan",
        "badge": "03",
        "fields": [
            ("cholesterol_total", "Total Cholesterol", "205", "0.5"),
            ("ldl_cholesterol", "LDL Cholesterol", "124", "0.5"),
            ("triglycerides", "Triglycerides", "165", "0.5"),
            ("glucose_fasting", "Fasting Glucose", "118", "0.5"),
            ("glucose_postprandial", "Postprandial Glucose", "162", "0.5"),
            ("insulin_level", "Insulin Level", "14.2", "0.1"),
            ("hba1c", "HbA1c (%)", "6.3", "0.1"),
            ("diabetes_risk_score", "Diabetes Risk Score", "0.68", "0.01"),
        ],
    },
]


def load_model(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


model = load_model(MODEL_PATH)
FEATURE_NAMES = list(getattr(model, "feature_names_in_", FALLBACK_FEATURES))


def run_prediction(values_map: dict):
    row = [float(values_map[name]) for name in FEATURE_NAMES]
    X = np.array([row], dtype=np.float64)
    pred = model.predict(X)[0]

    probs = []
    if hasattr(model, "predict_proba"):
        raw_probs = model.predict_proba(X)[0]
        classes = list(getattr(model, "classes_", range(len(raw_probs))))
        probs = [
            {"label": str(cls), "pct": round(float(p) * 100, 1)}
            for cls, p in zip(classes, raw_probs)
        ]
        probs.sort(key=lambda item: item["pct"], reverse=True)

    return {
        "prediction": str(pred),
        "probabilities": probs,
        "feature_count": len(FEATURE_NAMES),
    }


HTML_TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>PulsePrism · Logistic Regression Studio</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #FFF9F2;
      --ink: #16161A;
      --coral: #FF4D6D;
      --mango: #FFB703;
      --cyan: #00B4D8;
      --violet: #5A189A;
      --lime: #70E000;
      --card: #FFFFFF;
      --border: 2.5px solid #16161A;
      --shadow: 6px 6px 0px #16161A;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      font-family: "Plus Jakarta Sans", system-ui, sans-serif;
      background:
        radial-gradient(circle at 8% 10%, rgba(255, 77, 109, 0.16), transparent 34%),
        radial-gradient(circle at 92% 14%, rgba(0, 180, 216, 0.18), transparent 36%),
        radial-gradient(circle at 50% 95%, rgba(255, 183, 3, 0.2), transparent 40%),
        var(--bg);
      color: var(--ink);
      padding: 28px 18px 64px;
    }

    .wrap {
      max-width: 1160px;
      margin: 0 auto;
    }

    .hero {
      display: grid;
      grid-template-columns: 1.5fr 1fr;
      gap: 18px;
      margin-bottom: 20px;
    }

    .hero-main {
      background: linear-gradient(135deg, #FF4D6D 0%, #FF8E53 55%, #FFB703 100%);
      color: #16161A;
      border: var(--border);
      box-shadow: var(--shadow);
      border-radius: 24px;
      padding: 28px;
    }

    .pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      background: #16161A;
      color: #FFF9F2;
      font-family: "Space Grotesk", sans-serif;
      font-size: 12px;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      padding: 6px 12px;
      border-radius: 999px;
    }

    h1 {
      font-family: "Space Grotesk", sans-serif;
      font-size: clamp(2rem, 4vw, 3rem);
      line-height: 1.02;
      margin: 14px 0 10px;
    }

    .hero-main p {
      margin: 0;
      font-weight: 600;
      max-width: 56ch;
    }

    .hero-side {
      background: var(--violet);
      color: #FFF9F2;
      border: var(--border);
      box-shadow: var(--shadow);
      border-radius: 24px;
      padding: 24px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 14px;
    }

    .stat-row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }

    .stat-box {
      background: rgba(255, 255, 255, 0.14);
      border: 2px solid rgba(255, 255, 255, 0.35);
      border-radius: 16px;
      padding: 12px;
    }

    .stat-box strong {
      display: block;
      font-family: "Space Grotesk", sans-serif;
      font-size: 1.4rem;
      color: #FFB703;
    }

    .toolbar {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 20px;
    }

    button, .btn {
      font-family: "Space Grotesk", sans-serif;
      font-weight: 700;
      border: var(--border);
      box-shadow: 4px 4px 0px #16161A;
      border-radius: 14px;
      padding: 11px 16px;
      cursor: pointer;
      transition: transform 0.12s ease, box-shadow 0.12s ease;
    }

    button:active {
      transform: translate(3px, 3px);
      box-shadow: 1px 1px 0px #16161A;
    }

    .btn-primary {
      background: var(--lime);
      color: var(--ink);
      font-size: 1rem;
      padding: 14px 24px;
    }

    .btn-ghost {
      background: var(--card);
      color: var(--ink);
    }

    .bento {
      display: grid;
      grid-template-columns: repeat(12, 1fr);
      gap: 18px;
    }

    .card-coral { grid-column: span 6; background: #FFE5EC; }
    .card-mango { grid-column: span 6; background: #FFF3C4; }
    .card-cyan  { grid-column: span 12; background: #E0FBFC; }

    .group-card {
      border: var(--border);
      box-shadow: var(--shadow);
      border-radius: 22px;
      padding: 20px;
    }

    .group-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 14px;
    }

    .group-head h2 {
      margin: 0;
      font-family: "Space Grotesk", sans-serif;
      font-size: 1.2rem;
    }

    .badge {
      background: var(--ink);
      color: #FFF9F2;
      font-family: "Space Grotesk", sans-serif;
      font-size: 0.8rem;
      padding: 4px 10px;
      border-radius: 999px;
    }

    .fields {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
      gap: 12px;
    }

    .field label {
      display: block;
      font-size: 0.8rem;
      font-weight: 700;
      margin-bottom: 5px;
    }

    .field input {
      width: 100%;
      background: #FFFFFF;
      border: 2px solid var(--ink);
      border-radius: 12px;
      padding: 10px 12px;
      font-size: 0.95rem;
      font-weight: 600;
    }

    .result-card {
      margin-top: 22px;
      background: #16161A;
      color: #FFF9F2;
      border: var(--border);
      box-shadow: 8px 8px 0px var(--coral);
      border-radius: 24px;
      padding: 24px;
    }

    .result-top {
      display: flex;
      flex-wrap: wrap;
      align-items: baseline;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 16px;
    }

    .pred-pill {
      background: var(--mango);
      color: var(--ink);
      font-family: "Space Grotesk", sans-serif;
      font-size: 1.45rem;
      padding: 8px 18px;
      border-radius: 999px;
      border: 2px solid #FFF9F2;
    }

    .prob-row {
      margin-bottom: 10px;
    }

    .prob-meta {
      display: flex;
      justify-content: space-between;
      font-size: 0.9rem;
      margin-bottom: 4px;
    }

    .track {
      height: 14px;
      background: rgba(255, 255, 255, 0.14);
      border-radius: 999px;
      overflow: hidden;
    }

    .fill {
      height: 100%;
      background: linear-gradient(90deg, var(--cyan), var(--lime));
      border-radius: 999px;
    }

    .error-box {
      margin-top: 18px;
      background: #FFE5EC;
      color: var(--ink);
      border: var(--border);
      border-radius: 16px;
      padding: 14px 18px;
      font-weight: 700;
    }

    @media (max-width: 860px) {
      .hero { grid-template-columns: 1fr; }
      .card-coral, .card-mango, .card-cyan { grid-column: span 12; }
    }
  </style>
</head>
<body>
  <div class="wrap">
    <section class="hero">
      <div class="hero-main">
        <span class="pill">Flask + Render · Live Inference</span>
        <h1>Logistic Regression Bento Studio</h1>
        <p>Enter clinical, demographic, and metabolic parameters to score predictions from your pickled classifier.</p>
      </div>
      <div class="hero-side">
        <div>
          <div style="font-size:0.8rem; text-transform:uppercase; letter-spacing:0.08em; opacity:0.85;">Model Artifact</div>
          <div style="font-family:'Space Grotesk',sans-serif; font-size:1.15rem; margin-top:4px;">{{ model_path }}</div>
        </div>
        <div class="stat-row">
          <div class="stat-box">
            <strong>{{ feature_count }}</strong>
            <span>Features</span>
          </div>
          <div class="stat-box">
            <strong>POST</strong>
            <span>/api/predict</span>
          </div>
        </div>
      </div>
    </section>

    <div class="toolbar">
      <button type="button" class="btn-ghost" onclick="fillPreset('low')">Load Low-Risk Sample</button>
      <button type="button" class="btn-ghost" onclick="fillPreset('high')">Load High-Risk Sample</button>
      <button type="button" class="btn-ghost" onclick="clearInputs()">Clear All</button>
    </div>

    <form method="post" action="/">
      <div class="bento">
        {% for group in groups %}
        <section class="group-card {{ group.accent }}">
          <div class="group-head">
            <h2>{{ group.title }}</h2>
            <span class="badge">{{ group.badge }}</span>
          </div>
          <div class="fields">
            {% for name, label, sample, step in group.fields %}
            <div class="field">
              <label for="{{ name }}">{{ label }}</label>
              <input
                id="{{ name }}"
                name="{{ name }}"
                type="number"
                step="{{ step }}"
                value="{{ values.get(name, sample) }}"
                required
              />
            </div>
            {% endfor %}
          </div>
        </section>
        {% endfor %}
      </div>

      <div style="margin-top:20px; display:flex; justify-content:flex-end;">
        <button type="submit" class="btn-primary">Run Prediction →</button>
      </div>
    </form>

    {% if error %}
    <div class="error-box">{{ error }}</div>
    {% endif %}

    {% if result %}
    <section class="result-card">
      <div class="result-top">
        <div>
          <div style="font-size:0.8rem; text-transform:uppercase; letter-spacing:0.08em; color:#00B4D8;">Predicted Class</div>
          <div style="opacity:0.8; font-size:0.9rem;">Computed across {{ result.feature_count }} input features</div>
        </div>
        <div class="pred-pill">{{ result.prediction }}</div>
      </div>

      {% for item in result.probabilities %}
      <div class="prob-row">
        <div class="prob-meta">
          <span>Class {{ item.label }}</span>
          <strong>{{ item.pct }}%</strong>
        </div>
        <div class="track">
          <div class="fill" style="width: {{ item.pct }}%;"></div>
        </div>
      </div>
      {% endfor %}
    </section>
    {% endif %}
  </div>

  <script>
    const PRESETS = {
      low: {
        age: 29, ethnicity: 0, education_level: 3, employment_status: 1,
        family_history_diabetes: 0, bmi: 21.8, waist_to_hip_ratio: 0.78,
        systolic_bp: 112, cholesterol_total: 168, ldl_cholesterol: 92,
        triglycerides: 95, glucose_fasting: 86, glucose_postprandial: 114,
        insulin_level: 7.4, hba1c: 5.1, diabetes_risk_score: 0.15, diabetes_stage: 0
      },
      high: {
        age: 58, ethnicity: 2, education_level: 1, employment_status: 0,
        family_history_diabetes: 1, bmi: 33.6, waist_to_hip_ratio: 1.02,
        systolic_bp: 148, cholesterol_total: 246, ldl_cholesterol: 162,
        triglycerides: 235, glucose_fasting: 154, glucose_postprandial: 228,
        insulin_level: 22.5, hba1c: 7.8, diabetes_risk_score: 0.89, diabetes_stage: 2
      }
    };

    function fillPreset(key) {
      const data = PRESETS[key];
      if (!data) return;
      for (const [k, v] of Object.entries(data)) {
        const el = document.getElementById(k);
        if (el) el.value = v;
      }
    }

    function clearInputs() {
      document.querySelectorAll('form input[type="number"]').forEach((el) => {
        el.value = "";
      });
    }
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    values = {}
    result = None
    error = None

    if request.method == "POST":
        try:
            for name in FEATURE_NAMES:
                raw = request.form.get(name, "").strip()
                if raw == "":
                    raise ValueError(f"Missing value for {name}")
                values[name] = float(raw)
            result = run_prediction(values)
        except Exception as exc:
            error = f"Prediction error: {exc}"

    return render_template_string(
        HTML_TEMPLATE,
        groups=FEATURE_GROUPS,
        values=values,
        result=result,
        error=error,
        model_path=MODEL_PATH,
        feature_count=len(FEATURE_NAMES),
    )


@app.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True) or {}
    try:
        result = run_prediction(payload)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)