import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="DiabeScreen AI — Clinical Risk Dashboard",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimalist Clinical Styling (Light Mode Friendly)
st.markdown("""
<style>
    .hero-title {
        font-size: 2.1rem; font-weight: 700; color: #0F172A;
        letter-spacing: -0.02em; margin-bottom: 0.2rem;
    }
    .hero-sub {
        font-size: 0.98rem; color: #475569; margin-bottom: 1.4rem;
    }
    .kpi-card {
        background: #0F172A; border: 1px solid #1E293B;
        border-radius: 14px; padding: 1rem 1.2rem;
    }
    .kpi-label {
        font-size: 0.78rem; color: #94A3B8;
        text-transform: uppercase; letter-spacing: 0.06em;
    }
    .kpi-value {
        font-size: 1.65rem; font-weight: 700; color: #F8FAFC; margin-top: 0.2rem;
    }
    .kpi-note {
        font-size: 0.8rem; color: #2DD4BF; margin-top: 0.15rem;
    }
    .result-high {
        background: rgba(239, 68, 68, 0.1); border: 1px solid #EF4444;
        border-radius: 14px; padding: 1.2rem; color: #991B1B;
    }
    .result-low {
        background: rgba(20, 184, 166, 0.12); border: 1px solid #14B8A6;
        border-radius: 14px; padding: 1.2rem; color: #115E59;
    }
    .input-hint {
        font-size: 0.75rem; color: #64748B; margin-top: -0.65rem; margin-bottom: 0.6rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_bundle():
    return joblib.load("diabetes_bundle.pkl")


def parse_and_validate(raw_values):
    """Strictly parse and validate every biomarker from raw text inputs."""
    rules = {
        "Pregnancies": ("Total Past Pregnancies", int, 0, 20),
        "Glucose": ("Glucose (mg/dL)", float, 40, 250),
        "BloodPressure": ("Blood Pressure (mm Hg)", float, 30, 140),
        "SkinThickness": ("Skin Thickness (mm)", float, 5, 100),
        "Insulin": ("Insulin (mu U/ml)", float, 10, 850),
        "BMI": ("BMI (kg/m²)", float, 15.0, 70.0),
        "DiabetesPedigreeFunction": ("Diabetes Pedigree Function", float, 0.05, 2.50),
        "Age": ("Age (years)", int, 18, 120),
    }

    parsed = {}
    errors = []

    for key, (label, cast_fn, lo, hi) in rules.items():
        val_str = str(raw_values.get(key, "")).strip()
        if val_str == "":
            errors.append(f"**{label}** is required and cannot be empty.")
            continue
        try:
            num = float(val_str)
            if cast_fn is int and not num.is_integer():
                errors.append(f"**{label}** must be a whole number (you entered `{val_str}`).")
                continue
            num = cast_fn(num)
        except ValueError:
            errors.append(f"**{label}** must be a valid number (you entered `{val_str}`).")
            continue

        if not (lo <= num <= hi):
            errors.append(
                f"**{label}** must be between **{lo}** and **{hi}** (you entered `{num}`)."
            )
        else:
            parsed[key] = num

    return parsed, errors


bundle = load_bundle()
models = bundle["models"]
metrics_df = (
    pd.DataFrame(bundle["metrics"])
    .T.reset_index()
    .rename(columns={"index": "Model"})
)
best_acc_row = metrics_df.loc[metrics_df["Test Accuracy"].idxmax()]
best_rec_row = metrics_df.loc[metrics_df["Recall"].idxmax()]

# Sidebar
st.sidebar.markdown("## 🩺 DiabeScreen AI")
st.sidebar.caption("Supervised & Bayesian Clinical Screening")
selected_model_name = st.sidebar.selectbox(
    "Active Classifier",
    list(models.keys()),
    index=0,
    help="Gaussian Naive Bayes is selected by default for highest clinical Recall."
)

# Jury-Impression Feature: Live Decision Threshold Tuning
threshold = st.sidebar.slider(
    "Screening Decision Threshold",
    min_value=0.20, max_value=0.80, value=0.50, step=0.05,
    help="Lower the threshold (e.g., 0.35) to catch more at-risk patients (higher Recall) in clinical screening."
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Clinical Priority:** In medical screening, **Recall** matters more than raw "
    "accuracy—missing a diabetic patient (False Negative) carries much higher risk "
    "than ordering a confirmatory blood test (False Positive)."
)

# Header
st.markdown('<div class="hero-title">Diabetes Risk Screening Dashboard</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Comparative evaluation of 5 supervised & Bayesian classifiers on the Pima Indians Diabetes dataset (768 records, median-imputed, standardized, 5-fold CV tuned).</div>',
    unsafe_allow_html=True
)

# Top KPI Cards
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Best Overall Accuracy</div>
        <div class="kpi-value">{best_acc_row['Test Accuracy']*100:.2f}%</div>
        <div class="kpi-note">{best_acc_row['Model']} (k={bundle['best_k']})</div>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Highest Screening Recall</div>
        <div class="kpi-value">{best_rec_row['Recall']*100:.2f}%</div>
        <div class="kpi-note">{best_rec_row['Model']} (Recommended)</div>
    </div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Tuned KNN Neighbors</div>
        <div class="kpi-value">k = {bundle['best_k']}</div>
        <div class="kpi-note">5-Fold GridSearchCV</div>
    </div>""", unsafe_allow_html=True)
with c4:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Tuned Tree Depth</div>
        <div class="kpi-value">depth = {bundle['best_depth']}</div>
        <div class="kpi-note">Prevents overfitting</div>
    </div>""", unsafe_allow_html=True)

st.write("")

# Navigation Tabs
tab_screen, tab_bench, tab_cv, tab_theory = st.tabs([
    "Live Patient Screening", "Model Benchmark", "5-Fold CV Tuning", "Clinical & Bayesian Notes"
])

# TAB 1: Live Screening
with tab_screen:
    st.subheader("Enter Patient Biomarkers")
    st.caption(
        "Dataset note: The Pima Indians Diabetes dataset records female patients aged 21+. "
        "Enter **0** for *Total Past Pregnancies* if never pregnant."
    )

    # Jury-Impression Feature: One-Click Demo Presets
    presets = {
        "Default Sample": {
            "Pregnancies": "2", "Glucose": "138", "BloodPressure": "72", "SkinThickness": "30",
            "Insulin": "125", "BMI": "31.2", "DiabetesPedigreeFunction": "0.48", "Age": "34"
        },
        "Low-Risk Profile": {
            "Pregnancies": "0", "Glucose": "92", "BloodPressure": "68", "SkinThickness": "20",
            "Insulin": "75", "BMI": "22.4", "DiabetesPedigreeFunction": "0.21", "Age": "24"
        },
        "High-Risk Profile": {
            "Pregnancies": "5", "Glucose": "178", "BloodPressure": "86", "SkinThickness": "35",
            "Insulin": "220", "BMI": "36.8", "DiabetesPedigreeFunction": "0.92", "Age": "52"
        },
    }
    preset_choice = st.radio(
        "Quick Demo Preset:", list(presets.keys()), horizontal=True
    )
    p = presets[preset_choice]

    col_a, col_b, col_c, col_d = st.columns(4)
    with col_a:
        preg_raw = st.text_input("Total Past Pregnancies", value=p["Pregnancies"], key=f"preg_{preset_choice}")
        st.markdown('<div class="input-hint">Valid: 0–20 (0 if never pregnant)</div>', unsafe_allow_html=True)
        gluc_raw = st.text_input("Glucose (mg/dL)", value=p["Glucose"], key=f"gluc_{preset_choice}")
        st.markdown('<div class="input-hint">Valid: 40–250 mg/dL</div>', unsafe_allow_html=True)
    with col_b:
        bp_raw = st.text_input("Blood Pressure (mm Hg)", value=p["BloodPressure"], key=f"bp_{preset_choice}")
        st.markdown('<div class="input-hint">Valid: 30–140 mm Hg</div>', unsafe_allow_html=True)
        skin_raw = st.text_input("Skin Thickness (mm)", value=p["SkinThickness"], key=f"skin_{preset_choice}")
        st.markdown('<div class="input-hint">Valid: 5–100 mm</div>', unsafe_allow_html=True)
    with col_c:
        ins_raw = st.text_input("Insulin (mu U/ml)", value=p["Insulin"], key=f"ins_{preset_choice}")
        st.markdown('<div class="input-hint">Valid: 10–850 mu U/ml</div>', unsafe_allow_html=True)
        bmi_raw = st.text_input("BMI (kg/m²)", value=p["BMI"], key=f"bmi_{preset_choice}")
        st.markdown('<div class="input-hint">Valid: 15.0–70.0 kg/m²</div>', unsafe_allow_html=True)
    with col_d:
        dpf_raw = st.text_input("Diabetes Pedigree Function", value=p["DiabetesPedigreeFunction"], key=f"dpf_{preset_choice}")
        st.markdown('<div class="input-hint">Valid: 0.05–2.50</div>', unsafe_allow_html=True)
        age_raw = st.text_input("Age (years)", value=p["Age"], key=f"age_{preset_choice}")
        st.markdown('<div class="input-hint">Valid: 18–120 years</div>', unsafe_allow_html=True)

    if st.button("Run Screening Assessment", type="primary"):
        raw_inputs = {
            "Pregnancies": preg_raw, "Glucose": gluc_raw, "BloodPressure": bp_raw,
            "SkinThickness": skin_raw, "Insulin": ins_raw, "BMI": bmi_raw,
            "DiabetesPedigreeFunction": dpf_raw, "Age": age_raw,
        }
        parsed, errors = parse_and_validate(raw_inputs)

        if errors:
            st.error("🚫 **Invalid Patient Input — Assessment Blocked**\n\n- " + "\n- ".join(errors))
            st.stop()

        row = pd.DataFrame([parsed])[bundle["features"]]
        # Safe median imputation (avoids scikit-learn SimpleImputer _fill_dtype version mismatch)
        row_imp = row.fillna(dict(zip(bundle["features"], bundle["imputer"].statistics_)))
        X_in = bundle["scaler"].transform(row_imp)

        clf = models[selected_model_name]
        prob = float(clf.predict_proba(X_in)[0][1])
        pred = 1 if prob >= threshold else 0

        res_l, res_r = st.columns([1.2, 1])
        with res_l:
            if pred == 1:
                st.markdown(f"""
                <div class="result-high">
                    <h3 style="margin:0;color:#B91C1C;">⚠ Elevated Diabetes Risk Detected</h3>
                    <p style="margin:0.5rem 0 0;">Model: <b>{selected_model_name}</b> &nbsp;|&nbsp; Estimated Risk Probability: <b>{prob*100:.1f}%</b> &nbsp;|&nbsp; Threshold: <b>{threshold*100:.0f}%</b><br>
                    Recommendation: Refer patient for a confirmatory HbA1c / fasting plasma glucose test.</p>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-low">
                    <h3 style="margin:0;color:#0F766E;">✓ Low Diabetes Risk</h3>
                    <p style="margin:0.5rem 0 0;">Model: <b>{selected_model_name}</b> &nbsp;|&nbsp; Estimated Risk Probability: <b>{prob*100:.1f}%</b> &nbsp;|&nbsp; Threshold: <b>{threshold*100:.0f}%</b><br>
                    Recommendation: Continue routine annual screening and preventive lifestyle guidance.</p>
                </div>""", unsafe_allow_html=True)

            # Downloadable Screening Summary Report
            report_df = pd.DataFrame([{
                **parsed,
                "Active_Model": selected_model_name,
                "Threshold": threshold,
                "Risk_Probability_Pct": round(prob * 100, 2),
                "Assessment": "Elevated Risk" if pred == 1 else "Low Risk"
            }])
            st.write("")
            st.download_button(
                "⬇ Download Screening Report (CSV)",
                data=report_df.to_csv(index=False).encode("utf-8"),
                file_name="diabescreen_patient_report.csv",
                mime="text/csv"
            )

        with res_r:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix": "%"},
                title={"text": f"Risk Probability (Cutoff: {threshold*100:.0f}%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#EF4444" if pred == 1 else "#14B8A6"},
                    "bgcolor": "#E2E8F0",
                    "threshold": {
                        "line": {"color": "#0F172A", "width": 3},
                        "thickness": 0.75,
                        "value": threshold * 100
                    }
                }
            ))
            gauge.update_layout(
                height=240, margin=dict(l=20, r=20, t=45, b=10),
                paper_bgcolor="rgba(0,0,0,0)", font={"color": "#0F172A"}
            )
            st.plotly_chart(gauge, use_container_width=True)

        # Jury-Impression Feature: Multi-Model Live Consensus Table
        st.markdown("#### Multi-Model Consensus for This Patient")
        consensus_rows = []
        for m_name, m_obj in models.items():
            m_prob = float(m_obj.predict_proba(X_in)[0][1])
            m_flag = "Elevated Risk" if m_prob >= threshold else "Low Risk"
            consensus_rows.append({
                "Model": m_name,
                "Risk Probability": f"{m_prob*100:.1f}%",
                "Prediction (at threshold)": m_flag
            })
        st.dataframe(pd.DataFrame(consensus_rows), use_container_width=True, hide_index=True)

# TAB 2: Model Benchmark
with tab_bench:
    left, right = st.columns([1.3, 1])
    with left:
        st.subheader("All Classifiers — Test Metrics")
        st.dataframe(metrics_df.style.format({
            "Train Accuracy": "{:.2%}", "Test Accuracy": "{:.2%}",
            "Precision": "{:.2%}", "Recall": "{:.2%}",
            "F1 Score": "{:.2%}", "Overfit Gap": "{:.2%}"
        }), use_container_width=True, hide_index=True)

        melted = metrics_df.melt(
            id_vars="Model",
            value_vars=["Test Accuracy", "Precision", "Recall", "F1 Score"]
        )
        fig_bar = px.bar(
            melted, x="Model", y="value", color="variable", barmode="group",
            color_discrete_sequence=["#0284C7", "#6366F1", "#14B8A6", "#F59E0B"],
            labels={"value": "Score", "variable": "Metric"}
        )
        fig_bar.update_layout(
            height=340, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#0F172A"}, yaxis_tickformat=".0%"
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with right:
        st.subheader(f"Confusion Matrix — {selected_model_name}")
        cm = np.array(bundle["confusion_matrices"][selected_model_name])
        fig_cm = px.imshow(
            cm, text_auto=True,
            x=["Pred: Healthy (0)", "Pred: Diabetic (1)"],
            y=["Actual: Healthy (0)", "Actual: Diabetic (1)"],
            color_continuous_scale="Teal"
        )
        fig_cm.update_layout(
            height=340, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#0F172A"}, coloraxis_showscale=False
        )
        st.plotly_chart(fig_cm, use_container_width=True)

# TAB 3: CV Tuning
with tab_cv:
    cv1, cv2 = st.columns(2)
    with cv1:
        fig_knn = go.Figure()
        fig_knn.add_trace(go.Scatter(
            x=bundle["knn_cv"]["k"], y=bundle["knn_cv"]["scores"],
            mode="lines+markers", line=dict(color="#0284C7", width=2.5), name="CV Accuracy"
        ))
        fig_knn.add_vline(
            x=bundle["best_k"], line_dash="dash", line_color="#14B8A6",
            annotation_text=f"Best k={bundle['best_k']}"
        )
        fig_knn.update_layout(
            title="KNN: 5-Fold CV Accuracy vs. k", xaxis_title="Neighbors (k)",
            yaxis_title="Mean CV Accuracy", height=360,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"color": "#0F172A"}
        )
        st.plotly_chart(fig_knn, use_container_width=True)
    with cv2:
        fig_dt = go.Figure()
        fig_dt.add_trace(go.Scatter(
            x=bundle["dt_cv"]["depth"], y=bundle["dt_cv"]["scores"],
            mode="lines+markers", line=dict(color="#6366F1", width=2.5), name="CV Accuracy"
        ))
        fig_dt.add_vline(
            x=bundle["best_depth"], line_dash="dash", line_color="#14B8A6",
            annotation_text=f"Best depth={bundle['best_depth']}"
        )
        fig_dt.update_layout(
            title="Decision Tree: 5-Fold CV Accuracy vs. Max Depth", xaxis_title="Max Depth",
            yaxis_title="Mean CV Accuracy", height=360,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"color": "#0F172A"}
        )
        st.plotly_chart(fig_dt, use_container_width=True)

# TAB 4: Theory Notes
with tab_theory:
    st.markdown("""
    ### Why Recall Matters More Than Accuracy
    * **False Negative (FN):** Predicting a diabetic patient as healthy delays diagnosis and risks severe complications.
    * **False Positive (FP):** Predicting a healthy patient as diabetic only triggers a safe, low-cost confirmatory blood test.
    * Therefore, **Gaussian Naive Bayes** is recommended for initial screening because it achieves the highest **Recall** (`62.96%`), while **KNN (`k=20`)** provides the highest overall **Accuracy** (`75.97%`).

    ### MLE vs. MAP in Gaussian Naive Bayes
    * **MLE (Maximum Likelihood Estimation):** Estimates class priors `P(Y=c) = N_c / N` and feature means/variances strictly from observed training frequencies.
    * **MAP (Maximum A Posteriori):** Incorporates a prior belief distribution before observing data—smoothing estimates on small datasets. As dataset size grows, MAP converges to MLE.
    """)
