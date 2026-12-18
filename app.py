import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import plotly.graph_objects as go

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AttritionIQ | Workforce Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- LOAD MODEL ----------------
MODEL_PATH = Path(__file__).parent / "models" / "logistic_regression_model.pkl"
if not MODEL_PATH.exists():
    MODEL_PATH = Path(__file__).parent / "models" / "employee_attrition_model.pkl"
if not MODEL_PATH.exists():
    MODEL_PATH = Path(__file__).parent / "logistic_regression_model.pkl"

@st.cache_resource
def load_model(path):
    return joblib.load(path)

try:
    model = load_model(str(MODEL_PATH))
except Exception as e:
    st.error(f"Could not load the model from: {MODEL_PATH}")
    st.code(str(e))
    st.stop()

# ---------------- VISUAL THEME ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --bg: #08111f;
    --panel: #111f32;
    --panel2: #14263b;
    --line: rgba(148, 180, 205, .18);
    --muted: #a9bbcc;
    --text: #f2f7fb;
    --teal: #2dd4bf;
    --blue: #60a5fa;
}
html, body, [data-testid="stAppViewContainer"] {
    background: radial-gradient(ellipse at 75% 0%, #16364a 0%, #0b1728 42%, #08111f 100%) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}
[data-testid="stHeader"] { background: rgba(8,17,31,.92) !important; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101e31 0%, #0b1626 100%) !important;
    border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] * { color: #e7f0f7 !important; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1450px; }
h1,h2,h3,h4 { color: #f5f9fc !important; font-family: 'Manrope', sans-serif !important; }
p, label, .stMarkdown, [data-testid="stCaptionContainer"] { color: #d4e0e9; }
.hero {
    padding: 30px 34px; border-radius: 22px;
    background: linear-gradient(115deg, rgba(20,75,87,.96), rgba(19,43,68,.98) 65%, rgba(26,49,76,.98));
    border: 1px solid rgba(93,220,205,.25);
    box-shadow: 0 18px 50px rgba(0,0,0,.20);
    margin-bottom: 22px;
}
.hero-kicker { color: #70e5d4; font-size: 12px; font-weight: 800; letter-spacing: 2px; text-transform: uppercase; }
.hero h1 { font-size: clamp(30px, 4vw, 43px); margin: 7px 0 8px; }
.hero p { color: #c7d9e4; margin: 0; font-size: 15px; }
.metric-card {
    background: linear-gradient(145deg, rgba(24,43,64,.98), rgba(15,30,48,.98));
    border: 1px solid var(--line); border-radius: 17px; padding: 19px 20px;
    min-height: 112px; box-shadow: 0 10px 30px rgba(0,0,0,.12);
}
.metric-label { color: #9fb5c7; font-size: 11px; font-weight: 800; letter-spacing: 1.2px; text-transform: uppercase; }
.metric-value { color: #f5f9fc; font-family: 'Manrope',sans-serif; font-size: 25px; font-weight: 800; margin-top: 8px; }
.metric-sub { color: #9fb5c7; font-size: 12px; margin-top: 3px; }
.section-card {
    background: rgba(16,31,49,.88); border: 1px solid var(--line);
    border-radius: 19px; padding: 22px 24px; margin: 14px 0 18px;
}
.section-heading { color: #eaf5fb; font-family: 'Manrope',sans-serif; font-size: 19px; font-weight: 800; margin-bottom: 3px; }
.section-sub { color: #9fb5c7; font-size: 13px; margin-bottom: 15px; }
div[data-baseweb="input"] > div, div[data-baseweb="select"] > div,
div[data-baseweb="textarea"] > div {
    background: #172b41 !important; border: 1px solid #35516a !important;
    border-radius: 9px !important; color: #f4f8fb !important;
}
div[data-baseweb="input"] input, div[data-baseweb="select"] input,
div[data-baseweb="select"] span, div[data-baseweb="textarea"] textarea {
    color: #f4f8fb !important; -webkit-text-fill-color: #f4f8fb !important;
}
div[data-baseweb="select"] svg { fill: #c5d8e5 !important; }
[data-testid="stNumberInput"] button {
    background: #203a52 !important; color: #eaf5fb !important; border: 0 !important;
}
[data-testid="stSlider"] [role="slider"] { background: #2dd4bf !important; }
.stButton > button, [data-testid="stFormSubmitButton"] button {
    background: linear-gradient(100deg, #16a995, #2dd4bf) !important;
    color: #06221f !important; border: 0 !important; border-radius: 11px !important;
    font-weight: 800 !important; padding: .72rem 1.4rem !important;
    box-shadow: 0 8px 24px rgba(45,212,191,.18);
}
.stButton > button:hover, [data-testid="stFormSubmitButton"] button:hover { filter: brightness(1.08); }
div[data-testid="stAlert"] { border-radius: 13px; }
.result-panel {
    background: linear-gradient(145deg, rgba(20,43,62,.98), rgba(13,28,44,.98));
    border: 1px solid rgba(104,165,194,.25); border-radius: 20px; padding: 24px;
}
.risk-pill { display: inline-block; border-radius: 100px; padding: 7px 13px; font-size: 12px; font-weight: 800; letter-spacing: .7px; }
.risk-track { width: 100%; height: 10px; margin: 15px 0 10px; background: #263b50; border-radius: 999px; overflow: hidden; }
.risk-fill { height: 100%; border-radius: 999px; }
.small-note { color: #8fa8ba; font-size: 11px; line-height: 1.5; }
hr { border-color: var(--line) !important; }
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("## 📊 AttritionIQ")
    st.caption("WORKFORCE INTELLIGENCE PLATFORM")
    st.divider()
    st.markdown("### MODEL OVERVIEW")
    st.markdown("**Algorithm**  \nLogistic Regression")
    st.markdown("**Preprocessing**  \nStandardScaler")
    st.markdown("**Input features**  \n44")
    st.markdown("**Model AUC**  \n80.79%")
    st.divider()
    st.markdown("### NAVIGATION")
    st.markdown("🟢  Employee risk assessment")
    st.markdown("📈  Prediction analytics")
    st.markdown("🧠  Decision support")
    st.divider()
    st.markdown('<div class="small-note">Academic machine-learning project. Predictions are estimates, not a basis for automated employment decisions.</div>', unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("""
<div class="hero">
  <div class="hero-kicker">MACHINE LEARNING-BASED EMPLOYEE ATTRITION PREDICTION</div>
  <h1>AttritionIQ <span style="font-size:27px">✦</span></h1>
  <p>Understand workforce patterns, assess employee attrition probability, and explore data-driven retention insights.</p>
</div>
""", unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)
for col, label, value, sub in [
    (m1, "PREDICTION MODEL", "Logistic Regression", "Selected best-performing model"),
    (m2, "MODEL AUC", "80.79%", "ROC-AUC score"),
    (m3, "INPUT FEATURES", "44", "Processed model features"),
    (m4, "OUTPUT", "Risk score", "Probability-based estimate")
]:
    with col:
        st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value" style="font-size:{"19px" if len(value)>12 else "25px"}">{value}</div><div class="metric-sub">{sub}</div></div>', unsafe_allow_html=True)

st.write("")
st.markdown('<div class="section-heading">Employee risk assessment</div><div class="section-sub">Enter the employee profile below, then run the model to calculate an attrition estimate.</div>', unsafe_allow_html=True)

# ---------------- INPUT FORM ----------------
with st.form("employee_profile"):
    st.markdown("### 👤 Personal profile")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age", 18, 60, 30)
        gender = st.selectbox("Gender", ["Female", "Male"])
        marital = st.selectbox("Marital status", ["Single", "Married", "Divorced"])
    with c2:
        business_travel = st.selectbox("Business travel", ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])
        distance = st.number_input("Distance from home", 1, 29, 5)
        education = st.selectbox("Education level", [1, 2, 3, 4, 5], index=2)
    with c3:
        education_field = st.selectbox("Education field", ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other", "Human Resources"])
        department = st.selectbox("Department", ["Research & Development", "Sales", "Human Resources"])
        job_role = st.selectbox("Job role", ["Research Scientist", "Laboratory Technician", "Manufacturing Director", "Healthcare Representative", "Manager", "Sales Representative", "Research Director", "Sales Executive", "Human Resources"])

    st.markdown("---")
    st.markdown("### 💼 Role & compensation")
    a, b, c = st.columns(3)
    with a:
        job_level = st.number_input("Job level", 1, 5, 2)
        monthly_income = st.number_input("Monthly income", 1000, 20000, 6000, step=250)
        daily_rate = st.number_input("Daily rate", 100, 1500, 800)
        hourly_rate = st.number_input("Hourly rate", 30, 100, 65)
    with b:
        monthly_rate = st.number_input("Monthly rate", 2000, 27000, 14000, step=500)
        percent_hike = st.number_input("Percent salary hike", 11, 25, 15)
        performance = st.selectbox("Performance rating", [3, 4], index=0)
        overtime = st.selectbox("Overtime", ["No", "Yes"])
    with c:
        total_work_years = st.number_input("Total working years", 0, 40, 8)
        years_company = st.number_input("Years at company", 0, 40, 5)
        years_role = st.number_input("Years in current role", 0, 18, 3)
        years_manager = st.number_input("Years with current manager", 0, 17, 3)

    st.markdown("---")
    st.markdown("### 🧭 Engagement & workplace experience")
    x1, x2, x3 = st.columns(3)
    with x1:
        env_sat = st.slider("Environment satisfaction", 1, 4, 3)
        job_sat = st.slider("Job satisfaction", 1, 4, 3)
        involvement = st.slider("Job involvement", 1, 4, 3)
        relationship = st.slider("Relationship satisfaction", 1, 4, 3)
    with x2:
        work_life = st.slider("Work-life balance", 1, 4, 3)
        stock_option = st.selectbox("Stock option level", [0, 1, 2, 3], index=1)
        companies = st.number_input("Previous companies worked", 0, 9, 2)
        training = st.number_input("Training times last year", 0, 6, 3)
    with x3:
        years_promotion = st.number_input("Years since last promotion", 0, 15, 1)
        # The IBM HR dataset also includes these numeric fields.
        st.caption("The model uses the employee details above to build its 44-feature input vector.")

    submitted = st.form_submit_button("✨  ANALYZE ATTRITION RISK", use_container_width=True)

# ---------------- FEATURE ENGINEERING ----------------
if submitted:
    row = {
        "Age": age, "DailyRate": daily_rate, "DistanceFromHome": distance,
        "Education": education, "EnvironmentSatisfaction": env_sat,
        "HourlyRate": hourly_rate, "JobInvolvement": involvement,
        "JobLevel": job_level, "JobSatisfaction": job_sat,
        "MonthlyIncome": monthly_income, "MonthlyRate": monthly_rate,
        "NumCompaniesWorked": companies, "PercentSalaryHike": percent_hike,
        "PerformanceRating": performance, "RelationshipSatisfaction": relationship,
        "StockOptionLevel": stock_option, "TotalWorkingYears": total_work_years,
        "TrainingTimesLastYear": training, "WorkLifeBalance": work_life,
        "YearsAtCompany": years_company, "YearsInCurrentRole": years_role,
        "YearsSinceLastPromotion": years_promotion, "YearsWithCurrManager": years_manager,
        "BusinessTravel_Travel_Frequently": int(business_travel == "Travel_Frequently"),
        "BusinessTravel_Travel_Rarely": int(business_travel == "Travel_Rarely"),
        "Department_Research & Development": int(department == "Research & Development"),
        "Department_Sales": int(department == "Sales"),
        "EducationField_Life Sciences": int(education_field == "Life Sciences"),
        "EducationField_Marketing": int(education_field == "Marketing"),
        "EducationField_Medical": int(education_field == "Medical"),
        "EducationField_Other": int(education_field == "Other"),
        "EducationField_Technical Degree": int(education_field == "Technical Degree"),
        "Gender_Male": int(gender == "Male"),
        "JobRole_Human Resources": int(job_role == "Human Resources"),
        "JobRole_Laboratory Technician": int(job_role == "Laboratory Technician"),
        "JobRole_Manager": int(job_role == "Manager"),
        "JobRole_Manufacturing Director": int(job_role == "Manufacturing Director"),
        "JobRole_Research Director": int(job_role == "Research Director"),
        "JobRole_Research Scientist": int(job_role == "Research Scientist"),
        "JobRole_Sales Executive": int(job_role == "Sales Executive"),
        "JobRole_Sales Representative": int(job_role == "Sales Representative"),
        "MaritalStatus_Married": int(marital == "Married"),
        "MaritalStatus_Single": int(marital == "Single"),
        "OverTime_Yes": int(overtime == "Yes"),
    }

    expected = list(model.named_steps["standardscaler"].feature_names_in_)
    input_df = pd.DataFrame([[row[name] for name in expected]], columns=expected)
    probability = float(model.predict_proba(input_df)[0][list(model.classes_).index(1)])
    prediction = int(probability >= 0.5)
    retention = 1 - probability
    risk = "HIGH" if probability >= 0.65 else "MODERATE" if probability >= 0.35 else "LOW"
    risk_color = "#fb7185" if risk == "HIGH" else "#fbbf24" if risk == "MODERATE" else "#2dd4bf"

    st.markdown("---")
    st.markdown('<div class="section-heading">📊 Prediction analytics</div><div class="section-sub">Model output for the employee profile submitted above.</div>', unsafe_allow_html=True)
    left, right = st.columns([1.05, 1.25], gap="large")

    with left:
        # Keep the complete result panel in one HTML block. Streamlit may split
        # HTML containers across separate st.markdown calls, leaving an empty
        # rounded container and unwanted spacing in the rendered page.
        st.markdown(f"""
        <div class="result-panel">
            <div class="metric-label">ATTRITION RISK LEVEL</div>
            <div style="font-family:Manrope;font-size:34px;font-weight:800;color:{risk_color};margin:8px 0 2px">
                {risk} RISK
            </div>
            <div style="color:#c1d2df;font-size:14px">
                Estimated probability of attrition:
                <b style="color:#fff">{probability:.1%}</b>
            </div>
            <div class="risk-track">
                <div class="risk-fill" style="width:{probability * 100:.1f}%;background:{risk_color};"></div>
            </div>
            <div class="small-note">
                Classification threshold: 50% · Predicted class:
                {"Attrition" if prediction == 1 else "Likely to stay"}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with right:
        fig = go.Figure(data=[go.Pie(
            labels=["Attrition risk", "Retention probability"],
            values=[probability, retention],
            hole=.70,
            sort=False,
            marker=dict(colors=["#fb7185", "#2dd4bf"], line=dict(color="#102033", width=4)),
            textinfo="none",
            hovertemplate="%{label}<br>%{percent}<extra></extra>"
        )])
        fig.update_layout(
            height=300, margin=dict(t=8,b=8,l=8,r=8),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            showlegend=True, legend=dict(orientation="h", y=-0.05, x=.5, xanchor="center", font=dict(color="#d9e6ef", size=11)),
            annotations=[dict(text=f"<b>{probability:.1%}</b><br><span style='font-size:11px'>ATTRITION</span>", x=.5, y=.5, showarrow=False, font=dict(size=23, color="#f4f8fb"))]
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">ATTRITION PROBABILITY</div><div class="metric-value" style="color:#fb7185">{probability:.1%}</div><div class="metric-sub">Estimated likelihood</div></div>', unsafe_allow_html=True)
    with k2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">RETENTION PROBABILITY</div><div class="metric-value" style="color:#2dd4bf">{retention:.1%}</div><div class="metric-sub">Complementary probability</div></div>', unsafe_allow_html=True)
    with k3:
        st.markdown(f'<div class="metric-card"><div class="metric-label">MODEL DECISION</div><div class="metric-value" style="font-size:21px">{ "Attrition" if prediction else "Stay" }</div><div class="metric-sub">At a 0.50 probability threshold</div></div>', unsafe_allow_html=True)

    st.markdown("### 💡 Suggested next step")
    if risk == "HIGH":
        st.warning("The model estimates elevated attrition probability. Consider a supportive, confidential conversation to understand the employee's experience, workload, growth opportunities, and support needs.")
    elif risk == "MODERATE":
        st.info("The model estimates a moderate attrition probability. Consider checking in on job satisfaction, career development, work-life balance, and workplace support.")
    else:
        st.success("The model estimates a lower attrition probability. Continue regular engagement and maintain a supportive work environment.")

    st.markdown('<div class="small-note">Important: This is an educational model estimate based on historical patterns. It may be wrong, can reflect dataset bias, and should not be used to make hiring, firing, promotion, or other employment decisions.</div>', unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="section-card">
      <div class="section-heading">How it works</div>
      <div class="section-sub">Complete the employee profile and select <b>Analyze Attrition Risk</b>. Your prediction and analytics will appear below.</div>
      <div style="display:flex;gap:12px;flex-wrap:wrap">
        <div style="flex:1;min-width:170px;background:#172b41;border:1px solid #35516a;border-radius:12px;padding:15px">
          <div style="font-size:22px">01</div><b>Enter profile</b><div class="small-note">Add role, salary, experience and satisfaction details.</div>
        </div>
        <div style="flex:1;min-width:170px;background:#172b41;border:1px solid #35516a;border-radius:12px;padding:15px">
          <div style="font-size:22px">02</div><b>Run prediction</b><div class="small-note">The trained Logistic Regression pipeline scores the profile.</div>
        </div>
        <div style="flex:1;min-width:170px;background:#172b41;border:1px solid #35516a;border-radius:12px;padding:15px">
          <div style="font-size:22px">03</div><b>Explore results</b><div class="small-note">Review the risk estimate and probability chart.</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br><div style='text-align:center;color:#7891a5;font-size:11px'>ATTRITIONIQ · EMPLOYEE ATTRITION PREDICTION · MACHINE LEARNING PROJECT</div>", unsafe_allow_html=True)
