import os
import io
import datetime
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Employee Attrition Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling for Metric Cards and Dashboard Layout
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .metric-label {
        font-size: 0.85rem;
        color: #64748B;
        font-weight: 600;
        text-transform: uppercase;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #0F172A;
    }
    .status-leave {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 12px;
        border-radius: 8px;
        font-weight: 700;
        text-align: center;
        font-size: 1.2rem;
        border: 1px solid #FCA5A5;
    }
    .status-stay {
        background-color: #D1FAE5;
        color: #065F46;
        padding: 12px;
        border-radius: 8px;
        font-weight: 700;
        text-align: center;
        font-size: 1.2rem;
        border: 1px solid #6EE7B7;
    }
    .footer {
        text-align: center;
        color: #9CA3AF;
        font-size: 0.85rem;
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid #E5E7EB;
    }
</style>
""", unsafe_allow_html=True)

# Set Seaborn Visual Theme
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.titlesize': 13
})

# ==========================================
# SESSION STATE INITIALIZATION
# ==========================================
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "reset_trigger" not in st.session_state:
    st.session_state.reset_trigger = False

# ==========================================
# RESOURCE LOADING (CACHED)
# ==========================================
@st.cache_resource
def load_model(model_filename):
    """Dynamically loads a machine learning model pipeline/object."""
    path = os.path.join("models", model_filename)
    if not os.path.exists(path):
        st.error(f"Model file not found: {path}")
        return None
    try:
        return joblib.load(path)
    except Exception as e:
        st.error(f"Error loading model {model_filename}: {str(e)}")
        return None

@st.cache_resource
def load_preprocessing_objects():
    """Loads all saved scaler, encoder, and column feature metadata."""
    objects = {}
    filenames = {
        "scaler": "scaler.pkl",
        "onehot_encoder": "onehot_encoder.pkl",
        "gender_encoder": "gender_encoder.pkl",
        "overtime_encoder": "overtime_encoder.pkl",
        "feature_columns": "feature_columns.pkl"
    }
    for key, filename in filenames.items():
        path = os.path.join("models", filename)
        if os.path.exists(path):
            try:
                objects[key] = joblib.load(path)
            except Exception as e:
                st.error(f"Error loading {filename}: {str(e)}")
                objects[key] = None
        else:
            objects[key] = None
    return objects

@st.cache_data
def load_csv_data(filename):
    """Loads auxiliary CSV files for metrics and feature importances."""
    path = os.path.join("models", filename)
    if os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception as e:
            st.warning(f"Could not read {filename}: {str(e)}")
            return None
    return None

preprocessing_objs = load_preprocessing_objects()
model_results_df = load_csv_data("model_results.csv")
feature_importance_df = load_csv_data("feature_importance.csv")

# ==========================================
# SIDEBAR SETUP & MODEL MAPPING
# ==========================================
st.sidebar.image("https://img.icons8.com/color/96/000000/manager.png", width=70)
st.sidebar.title("Control Panel")
st.sidebar.markdown("---")

model_mapping = {
    "Logistic Regression": {"file": "logistic_regression.pkl", "scale": True},
    "Random Forest": {"file": "random_forest.pkl", "scale": False},
    "XGBoost": {"file": "xgboost.pkl", "scale": False},
    "SVM": {"file": "svm.pkl", "scale": True},
    "KNN": {"file": "knn.pkl", "scale": True},
    "Naive Bayes": {"file": "naive_bayes.pkl", "scale": False}
}

selected_model_name = st.sidebar.selectbox(
    "Select ML Algorithm",
    options=list(model_mapping.keys()),
    index=1
)

model_info = model_mapping[selected_model_name]
current_model = load_model(model_info["file"])

st.sidebar.markdown("---")
st.sidebar.subheader("Model Status")
if current_model is not None:
    st.sidebar.success(f"Loaded: {selected_model_name}")
    st.sidebar.info(f"Scaling Required: **{model_info['scale']}**")
else:
    st.sidebar.error("Model unavailable. Check models/ directory.")

st.sidebar.markdown("---")
st.sidebar.caption("IBM HR Analytics Enterprise Suite v2.4")

# ==========================================
# HELPER FUNCTIONS & DATA PROCESSING
# ==========================================
def reset_form():
    """Resets input components back to standard defaults."""
    st.session_state.reset_trigger = not st.session_state.reset_trigger

def preprocess_input(input_dict, prep_objs, should_scale):
    """
    Transforms single employee raw dict input into encoded, scaled array
    strictly matching trained feature_columns.
    """
    df_raw = pd.DataFrame([input_dict])
    
    # 1. Binary Encoding via LabelEncoder objects (or fallback map)
    if prep_objs.get("gender_encoder") is not None:
        try:
            df_raw["Gender"] = prep_objs["gender_encoder"].transform(df_raw["Gender"])
        except Exception:
            df_raw["Gender"] = df_raw["Gender"].map({"Male": 1, "Female": 0})
    else:
        df_raw["Gender"] = df_raw["Gender"].map({"Male": 1, "Female": 0})

    if prep_objs.get("overtime_encoder") is not None:
        try:
            df_raw["OverTime"] = prep_objs["overtime_encoder"].transform(df_raw["OverTime"])
        except Exception:
            df_raw["OverTime"] = df_raw["OverTime"].map({"Yes": 1, "No": 0})
    else:
        df_raw["OverTime"] = df_raw["OverTime"].map({"Yes": 1, "No": 0})

    categorical_cols = ["BusinessTravel", "Department", "EducationField", "JobRole", "MaritalStatus"]
    
    # 2. Categorical One-Hot Encoding
    if prep_objs.get("onehot_encoder") is not None:
        try:
            ohe = prep_objs["onehot_encoder"]
            encoded_cats = ohe.transform(df_raw[categorical_cols])
            if hasattr(ohe, "get_feature_names_out"):
                cat_feature_names = ohe.get_feature_names_out(categorical_cols)
            else:
                cat_feature_names = ohe.get_feature_names(categorical_cols)
            df_encoded_cats = pd.DataFrame(encoded_cats, columns=cat_feature_names, index=df_raw.index)
            df_processed = pd.concat([df_raw.drop(columns=categorical_cols), df_encoded_cats], axis=1)
        except Exception as e:
            st.error(f"OneHotEncoder transformation error: {str(e)}")
            df_processed = pd.get_dummies(df_raw, columns=categorical_cols)
    else:
        df_processed = pd.get_dummies(df_raw, columns=categorical_cols)

    # 3. Align Columns with Training Dataset Schema
    expected_cols = prep_objs.get("feature_columns")
    if expected_cols is not None:
        for col in expected_cols:
            if col not in df_processed.columns:
                df_processed[col] = 0
        df_processed = df_processed[expected_cols]

    # 4. Feature Scaling Conditional Step
    if should_scale and prep_objs.get("scaler") is not None:
        try:
            scaled_array = prep_objs["scaler"].transform(df_processed)
            df_final = pd.DataFrame(scaled_array, columns=df_processed.columns)
        except Exception as e:
            st.warning(f"Scaling warning: {str(e)}. Proceeding unscaled.")
            df_final = df_processed
    else:
        df_final = df_processed

    return df_final

# ==========================================
# MAIN APPLICATION BODY
# ==========================================
st.markdown('<div class="main-header">Employee Attrition Prediction Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Industrial Machine Learning Analytics System based on IBM HR Analytics Data</div>', unsafe_allow_html=True)

tabs = st.tabs([
    "🔮 Predict Attrition", 
    "📈 Model Analytics & Metrics", 
    "📜 Prediction History", 
    "ℹ️ Project & Dataset Info"
])

# ------------------------------------------
# TAB 1: PREDICTION PIPELINE & INPUT FORM
# ------------------------------------------
with tabs[0]:
    st.subheader("Employee Data Entry")
    st.caption("Adjust employee demographics, job role, and compensation features below:")

    # Form Reset Handler Key
    reset_key = "r1" if st.session_state.reset_trigger else "r0"

    with st.form(key=f"employee_form_{reset_key}"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("##### 👤 Demographics")
            age = st.slider("Age", 18, 60, 35)
            gender = st.selectbox("Gender", ["Male", "Female"])
            marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
            distance_from_home = st.slider("Distance From Home (km)", 1, 30, 8)
            education = st.selectbox("Education Level", [1, 2, 3, 4, 5], 
                                     format_func=lambda x: {1: "1 - Below College", 2: "2 - College", 3: "3 - Bachelor", 4: "4 - Master", 5: "5 - Doctor"}[x], index=2)
            education_field = st.selectbox("Education Field", ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Human Resources", "Other"])

        with col2:
            st.markdown("##### 💼 Job & Organization")
            department = st.selectbox("Department", ["Research & Development", "Sales", "Human Resources"])
            job_role = st.selectbox("Job Role", [
                "Sales Executive", "Research Scientist", "Laboratory Technician",
                "Manufacturing Director", "Healthcare Representative", "Manager",
                "Sales Representative", "Research Director", "Human Resources"
            ])
            job_level = st.slider("Job Level", 1, 5, 2)
            business_travel = st.selectbox("Business Travel", ["Travel_Rarely", "Travel_Frequently", "Non-Travel"])
            overtime = st.selectbox("OverTime", ["No", "Yes"])
            stock_option_level = st.slider("Stock Option Level", 0, 3, 1)

        with col3:
            st.markdown("##### 💵 Compensation & Satisfaction")
            monthly_income = st.number_input("Monthly Income ($)", min_value=1000, max_value=20000, value=6500, step=250)
            daily_rate = st.number_input("Daily Rate ($)", min_value=100, max_value=1500, value=800, step=50)
            hourly_rate = st.number_input("Hourly Rate ($)", min_value=30, max_value=100, value=65, step=5)
            monthly_rate = st.number_input("Monthly Rate ($)", min_value=2000, max_value=27000, value=14000, step=500)
            percent_salary_hike = st.slider("Percent Salary Hike (%)", 10, 25, 14)
            environment_satisfaction = st.slider("Environment Satisfaction (1-4)", 1, 4, 3)
            job_satisfaction = st.slider("Job Satisfaction (1-4)", 1, 4, 3)
            relationship_satisfaction = st.slider("Relationship Satisfaction (1-4)", 1, 4, 3)
            work_life_balance = st.slider("Work Life Balance (1-4)", 1, 4, 3)

        st.markdown("---")
        col4, col5 = st.columns(2)

        with col4:
            st.markdown("##### ⌛ Experience & Tenure")
            total_working_years = st.slider("Total Working Years", 0, 40, 10)
            num_companies_worked = st.slider("Num Companies Worked", 0, 9, 2)
            training_times_last_year = st.slider("Training Times Last Year", 0, 6, 3)

        with col5:
            st.markdown("##### 🏢 Company Tenure Specifics")
            years_at_company = st.slider("Years At Company", 0, 40, 5)
            years_in_current_role = st.slider("Years In Current Role", 0, 18, 3)
            years_since_last_promotion = st.slider("Years Since Last Promotion", 0, 15, 1)
            years_with_curr_manager = st.slider("Years With Current Manager", 0, 18, 3)
            job_involvement = st.slider("Job Involvement (1-4)", 1, 4, 3)

        st.markdown("---")
        btn_col1, btn_col2, _ = st.columns([2, 2, 6])
        with btn_col1:
            submit_btn = st.form_submit_button("🔥 Predict Attrition", use_container_width=True)
        with btn_col2:
            reset_btn = st.form_submit_button("🔄 Reset Inputs", on_click=reset_form, use_container_width=True)

    # Dictionary construction from form inputs
    raw_inputs = {
        "Age": age,
        "BusinessTravel": business_travel,
        "DailyRate": daily_rate,
        "Department": department,
        "DistanceFromHome": distance_from_home,
        "Education": education,
        "EducationField": education_field,
        "EnvironmentSatisfaction": environment_satisfaction,
        "Gender": gender,
        "HourlyRate": hourly_rate,
        "JobInvolvement": job_involvement,
        "JobLevel": job_level,
        "JobRole": job_role,
        "JobSatisfaction": job_satisfaction,
        "MaritalStatus": marital_status,
        "MonthlyIncome": monthly_income,
        "MonthlyRate": monthly_rate,
        "NumCompaniesWorked": num_companies_worked,
        "OverTime": overtime,
        "PercentSalaryHike": percent_salary_hike,
        "RelationshipSatisfaction": relationship_satisfaction,
        "StockOptionLevel": stock_option_level,
        "TotalWorkingYears": total_working_years,
        "TrainingTimesLastYear": training_times_last_year,
        "WorkLifeBalance": work_life_balance,
        "YearsAtCompany": years_at_company,
        "YearsInCurrentRole": years_in_current_role,
        "YearsSinceLastPromotion": years_since_last_promotion,
        "YearsWithCurrManager": years_with_curr_manager
    }

    if submit_btn:
        if current_model is None:
            st.error("Cannot perform prediction because selected model failed to load.")
        else:
            try:
                # Preprocessing execution
                processed_df = preprocess_input(
                    raw_inputs, 
                    preprocessing_objs, 
                    should_scale=model_info["scale"]
                )

                # ML Inference
                prediction = current_model.predict(processed_df)[0]
                
                if hasattr(current_model, "predict_proba"):
                    probabilities = current_model.predict_proba(processed_df)[0]
                    prob_stay = probabilities[0]
                    prob_leave = probabilities[1]
                else:
                    # Fallback for models without direct probability outputs
                    prob_leave = 1.0 if prediction == 1 or prediction == "Yes" else 0.0
                    prob_stay = 1.0 - prob_leave

                is_attrition = (prediction == 1 or prediction == "Yes")
                confidence = prob_leave if is_attrition else prob_stay

                st.markdown("### Prediction Results")
                res_col1, res_col2, res_col3 = st.columns([4, 4, 4])

                with res_col1:
                    st.markdown("#### Attrition Status")
                    if is_attrition:
                        st.markdown('<div class="status-leave">⚠️ Likely to Leave</div>', unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="status-stay">✅ Likely to Stay</div>', unsafe_allow_html=True)

                with res_col2:
                    st.markdown("#### Model Confidence")
                    st.metric(
                        label="Confidence Level", 
                        value=f"{confidence * 100:.2f}%",
                        delta="High Risk" if is_attrition else "Low Risk",
                        delta_color="inverse" if is_attrition else "normal"
                    )

                with res_col3:
                    st.markdown("#### Calculated Risk Score")
                    st.progress(float(prob_leave))
                    st.caption(f"Attrition Probability Index: **{prob_leave:.4f}**")

                st.markdown("---")
                
                # Visual Distributions of Probability
                st.markdown("#### Risk Distribution Breakdown")
                fig_prob, ax_prob = plt.subplots(figsize=(8, 2.5))
                categories = ['Likely to Stay', 'Likely to Leave']
                probs = [prob_stay, prob_leave]
                colors = ['#10B981', '#EF4444']

                bars = ax_prob.barh(categories, probs, color=colors, height=0.5)
                ax_prob.set_xlim(0, 1.0)
                ax_prob.set_xlabel('Probability Score')
                ax_prob.set_title(f'Prediction Probabilities ({selected_model_name})')

                for bar, p in zip(bars, probs):
                    ax_prob.text(p + 0.02, bar.get_y() + bar.get_height()/2, f"{p*100:.1f}%", 
                                 va='center', ha='left', fontweight='bold', fontsize=10)

                sns.despine(top=True, right=True)
                plt.tight_layout()
                st.pyplot(fig_prob)

                # Session log append
                record = raw_inputs.copy()
                record["Timestamp"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                record["Model Used"] = selected_model_name
                record["Prediction"] = "Likely to Leave" if is_attrition else "Likely to Stay"
                record["Attrition Probability"] = f"{prob_leave:.4f}"
                record["Confidence"] = f"{confidence*100:.2f}%"
                
                st.session_state.prediction_history.insert(0, record)

            except Exception as e:
                st.error(f"Error executing prediction pipeline: {str(e)}")
                st.exception(e)

# ------------------------------------------
# TAB 2: MODEL ANALYTICS & PERFORMANCE
# ------------------------------------------
with tabs[1]:
    st.subheader("Model Performance Evaluation")

    if model_results_df is not None:
        m_col1, m_col2 = st.columns([8, 4])

        with m_col1:
            st.markdown("##### Performance Comparison across Algorithms")
            st.dataframe(
                model_results_df.style.highlight_max(axis=0, color="#D1FAE5"),
                use_container_width=True
            )

        with m_col2:
            st.markdown("##### Best Performing Model")
            if "Accuracy" in model_results_df.columns and "Model" in model_results_df.columns:
                best_idx = model_results_df["Accuracy"].idxmax()
                best_model_name = model_results_df.loc[best_idx, "Model"]
                best_acc = model_results_df.loc[best_idx, "Accuracy"]

                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Top Algorithm</div>
                    <div class="metric-value">{best_model_name}</div>
                    <div style="margin-top: 8px; color: #059669; font-weight: 600;">
                        Accuracy: {best_acc if isinstance(best_acc, str) else f"{best_acc*100:.2f}%"}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.info("Columns 'Model' and 'Accuracy' needed in model_results.csv")

        st.markdown("---")
        st.markdown("### Comparative Performance Charts")

        c_col1, c_col2 = st.columns(2)

        with c_col1:
            st.markdown("##### Model Accuracy Benchmark")
            if "Model" in model_results_df.columns and "Accuracy" in model_results_df.columns:
                fig_acc, ax_acc = plt.subplots(figsize=(7, 4.5))
                
                # Convert string percentages if needed
                y_vals = model_results_df["Accuracy"]
                if y_vals.dtype == object:
                    y_vals = y_vals.str.rstrip('%').astype('float') / 100.0

                sns.barplot(
                    x="Model", 
                    y=y_vals, 
                    data=model_results_df, 
                    palette="Blues_d", 
                    ax=ax_acc
                )
                ax_acc.set_ylabel("Accuracy Score")
                ax_acc.set_ylim(0, 1.0)
                plt.xticks(rotation=30, ha='right')
                
                for p in ax_acc.patches:
                    height = p.get_height()
                    if not np.isnan(height):
                        ax_acc.annotate(f'{height:.2f}',
                                        (p.get_x() + p.get_width() / 2., height),
                                        ha='center', va='bottom',
                                        xytext=(0, 3), textcoords='offset points', fontsize=8)

                sns.despine(top=True, right=True)
                plt.tight_layout()
                st.pyplot(fig_acc)
            else:
                st.warning("model_results.csv must contain 'Model' and 'Accuracy' columns.")

        with c_col2:
            st.markdown("##### Model Distribution Overview")
            if "Model" in model_results_df.columns:
                fig_pie, ax_pie = plt.subplots(figsize=(6, 4.5))
                models_count = len(model_results_df)
                colors_list = sns.color_palette("Set2", models_count)
                
                ax_pie.pie(
                    [1]*models_count, 
                    labels=model_results_df["Model"], 
                    autopct='%1.1f%%', 
                    startangle=140, 
                    colors=colors_list,
                    wedgeprops=dict(width=0.4, edgecolor='w')
                )
                ax_pie.set_title("Evaluated ML Algorithms")
                plt.tight_layout()
                st.pyplot(fig_pie)

    else:
        st.warning("`models/model_results.csv` missing or invalid. Complete evaluation metrics display unavailable.")

    st.markdown("---")
    st.markdown("### Feature Importance Analysis")

    if feature_importance_df is not None:
        if "Feature" in feature_importance_df.columns and "Importance" in feature_importance_df.columns:
            top_10_features = feature_importance_df.sort_values(by="Importance", ascending=False).head(10)

            fig_fi, ax_fi = plt.subplots(figsize=(10, 4.5))
            sns.barplot(
                x="Importance", 
                y="Feature", 
                data=top_10_features, 
                palette="Viridis", 
                ax=ax_fi
            )
            ax_fi.set_title("Top 10 Drivers of Employee Attrition")
            ax_fi.set_xlabel("Relative Importance Score")
            
            for p in ax_fi.patches:
                width = p.get_width()
                ax_fi.annotate(f'{width:.3f}',
                               (width + 0.002, p.get_y() + p.get_height() / 2.),
                               va='center', ha='left', fontsize=9)

            sns.despine(top=True, right=True)
            plt.tight_layout()
            st.pyplot(fig_fi)
        else:
            st.warning("`feature_importance.csv` must contain 'Feature' and 'Importance' headers.")
    else:
        st.info("`models/feature_importance.csv` not found. Feature importance plot omitted.")

# ------------------------------------------
# TAB 3: PREDICTION HISTORY & EXPORT
# ------------------------------------------
with tabs[2]:
    st.subheader("Historical Session Predictions")

    if len(st.session_state.prediction_history) > 0:
        history_df = pd.DataFrame(st.session_state.prediction_history)

        st.markdown("##### Logged Inference Records")
        st.dataframe(history_df, use_container_width=True)

        col_hist1, col_hist2 = st.columns([3, 7])

        with col_hist1:
            # CSV Download Button
            csv_buffer = io.StringIO()
            history_df.to_csv(csv_buffer, index=False)
            csv_data = csv_buffer.getvalue()

            st.download_button(
                label="📥 Download Prediction Log (CSV)",
                data=csv_data,
                file_name=f"attrition_predictions_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )

        with col_hist2:
            if st.button("🗑️ Clear History Log"):
                st.session_state.prediction_history = []
                st.rerun()

    else:
        st.info("No predictions recorded in current session. Run inference in the 'Predict Attrition' tab to populate this log.")

# ------------------------------------------
# TAB 4: PROJECT & DATASET INFORMATION
# ------------------------------------------
with tabs[3]:
    st.subheader("Project & Dataset Overview")

    col_info1, col_info2 = st.columns(2)

    with col_info1:
        st.markdown("""
        #### 📌 Project Background
        Employee attrition poses significant costs to organizations in recruitment, onboarding, and lost operational knowledge. 
        This application utilizes enterprise-grade machine learning algorithms trained on human resource parameters to calculate 
        attrition risk proactively.

        ##### Key Objectives:
        * Predict whether an employee is at risk of leaving the organization.
        * Provide actionable insights via probability scoring.
        * Help HR business partners identify key drivers of employee turnover.
        """)

        st.markdown("""
        #### 🛠️ Machine Learning Pipeline
        * **Preprocessing**: One-Hot Encoding for multi-class categorical features, Label Encoding for binary features, and Robust Standard Scaling.
        * **Classification Algorithms**:
          * Logistic Regression
          * Random Forest Classifier
          * XGBoost Classifier
          * Support Vector Machine (SVM)
          * K-Nearest Neighbors (KNN)
          * Gaussian Naive Bayes
        """)

    with col_info2:
        st.markdown("""
        #### 📊 Dataset Specifications
        **Dataset Name**: IBM HR Analytics Employee Attrition & Performance Dataset
        
        ##### Core Attribute Categories:
        * **Demographics**: Age, Gender, Marital Status, Education, Distance From Home.
        * **Employment Context**: Department, Job Role, Job Level, Business Travel, OverTime.
        * **Compensation**: Monthly Income, Rates, Percent Salary Hike, Stock Option Level.
        * **Satisfaction & Engagement**: Environment/Job/Relationship Satisfaction, Work-Life Balance.
        * **Tenure Details**: Years at Company, Total Working Years, Years in Current Role, Years with Manager.

        ##### Target Variable:
        * **Attrition**: `Yes` (1) or `No` (0)
        """)

    st.markdown("---")
    st.markdown("### System Architecture & Pipeline")
    
    with st.expander("🔍 View Technical Preprocessing & Model Selection Details"):
        st.markdown("""
        1. **Feature Column Alignment**: Dynamic schema alignment ensures features passed during inference exactly match the matrix columns trained inside `models/feature_columns.pkl`.
        2. **Conditional Scaling Protocol**:
           * **Scaled Models**: Logistic Regression, SVM, KNN require zero-mean, unit-variance scaled numeric features (`scaler.pkl`).
           * **Unscaled Models**: Tree-based algorithms (Random Forest, XGBoost) and Gaussian Naive Bayes receive raw unscaled arrays to preserve decision boundaries.
        3. **Fault Tolerance**: Missing file boundaries are caught gracefully to prevent application downtime in production environments.
        """)

# ==========================================
# FOOTER & AUTHOR SECTION
# ==========================================
st.markdown("""
<div class="footer">
    <strong>Employee Attrition Prediction Dashboard</strong> | Designed for Enterprise HR Analytics <br>
    Built with Streamlit, Scikit-Learn, XGBoost, and Python | Senior Machine Learning Engineering Standard
</div>
""", unsafe_allow_html=True)