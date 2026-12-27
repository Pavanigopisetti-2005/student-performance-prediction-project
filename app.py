"""
Student Performance Prediction System - Streamlit Web Application
-----------------------------------------------------------------
Run this app with:
    streamlit run app.py

Make sure you run `python main.py` first so the trained model is saved in `models/`.
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Page Setup & File Paths
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.joblib"
OUTPUTS_DIR = BASE_DIR / "outputs"


@st.cache_resource
def load_artifacts():
    """Load the saved Joblib model pipeline and metadata."""
    model = joblib.load(MODEL_PATH)
    metadata = joblib.load(METADATA_PATH)
    return model, metadata


def get_performance_band(score: float) -> tuple[str, str]:
    """Return a clear performance label and message based on the predicted score."""
    if score >= 85:
        return "Excellent", "Outstanding performance! Keep maintaining these strong habits."
    if score >= 75:
        return "Very Good", "Strong academic performance with great momentum."
    if score >= 68:
        return "Good", "Solid performance. Small improvements in study time or attendance can push this higher."
    if score >= 60:
        return "Average", "Satisfactory baseline. Consistent study routines and extra support could raise the score."
    return "Needs Improvement", "Consider increasing study hours, attendance, motivation, or tutoring support."


def get_personalized_tips(inputs: dict) -> list[str]:
    """Generate beginner-friendly, practical tips from the student's entered details."""
    tips = []
    if inputs["Hours_Studied"] < 15:
        tips.append("Increase weekly **Hours Studied** (e.g., aim for 18–25 hours/week with focused sessions).")
    if inputs["Attendance"] < 80:
        tips.append("Improving **Attendance** above 85–90% is one of the strongest ways to boost exam scores.")
    if inputs["Sleep_Hours"] < 6:
        tips.append("Getting **6–8 hours of sleep** helps memory retention and exam focus.")
    if inputs["Tutoring_Sessions"] == 0 and inputs["Previous_Scores"] < 70:
        tips.append("Adding **1–2 tutoring sessions** per month may help strengthen foundational topics.")
    if inputs["Internet_Access"] == "No":
        tips.append("Offline or library study resources can help bridge limited **Internet Access**.")
    if inputs["Motivation_Level"] == "Low":
        tips.append("Setting small weekly goals and tracking progress can help build **Motivation**.")
    if not tips:
        tips.append("Great balance across study habits, attendance, and support factors! Keep it up.")
    return tips


def main():
    st.title("🎓 Student Performance Prediction System")
    st.write(
        "Enter student details below to predict their **Exam Score** using the best-performing "
        "Machine Learning model trained on `StudentPerformanceFactors.csv`."
    )

    # Check whether main.py has been run first
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        st.error(
            "Trained model files were not found in the `models/` folder. "
            "Please run `python main.py` first in your terminal to train and save the model."
        )
        st.stop()

    model, metadata = load_artifacts()
    best_model_name = metadata["best_model_name"]
    best_metrics = metadata["best_metrics"]
    num_stats = metadata["numeric_stats"]
    cat_options = metadata["categorical_options"]

    # Sidebar summary
    with st.sidebar:
        st.header("📌 Model Summary")
        st.success(f"**Active Model:**\n{best_model_name}")
        st.metric("R² Score (Test)", f"{best_metrics['R2_Score']:.4f}")
        st.metric("MAE (Test)", f"{best_metrics['MAE']:.4f}")
        st.metric("MSE (Test)", f"{best_metrics['MSE']:.4f}")
        st.divider()
        st.caption(
            f"Dataset: {metadata['dataset_rows']:,} students × {metadata['dataset_columns']} columns\n\n"
            f"Train / Test Split: {metadata['train_rows']:,} / {metadata['test_rows']:,}"
        )

    tab_predict, tab_performance, tab_eda = st.tabs(
        ["🔮 Predict Exam Score", "📊 Model Performance", "📈 Data Insights (EDA)"]
    )

    # -----------------------------------------------------------------------
    # Tab 1: Prediction Form
    # -----------------------------------------------------------------------
    with tab_predict:
        with st.form("prediction_form"):
            st.subheader("1. Study & Academic Habits")
            col1, col2, col3 = st.columns(3)

            with col1:
                hours_studied = st.slider(
                    "Hours Studied (per week)",
                    min_value=num_stats["Hours_Studied"]["min"],
                    max_value=num_stats["Hours_Studied"]["max"],
                    value=num_stats["Hours_Studied"]["median"],
                )
                previous_scores = st.slider(
                    "Previous Scores",
                    min_value=num_stats["Previous_Scores"]["min"],
                    max_value=num_stats["Previous_Scores"]["max"],
                    value=num_stats["Previous_Scores"]["median"],
                )
            with col2:
                attendance = st.slider(
                    "Attendance (%)",
                    min_value=num_stats["Attendance"]["min"],
                    max_value=num_stats["Attendance"]["max"],
                    value=num_stats["Attendance"]["median"],
                )
                tutoring_sessions = st.slider(
                    "Tutoring Sessions (per month)",
                    min_value=num_stats["Tutoring_Sessions"]["min"],
                    max_value=num_stats["Tutoring_Sessions"]["max"],
                    value=num_stats["Tutoring_Sessions"]["median"],
                )
            with col3:
                sleep_hours = st.slider(
                    "Sleep Hours (per night)",
                    min_value=num_stats["Sleep_Hours"]["min"],
                    max_value=num_stats["Sleep_Hours"]["max"],
                    value=num_stats["Sleep_Hours"]["median"],
                )
                physical_activity = st.slider(
                    "Physical Activity (hours/week)",
                    min_value=num_stats["Physical_Activity"]["min"],
                    max_value=num_stats["Physical_Activity"]["max"],
                    value=num_stats["Physical_Activity"]["median"],
                )

            st.subheader("2. Support & Environment Factors")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                parental_involvement = st.selectbox(
                    "Parental Involvement",
                    options=cat_options["Parental_Involvement"],
                    index=cat_options["Parental_Involvement"].index("Medium"),
                )
                family_income = st.selectbox(
                    "Family Income",
                    options=cat_options["Family_Income"],
                    index=cat_options["Family_Income"].index("Medium"),
                )
            with c2:
                access_to_resources = st.selectbox(
                    "Access to Resources",
                    options=cat_options["Access_to_Resources"],
                    index=cat_options["Access_to_Resources"].index("Medium"),
                )
                teacher_quality = st.selectbox(
                    "Teacher Quality",
                    options=cat_options["Teacher_Quality"],
                    index=cat_options["Teacher_Quality"].index("Medium"),
                )
            with c3:
                motivation_level = st.selectbox(
                    "Motivation Level",
                    options=cat_options["Motivation_Level"],
                    index=cat_options["Motivation_Level"].index("Medium"),
                )
                internet_access = st.selectbox(
                    "Internet Access",
                    options=cat_options["Internet_Access"],
                    index=cat_options["Internet_Access"].index("Yes"),
                )
            with c4:
                parental_education = st.selectbox(
                    "Parental Education Level",
                    options=cat_options["Parental_Education_Level"],
                    index=cat_options["Parental_Education_Level"].index("College"),
                )
                distance_from_home = st.selectbox(
                    "Distance from Home",
                    options=cat_options["Distance_from_Home"],
                    index=cat_options["Distance_from_Home"].index("Near"),
                )

            st.subheader("3. Personal & School Details")
            p1, p2, p3, p4, p5 = st.columns(5)
            with p1:
                extracurricular = st.selectbox(
                    "Extracurricular Activities",
                    options=cat_options["Extracurricular_Activities"],
                    index=cat_options["Extracurricular_Activities"].index("Yes"),
                )
            with p2:
                school_type = st.selectbox(
                    "School Type",
                    options=cat_options["School_Type"],
                    index=cat_options["School_Type"].index("Public"),
                )
            with p3:
                peer_influence = st.selectbox(
                    "Peer Influence",
                    options=cat_options["Peer_Influence"],
                    index=cat_options["Peer_Influence"].index("Neutral"),
                )
            with p4:
                learning_disabilities = st.selectbox(
                    "Learning Disabilities",
                    options=cat_options["Learning_Disabilities"],
                    index=cat_options["Learning_Disabilities"].index("No"),
                )
            with p5:
                gender = st.selectbox(
                    "Gender",
                    options=cat_options["Gender"],
                    index=cat_options["Gender"].index("Male"),
                )

            submitted = st.form_submit_button("Predict Exam Score", type="primary", width="stretch")

        if submitted:
            # Build a single-row DataFrame using the EXACT dataset column names
            input_data = {
                "Hours_Studied": hours_studied,
                "Attendance": attendance,
                "Parental_Involvement": parental_involvement,
                "Access_to_Resources": access_to_resources,
                "Extracurricular_Activities": extracurricular,
                "Sleep_Hours": sleep_hours,
                "Previous_Scores": previous_scores,
                "Motivation_Level": motivation_level,
                "Internet_Access": internet_access,
                "Tutoring_Sessions": tutoring_sessions,
                "Family_Income": family_income,
                "Teacher_Quality": teacher_quality,
                "School_Type": school_type,
                "Peer_Influence": peer_influence,
                "Physical_Activity": physical_activity,
                "Learning_Disabilities": learning_disabilities,
                "Parental_Education_Level": parental_education,
                "Distance_from_Home": distance_from_home,
                "Gender": gender,
            }
            input_df = pd.DataFrame([input_data])[metadata["feature_columns"]]

            # Make prediction and clamp to the valid 0–100 score range
            raw_prediction = float(model.predict(input_df)[0])
            predicted_score = max(0.0, min(100.0, raw_prediction))
            band, message = get_performance_band(predicted_score)

            st.divider()
            st.subheader("🎯 Prediction Result")

            res_col1, res_col2, res_col3 = st.columns([1.2, 1.2, 1.6])
            with res_col1:
                st.metric("Predicted Exam Score", f"{predicted_score:.1f} / 100")
            with res_col2:
                st.metric("Performance Category", band)
            with res_col3:
                st.info(message)

            st.progress(predicted_score / 100.0, text=f"Score Progress: {predicted_score:.1f}%")

            st.markdown("#### 💡 Actionable Suggestions")
            for tip in get_personalized_tips(input_data):
                st.markdown(f"- {tip}")

            with st.expander("View Submitted Input Data"):
                st.dataframe(input_df, width="stretch")

    # -----------------------------------------------------------------------
    # Tab 2: Model Performance
    # -----------------------------------------------------------------------
    with tab_performance:
        st.subheader("Model Comparison Results")
        metrics_df = pd.DataFrame(metadata["all_metrics"])
        st.dataframe(metrics_df, width="stretch", hide_index=True)

        st.markdown(
            f"**Selected Best Model:** `{best_model_name}` "
            f"(Highest **R² Score** = `{best_metrics['R2_Score']:.4f}`, "
            f"**MAE** = `{best_metrics['MAE']:.4f}`, "
            f"**MSE** = `{best_metrics['MSE']:.4f}`)"
        )

        img_col1, img_col2 = st.columns(2)
        comp_path = OUTPUTS_DIR / "model_comparison.png"
        avp_path = OUTPUTS_DIR / "actual_vs_predicted.png"
        if comp_path.exists():
            with img_col1:
                st.image(str(comp_path), caption="Model Comparison (R² Score & MAE)", width="stretch")
        if avp_path.exists():
            with img_col2:
                st.image(str(avp_path), caption="Actual vs Predicted Exam Scores", width="stretch")

    # -----------------------------------------------------------------------
    # Tab 3: Exploratory Data Analysis Charts
    # -----------------------------------------------------------------------
    with tab_eda:
        st.subheader("Exploratory Data Analysis Visualizations")

        r1c1, r1c2 = st.columns(2)
        dist_path = OUTPUTS_DIR / "exam_score_distribution.png"
        corr_path = OUTPUTS_DIR / "correlation_heatmap.png"
        if dist_path.exists():
            with r1c1:
                st.image(str(dist_path), caption="Exam Score Distribution", width="stretch")
        if corr_path.exists():
            with r1c2:
                st.image(str(corr_path), caption="Correlation Heatmap", width="stretch")

        r2c1, r2c2 = st.columns(2)
        study_path = OUTPUTS_DIR / "study_hours_vs_exam_score.png"
        att_path = OUTPUTS_DIR / "attendance_vs_exam_score.png"
        if study_path.exists():
            with r2c1:
                st.image(str(study_path), caption="Hours Studied vs Exam Score", width="stretch")
        if att_path.exists():
            with r2c2:
                st.image(str(att_path), caption="Attendance vs Exam Score", width="stretch")

        box_path = OUTPUTS_DIR / "categorical_boxplots.png"
        if box_path.exists():
            st.image(str(box_path), caption="Exam Score by Key Categorical Features", width="stretch")


if __name__ == "__main__":
    main()
