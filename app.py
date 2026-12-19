
import streamlit as st
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="EduPredict AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = "models/model.pkl"
METRICS_PATH = "models/metrics.pkl"
DATA_PATH = "dataset/student-mat.csv"

FEATURES = [
    "studytime",
    "absences",
    "failures",
    "G1",
    "G2"
]

# ==================================================
# 2. LOAD MODEL, METRICS AND DATASET
# ==================================================

if not os.path.exists(MODEL_PATH):
    st.error("Model not found! Please run python train_model.py first.")
    st.stop()

model = joblib.load(MODEL_PATH)

metrics = None

if os.path.exists(METRICS_PATH):
    metrics = joblib.load(METRICS_PATH)

data = None

if os.path.exists(DATA_PATH):
    try:
        data = pd.read_csv(DATA_PATH, sep=";")

        required_columns = FEATURES + ["G3"]

        if not all(col in data.columns for col in required_columns):
            st.error("Dataset is missing required columns.")
            st.stop()

    except Exception as e:
        st.error(f"Dataset loading error: {e}")
        st.stop()

# ==================================================
# 3. SESSION STATE
# ==================================================

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "student_details" not in st.session_state:
    st.session_state.student_details = None

if "navigate_to_prediction" not in st.session_state:
    st.session_state.navigate_to_prediction = False

if "nav_page" not in st.session_state:
    st.session_state.nav_page = "🏠 Dashboard"

# Quick navigation fix
if st.session_state.navigate_to_prediction:
    st.session_state.nav_page = "🔮 Predict Performance"
    st.session_state.navigate_to_prediction = False

# ==================================================
# 4. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("🎓 EduPredict AI")
st.sidebar.caption("Student Performance Analytics")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "🏠 Dashboard",
        "🔮 Predict Performance",
        "📊 Analytics",
        "ℹ️ About Project"
    ],
    key="nav_page"
)

st.sidebar.divider()

theme = st.sidebar.radio(
    "🎨 Select Theme",
    ["Light", "Dark"]
)

# ==================================================
# 5. LIGHT AND DARK THEME
# ==================================================

if theme == "Dark":
    bg = "#0E1117"
    card = "#1E293B"
    text = "#F8FAFC"
    muted = "#CBD5E1"
    border = "#475569"
    input_bg = "#263449"
else:
    bg = "#F5F7FB"
    card = "#FFFFFF"
    text = "#172554"
    muted = "#64748B"
    border = "#D8E0EA"
    input_bg = "#FFFFFF"

# Theme-aware CSS: keeps text, labels, metrics and form controls readable
# in both Light and Dark modes.
st.markdown(
    f"""
    <style>
    /* Main application background and default text */
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {{
        background-color: {bg} !important;
        color: {text} !important;
    }}

    /* Main content text */
    [data-testid="stMarkdownContainer"],
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] span,
    .stText,
    .stCaption,
    label,
    .stRadio label,
    .stSelectbox label,
    .stSlider label,
    .stNumberInput label,
    [data-testid="stWidgetLabel"] p {{
        color: {text} !important;
    }}

    /* Headings */
    h1, h2, h3, h4, h5, h6,
    [data-testid="stHeader"] {{
        color: {text} !important;
    }}

    /* Sidebar */
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div {{
        background-color: {card} !important;
    }}
    [data-testid="stSidebar"] * {{
        color: {text} !important;
    }}

    /* Metric cards */
    [data-testid="stMetric"] {{
        background-color: {card} !important;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid {border} !important;
    }}
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p {{
        color: {muted} !important;
    }}
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] div {{
        color: {text} !important;
    }}
    [data-testid="stMetricDelta"] {{
        color: {muted} !important;
    }}

    /* Select boxes, number inputs and text inputs */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    div[data-baseweb="textarea"] > div {{
        background-color: {input_bg} !important;
        border-color: {border} !important;
    }}
    div[data-baseweb="select"] *,
    div[data-baseweb="input"] input,
    div[data-baseweb="textarea"] textarea {{
        color: {text} !important;
    }}

    /* Form container */
    div[data-testid="stForm"] {{
        background-color: {card} !important;
        border-radius: 12px;
        border: 1px solid {border} !important;
        padding: 15px;
    }}

    /* Buttons */
    div.stButton > button,
    div.stFormSubmitButton > button {{
        border-radius: 10px;
        font-weight: 600;
    }}

    /* Info, success, warning and error messages */
    [data-testid="stAlert"] {{
        border-radius: 10px;
    }}

    /* Dataframe/table text */
    [data-testid="stDataFrame"],
    [data-testid="stTable"] {{
        color: {text} !important;
    }}

    /* Page title and subtitle */
    .main-title {{
        font-size: 34px;
        font-weight: 800;
        color: {text} !important;
    }}
    .subtitle {{
        color: {muted} !important;
        font-size: 15px;
    }}

    /* Dividers */
    hr {{
        border-color: {border} !important;
    }}
    </style>
    """,
    unsafe_allow_html=True
)

# ==================================================
# 6. COMMON PAGE TITLE
# ==================================================

def page_title(title, subtitle):

    st.markdown(
        f'<p class="main-title">{title}</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<p class="subtitle">{subtitle}</p>',
        unsafe_allow_html=True
    )

# ==================================================
# 7. DASHBOARD PAGE
# ==================================================

if page == "🏠 Dashboard":

    page_title(
        "🎓 Student Performance Dashboard",
        "Monitor academic performance and predict student results using Machine Learning."
    )

    st.divider()

    st.subheader("📈 Dashboard Overview")

    if data is not None:

        total_students = len(data)

        avg_marks = data["G3"].mean()

        pass_rate = (
            (data["G3"] >= 10).mean() * 100
        )

        avg_absences = data["absences"].mean()

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "👨‍🎓 Total Students",
            total_students
        )

        c2.metric(
            "📚 Average Marks",
            f"{avg_marks:.2f}/20"
        )

        c3.metric(
            "✅ Pass Rate",
            f"{pass_rate:.1f}%"
        )

        c4.metric(
            "📅 Average Absences",
            f"{avg_absences:.1f}"
        )

        st.divider()

        # Model Performance Cards

        st.subheader("🤖 Machine Learning Model Performance")

        if metrics is not None:

            m1, m2, m3 = st.columns(3)

            m1.metric(
                "Best Model",
                metrics["model_name"]
            )

            m2.metric(
                "MAE",
                f"{metrics['mae']:.2f}"
            )

            m3.metric(
                "R² Score",
                f"{metrics['r2_score']:.2f}"
            )

        else:

            st.warning(
                "Model metrics not found. Run train_model.py again."
            )

        st.divider()

        # Dashboard Charts

        left, right = st.columns(2)

        with left:

            st.subheader("📊 Average Academic Marks")

            marks = pd.DataFrame({
                "Examination": [
                    "First Period",
                    "Second Period",
                    "Final"
                ],

                "Average Marks": [
                    data["G1"].mean(),
                    data["G2"].mean(),
                    data["G3"].mean()
                ]
            })

            st.bar_chart(
                marks.set_index("Examination")
            )

        with right:

            st.subheader("📖 Study Time Distribution")

            study_labels = {
                1: "Less than 2 hours",
                2: "2 to 5 hours",
                3: "5 to 10 hours",
                4: "More than 10 hours"
            }

            study_data = (
                data["studytime"]
                .map(study_labels)
                .value_counts()
            )

            st.bar_chart(study_data)

    else:

        st.warning("Dataset not found.")

    st.divider()

    st.subheader("🚀 Quick Actions")

    st.write(
        "Start predicting student academic performance."
    )

    if st.button(
        "🔮 Go to Prediction Page",
        use_container_width=True
    ):

        st.session_state.navigate_to_prediction = True
        st.rerun()

# ==================================================
# 8. PREDICTION PAGE
# ==================================================

elif page == "🔮 Predict Performance":

    page_title(
        "🔮 Student Performance Prediction",
        "Enter student details to predict final academic marks."
    )

    st.divider()

    st.subheader("📝 Enter Student Details")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            studytime = st.selectbox(
                "📚 Weekly Study Time",

                options=[1, 2, 3, 4],

                format_func=lambda x: {
                    1: "Less than 2 hours",
                    2: "2 to 5 hours",
                    3: "5 to 10 hours",
                    4: "More than 10 hours"
                }[x]
            )

            absences = st.number_input(
                "📅 Number of Absences",
                min_value=0,
                max_value=93,
                value=5
            )

            failures = st.selectbox(
                "❌ Previous Class Failures",
                [0, 1, 2, 3]
            )

        with col2:

            g1 = st.slider(
                "📘 First Period Marks (G1)",
                0, 20, 10
            )

            g2 = st.slider(
                "📗 Second Period Marks (G2)",
                0, 20, 12
            )

            st.info(
                "Enter marks between 0 and 20."
            )

        submit = st.form_submit_button(
            "🚀 Predict Student Performance",
            use_container_width=True,
            type="primary"
        )

    # Generate Prediction

    if submit:

        input_data = pd.DataFrame(
            [[studytime, absences, failures, g1, g2]],
            columns=FEATURES
        )

        prediction = model.predict(input_data)[0]

        prediction = max(
            0,
            min(20, prediction)
        )

        st.session_state.prediction = prediction

        st.session_state.student_details = {
            "Study Time": studytime,
            "Absences": absences,
            "Failures": failures,
            "G1": g1,
            "G2": g2
        }

    # Display Prediction

    if st.session_state.prediction is not None:

        prediction = st.session_state.prediction

        st.divider()

        st.subheader("🎯 Prediction Result")

        st.success(
            "Prediction Generated Successfully!"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Predicted Final Marks",
            f"{prediction:.2f}/20"
        )

        c2.metric(
            "Performance Percentage",
            f"{(prediction / 20) * 100:.1f}%"
        )

        if prediction >= 15:

            performance = "Excellent"

        elif prediction >= 10:

            performance = "Good / Passing"

        else:

            performance = "Needs Improvement"

        c3.metric(
            "Performance Level",
            performance
        )

        st.progress(prediction / 20)

        st.info(
            "This prediction is an estimate generated by your trained Machine Learning model."
        )

        st.subheader("📋 Student Input Summary")

        st.json(
            st.session_state.student_details
        )

        if st.button("🔄 Clear Prediction"):

            st.session_state.prediction = None
            st.session_state.student_details = None

            st.rerun()

# ==================================================
# 9. ANALYTICS PAGE
# ==================================================

elif page == "📊 Analytics":

    page_title(
        "📊 Academic Analytics",
        "Explore student academic performance using dataset visualizations."
    )

    st.divider()

    if data is not None:

        # Marks Comparison

        st.subheader("📈 Marks Comparison")

        marks_data = data[
            ["G1", "G2", "G3"]
        ].mean()

        st.bar_chart(marks_data)

        st.divider()

        col1, col2 = st.columns(2)

        # Absences Analysis

        with col1:

            st.subheader("📅 Absences Analysis")

            absence_analysis = (
                data.groupby("absences")["G3"]
                .mean()
                .reset_index()
            )

            st.line_chart(
                absence_analysis.set_index("absences")
            )

        # Study Time Analysis

        with col2:

            st.subheader("📚 Study Time vs Final Marks")

            study_analysis = (
                data.groupby("studytime")["G3"]
                .mean()
            )

            st.bar_chart(study_analysis)

        st.divider()

        # Actual vs Predicted Marks

        st.subheader("🎯 Actual vs Predicted Marks")

        X = data[FEATURES]
        y = data["G3"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        test_predictions = model.predict(X_test)

        comparison = pd.DataFrame({
            "Actual Marks": y_test.values,
            "Predicted Marks": test_predictions
        })

        st.scatter_chart(
            comparison,
            x="Actual Marks",
            y="Predicted Marks"
        )

        st.caption(
            "Points closer to the diagonal relationship indicate more accurate predictions."
        )

        st.divider()

        # Feature Importance

        st.subheader("⭐ Feature Importance")

        if hasattr(model, "feature_importances_"):

            importance = pd.DataFrame({
                "Feature": FEATURES,
                "Importance": model.feature_importances_
            })

            importance = importance.sort_values(
                by="Importance",
                ascending=False
            )

            st.bar_chart(
                importance.set_index("Feature")
            )

        elif hasattr(model, "coef_"):

            importance = pd.DataFrame({
                "Feature": FEATURES,
                "Importance": abs(model.coef_)
            })

            importance = importance.sort_values(
                by="Importance",
                ascending=False
            )

            st.bar_chart(
                importance.set_index("Feature")
            )

            st.caption(
                "Linear Regression uses absolute coefficient values as an importance indicator."
            )

        else:

            st.info(
                "Feature importance is not available for this model."
            )

        st.divider()

        # Dataset Preview

        st.subheader("📋 Dataset Preview")

        st.dataframe(
            data.head(10),
            use_container_width=True
        )

        st.caption(
            f"Total records: {len(data)} | Total columns: {len(data.columns)}"
        )

    else:

        st.error(
            "Dataset not available. Check dataset/student-mat.csv."
        )

# ==================================================
# 10. ABOUT PROJECT PAGE
# ==================================================

elif page == "ℹ️ About Project":

    page_title(
        "ℹ️ About EduPredict AI",
        "Learn about the Student Performance Prediction System."
    )

    st.divider()

    st.subheader("📌 Project Description")

    st.write(
        """
        EduPredict AI is a Machine Learning project that predicts
        student final academic marks based on study habits and
        previous academic performance.

        The system uses student information to estimate final marks
        and helps understand academic performance.
        """
    )

    st.divider()

    st.subheader("🛠️ Technologies Used")

    technologies = [
        "Python",
        "Pandas",
        "Scikit-learn",
        "Random Forest Regression",
        "Linear Regression",
        "Streamlit",
        "Joblib"
    ]

    col1, col2 = st.columns(2)

    for i, tech in enumerate(technologies):

        if i < 4:
            col1.write(f"✅ {tech}")
        else:
            col2.write(f"✅ {tech}")

    st.divider()

    st.subheader("🤖 Machine Learning Model")

    if metrics is not None:

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "Best Model",
            metrics["model_name"]
        )

        m2.metric(
            "Mean Absolute Error",
            f"{metrics['mae']:.2f}"
        )

        m3.metric(
            "R² Score",
            f"{metrics['r2_score']:.2f}"
        )

    else:

        st.warning(
            "Model metrics not available. Run train_model.py."
        )

    st.info(
        """
        The system predicts final student marks (G3) using
        five input features:

        1. Study Time
        2. Absences
        3. Previous Failures
        4. First Period Marks (G1)
        5. Second Period Marks (G2)
        """
    )

    st.divider()

    st.subheader("👩‍💻 Project Information")

    st.write("Project: Student Performance Prediction System")
    st.write("Category: Artificial Intelligence & Machine Learning")
    st.write("Interface: Streamlit")
    st.write("Prediction Type: Regression")

# ==================================================
# 11. SIDEBAR FOOTER
# ==================================================

st.sidebar.divider()

st.sidebar.caption("🎓 EduPredict AI")

st.sidebar.caption(
    "Developed using Python & Machine Learning"
)

st.sidebar.caption("Version 2.0")
