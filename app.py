
import streamlit as st
import numpy as np
import pandas as pd
import json
import joblib
import hashlib

from PIL import Image
from pathlib import Path


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="PneumoVision AI",
    page_icon="🫁",
    layout="wide"
)


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
SAMPLE_DIR = BASE_DIR / "chest_xray" / "demo_review"


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.block-container {
    padding-top: 5rem;
    max-width: 1400px;
}

[data-testid="stMetric"] {
    background-color: #142337;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #334155;
}

.stButton > button {
    background-color: #0D9488;
    color: white;
    border-radius: 10px;
    font-weight: 600;
}


/* PREMIUM DASHBOARD */

[data-testid="stMetric"] {
    background: linear-gradient(
        145deg, #182B40, #101C2D
    );
    border: 1px solid #294359;
    border-radius: 16px;
    padding: 22px;
    box-shadow: 0 6px 22px rgba(0,0,0,0.18);
}

[data-testid="stMetricValue"] {
    color: #2DD4BF;
    font-weight: 700;
}

[data-testid="stPlotlyChart"] {
    border: 1px solid #294359;
    border-radius: 14px;
    overflow: hidden;
}

h1 {
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2, h3 {
    font-weight: 600 !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD METADATA
# ==========================================

metadata_path = MODELS_DIR / "metadata.json"

if not metadata_path.exists():
    st.error("Model metadata not found.")
    st.stop()

with open(metadata_path, encoding="utf-8") as file:
    metadata = json.load(file)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model(model_path, model_type):

    if model_type == "Deep Learning":

        import tensorflow as tf

        return tf.keras.models.load_model(
            model_path,
            compile=False
        )

    return joblib.load(model_path)


model_path = MODELS_DIR / metadata["model_file"]

model_available = model_path.is_file()




# ==========================================
# PREPROCESS IMAGE
# ==========================================

def preprocess_image(image):

    image_size = metadata["image_size"]

    image = image.convert("L")

    image = image.resize(
        (image_size, image_size)
    )

    image = np.array(
        image,
        dtype=np.float32
    ) / 255.0

    if metadata["model_type"] == "Deep Learning":

        return image.reshape(
            1, image_size, image_size, 1
        )

    return image.reshape(1, -1)


# ==========================================
# CLASSIFICATION FUNCTION
# ==========================================

def predict_image(image):

    processed = preprocess_image(image)

    if metadata["model_type"] == "Deep Learning":

        score = float(
            model.predict(
                processed,
                verbose=0
            )[0, 0]
        )

        prediction = int(score >= 0.5)

        score_type = "Pneumonia class score"

    else:

        prediction = int(
            model.predict(processed)[0]
        )

        if hasattr(model, "predict_proba"):

            score = float(
                model.predict_proba(processed)[0, 1]
            )

            score_type = "Pneumonia class score"

        else:

            score = float(
                model.decision_function(processed)[0]
            )

            score_type = "SVM decision score"

    return prediction, score, score_type


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🫁 PneumoVision AI")

    st.caption(
        "Healthcare AI Research Project"
    )

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Image Classification",
            "Model Performance",
            "About Project"
        ]
    )

    st.divider()

    st.write("Selected Model")
    st.info(metadata["model_name"])

    st.caption(
        "Educational research only. "
        "Not for medical diagnosis."
    )


# ==========================================
# DASHBOARD PAGE
# ==========================================



if page == "Dashboard":

    import plotly.graph_objects as go

    metrics = metadata["test_metrics"]

    st.caption("COMPUTER VISION & DEEP LEARNING")

    st.title("PneumoVision AI")

    st.markdown(
        "### Chest X-ray Classification Research"
    )

    st.caption(
        "Machine Learning | Deep Learning | Explainable AI"
    )

    # KPI CARDS

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Dataset Images", "5,856")

    c2.metric("Model Architectures", "05")

    c3.metric(
        "Test Accuracy",
        f"{metrics['Accuracy']:.2%}"
    )

    c4.metric(
        "Selected Model",
        "CNN" if metadata["model_name"] == "Custom CNN"
        else metadata["model_name"]
    )

    st.divider()

    left, right = st.columns(2)

    # DATASET DONUT CHART

    with left:

        st.subheader("Dataset Distribution")

        donut = go.Figure(
            go.Pie(
                labels=["NORMAL", "PNEUMONIA"],
                values=[1583, 4273],
                hole=0.72,
                sort=False,
                textinfo="percent",
                marker=dict(
                    colors=["#64748B", "#14B8A6"]
                )
            )
        )

        donut.add_annotation(
            text="<b>5,856</b><br>Images",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=23, color="#F1F5F9")
        )

        donut.update_layout(
            template="plotly_dark",
            paper_bgcolor="#142337",
            plot_bgcolor="#142337",
            height=340,
            margin=dict(l=20, r=20, t=25, b=25),
            legend=dict(
                orientation="h",
                x=0.5,
                xanchor="center",
                y=-0.10
            )
        )

        st.plotly_chart(
            donut,
            width="stretch",
            theme=None,
            config={"displayModeBar": False},
            key="dataset_donut"
        )

        st.caption(
            "Original dataset before cleaning and splitting."
        )

    # ACCURACY GAUGE

    with right:

        st.subheader("Test Performance")

        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=metrics["Accuracy"] * 100,

                number={
                    "suffix": "%",
                    "valueformat": ".2f",
                    "font": {
                        "size": 44,
                        "color": "#F1F5F9"
                    }
                },

                gauge={
                    "axis": {
                        "range": [0, 100]
                    },
                    "bar": {
                        "color": "#14B8A6"
                    },
                    "bgcolor": "#24364A",
                    "borderwidth": 0
                }
            )
        )

        gauge.update_layout(
            template="plotly_dark",
            paper_bgcolor="#142337",
            height=340,
            margin=dict(l=35, r=35, t=50, b=35)
        )

        st.plotly_chart(
            gauge,
            width="stretch",
            theme=None,
            config={"displayModeBar": False},
            key="accuracy_gauge"
        )

        st.caption(
            "Reported test accuracy on the project dataset."
        )

    st.divider()

    # PERFORMANCE METRICS

    st.subheader("Model Performance Analytics")

    metric_names = list(metrics.keys())
    metric_values = list(metrics.values())

    performance = go.Figure(
        go.Bar(
            x=metric_values,
            y=metric_names,
            orientation="h",
            marker=dict(
                color=metric_values,
                colorscale=[
                    [0, "#334155"],
                    [1, "#14B8A6"]
                ],
                cmin=0,
                cmax=1
            ),
            text=[
                f"{v:.2%}"
                for v in metric_values
            ],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:.2%}<extra></extra>"
        )
    )

    performance.update_layout(
        template="plotly_dark",
        paper_bgcolor="#142337",
        plot_bgcolor="#142337",
        height=430,
        margin=dict(l=25, r=55, t=30, b=30),
        font=dict(color="#F1F5F9")
    )

    performance.update_xaxes(
        range=[0, 1.12],
        tickvals=[0, 0.25, 0.50, 0.75, 1],
        tickformat=".0%",
        fixedrange=True,
        gridcolor="#293D50"
    )

    performance.update_yaxes(
        autorange="reversed",
        fixedrange=True
    )

    st.plotly_chart(
        performance,
        width="stretch",
        theme=None,
        config={
            "displayModeBar": False,
            "scrollZoom": False
        },
        key="performance_chart"
    )

    st.divider()

    # RESEARCH PIPELINE

    st.subheader("End-to-End Research Pipeline")

    st.markdown(
        "**Data Collection → Preprocessing → "
        "Model Training → Evaluation → Application**"
    )

    st.info(
        "Educational research only. "
        "These results do not establish clinical reliability."
    )


elif page == "Image Classification":

    st.title("Chest X-ray Classification")

    if not model_available:
        st.info(
            "Live classification is currently unavailable."
        )
        st.stop()

    st.warning(
        "Use public project dataset samples only. "
        "Do not upload personal medical images."
    )

    extensions = {".jpg", ".jpeg", ".png"}

    samples = sorted([
        p for p in SAMPLE_DIR.rglob("*")
        if p.is_file()
        and p.suffix.lower() in extensions
        and p.parent.name in ["NORMAL", "PNEUMONIA"]
    ])

    if not samples:
        st.error("Public sample images not found.")
        st.stop()

    import os

    local_mode = os.getenv("PNEUMO_LOCAL_MODE") == "1"

    options = ["Select Dataset Sample"]

    if local_mode:
        options.append("Upload Dataset Sample")

    source = st.radio(
        "Image source",
        options
    )

    image = None
    actual_label = None

    if source == "Select Dataset Sample":

        selected = st.selectbox(
            "Select a sample",
            samples,
            format_func=lambda p: p.name
        )

        with Image.open(selected) as file:
            image = file.convert("RGB")

        actual_label = selected.parent.name

    else:

        uploaded = st.file_uploader(
            "Upload a sample from chest_xray/demo_review",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded is not None:

            uploaded_hash = hashlib.sha256(
                uploaded.getvalue()
            ).hexdigest()

            matched = next(
                (
                    p for p in samples
                    if hashlib.sha256(
                        p.read_bytes()
                    ).hexdigest() == uploaded_hash
                ),
                None
            )

            if matched is None:

                st.error(
                    "Only known public demo samples "
                    "from this dataset are accepted."
                )

            else:

                with Image.open(matched) as file:
                    image = file.convert("RGB")

                actual_label = matched.parent.name


    if image is not None:

        st.divider()

        left, right = st.columns(2)

        with left:

            st.subheader("Original X-ray")

            st.image(image, width="stretch")

            st.caption(
                f"Dataset Label: {actual_label}"
            )

        with right:

            st.subheader("AI Classification")

            run_analysis = st.button(
                "Run AI Analysis",
                type="primary",
                width="stretch"
            )

            if run_analysis:

                with st.spinner("Loading AI model..."):

                    model = load_model(
                        str(model_path),
                        metadata["model_type"]
                    )

                prediction, score, score_type = (
                    predict_image(image)
                )

                predicted_label = metadata[
                    "class_labels"
                ][str(prediction)]

                st.metric(
                    "Predicted Dataset Class",
                    predicted_label
                )

                if score_type == "SVM decision score":

                    st.metric(
                        "Decision Score",
                        f"{score:.4f}"
                    )

                else:

                    st.metric(
                        "Pneumonia Class Score",
                        f"{score:.2%}"
                    )

                    st.caption(
                        f"Normal Score: {1-score:.2%}"
                    )

                    st.progress(
                        float(np.clip(1-score, 0, 1))
                    )

                    st.caption(
                        f"Pneumonia Score: {score:.2%}"
                    )

                    st.progress(
                        float(np.clip(score, 0, 1))
                    )

                if predicted_label == actual_label:

                    st.success(
                        "Correct dataset classification"
                    )

                else:

                    st.warning(
                        "Incorrect dataset classification"
                    )

        if run_analysis:

            st.divider()

            st.header("Explainable AI Analytics")

            cam_col, info_col = st.columns(2)

            with cam_col:

                st.subheader("Grad-CAM Visualization")

                if metadata["model_name"] == "Custom CNN":

                    from gradcam_utils import create_overlay
                    import matplotlib.pyplot as plt

                    try:

                        figure = create_overlay(
                            model,
                            preprocess_image(image),
                            prediction
                        )

                        if figure is not None:

                            st.pyplot(figure)
                            plt.close(figure)

                        else:

                            st.info(
                                "No positive activation map available."
                            )

                    except Exception as error:

                        st.warning("Grad-CAM could not be generated.")
                        st.caption(str(error))

                else:

                    st.info(
                        "Grad-CAM is available for Custom CNN."
                    )

            with info_col:

                st.subheader("Prediction Analysis")

                st.write(
                    "Selected Model:",
                    metadata["model_name"]
                )

                st.write(
                    "Actual Label:",
                    actual_label
                )

                st.write(
                    "Predicted Label:",
                    predicted_label
                )

                st.write("Input Resolution: 64 x 64")

                st.write(
                    "Decision Threshold:",
                    metadata["decision_threshold"]
                )

                st.markdown("#### Heatmap Interpretation")

                st.markdown(
                    "- Red: High relative activation\n"
                    "- Yellow: Higher relative activation\n"
                    "- Blue: Low relative activation"
                )

                st.info(
                    "The heatmap represents model activation, "
                    "not the location of a medical condition."
                )

            st.caption(
                "Model scores are not calibrated "
                "clinical probabilities."
            )



elif page == "Model Performance":

    import plotly.graph_objects as go

    st.caption("MODEL BENCHMARKING & EVALUATION")
    st.title("AI Model Performance")

    st.caption(
        "Machine Learning | Deep Learning | Model Analytics"
    )

    metrics = metadata["test_metrics"]

    # KPI CARDS

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Selected Model",
        "CNN" if metadata["model_name"] == "Custom CNN"
        else metadata["model_name"]
    )

    c2.metric("Models Evaluated", "05")

    c3.metric(
        "Test ROC-AUC",
        f"{metrics['ROC-AUC']:.2%}"
    )

    c4.metric(
        "Balanced Test Accuracy",
        f"{metrics['Balanced Accuracy']:.2%}"
    )

    st.divider()

    comparison_path = (
        OUTPUTS_DIR / "model_comparison.csv"
    )

    if comparison_path.exists():

        comparison = pd.read_csv(comparison_path)

        metric_columns = [
            "Validation Accuracy",
            "Precision",
            "Recall",
            "F1-score",
            "Balanced Accuracy",
            "ROC-AUC"
        ]

        comparison = comparison.sort_values(
            "Balanced Accuracy",
            ascending=False
        ).reset_index(drop=True)

        comparison.insert(
            0, "Rank",
            range(1, len(comparison) + 1)
        )

        # MODEL RANKING

        st.subheader("Model Ranking")

        st.dataframe(
            comparison.style.format(
                "{:.2%}",
                subset=metric_columns
            ),
            width="stretch",
            hide_index=True
        )

        st.caption(
            "Ranking based on validation balanced accuracy."
        )

        st.divider()

        # INTERACTIVE COMPARISON CHART

        st.subheader("Interactive Model Comparison")

        selected_metric = st.selectbox(
            "Select Evaluation Metric",
            metric_columns,
            index=4
        )

        chart_data = comparison.sort_values(
            selected_metric,
            ascending=True
        )

        fig = go.Figure(
            go.Bar(
                x=chart_data[selected_metric],
                y=chart_data["Model"],
                orientation="h",
                marker_color=[
                    "#14B8A6"
                    if name == metadata["model_name"]
                    else "#64748B"
                    for name in chart_data["Model"]
                ],
                text=[
                    f"{v:.2%}"
                    for v in chart_data[selected_metric]
                ],
                textposition="outside",
                cliponaxis=False
            )
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#142337",
            plot_bgcolor="#142337",
            height=400,
            margin=dict(l=30, r=60, t=30, b=30)
        )

        fig.update_xaxes(
            range=[0, 1.12],
            tickformat=".0%",
            fixedrange=True
        )

        fig.update_yaxes(fixedrange=True)

        st.plotly_chart(
            fig,
            width="stretch",
            theme=None,
            config={"displayModeBar": False}
        )

        st.divider()

        # PERFORMANCE HEATMAP

        st.subheader("Model Performance Heatmap")

        values = comparison[
            metric_columns
        ].to_numpy()

        labels = [
            [f"{value:.2%}" for value in row]
            for row in values
        ]

        heatmap = go.Figure(
            go.Heatmap(
                z=values,
                x=metric_columns,
                y=comparison["Model"],
                text=labels,
                texttemplate="%{text}",
                colorscale=[
                    [0, "#172337"],
                    [0.5, "#256D85"],
                    [1, "#14B8A6"]
                ],
                zmin=0,
                zmax=1,
                colorbar=dict(tickformat=".0%")
            )
        )

        heatmap.update_layout(
            template="plotly_dark",
            paper_bgcolor="#142337",
            plot_bgcolor="#142337",
            height=420,
            margin=dict(l=30, r=30, t=30, b=80)
        )

        heatmap.update_yaxes(
            autorange="reversed",
            fixedrange=True
        )

        heatmap.update_xaxes(
            tickangle=-25,
            fixedrange=True
        )

        st.plotly_chart(
            heatmap,
            width="stretch",
            theme=None,
            config={"displayModeBar": False}
        )

    else:
        st.warning("Model comparison file not found.")

    st.divider()

    # FINAL TEST RESULTS

    st.subheader("Final Test Performance")

    for metric, value in metrics.items():

        st.write(f"**{metric}: {value:.2%}**")

        st.progress(
            float(np.clip(value, 0, 1))
        )

    st.divider()

    # MODEL STRENGTHS AND LIMITATIONS

    left, right = st.columns(2)

    with left:

        st.subheader("Model Strengths")

        st.write(
            f"Recall: {metrics['Recall']:.2%}"
        )

        st.write(
            f"ROC-AUC: {metrics['ROC-AUC']:.2%}"
        )

        st.caption(
            "These metrics describe performance "
            "on the project test dataset."
        )

    with right:

        st.subheader("Model Limitations")

        st.write(
            f"Specificity: {metrics['Specificity']:.2%}"
        )

        if metrics["Specificity"] < 0.5:

            st.warning(
                "The model incorrectly classifies "
                "many NORMAL-labelled test images."
            )

        st.caption(
            "No external clinical validation."
        )

    st.info(
        "Educational research only. "
        "Not for medical diagnosis."
    )




else:

    st.caption("END-TO-END DATA SCIENCE PROJECT")

    st.title("About PneumoVision AI")

    st.subheader(
        "Computer Vision & Explainable AI Research"
    )

    st.write(
        "PneumoVision AI is an educational research "
        "project exploring chest X-ray classification "
        "using Machine Learning, Deep Learning "
        "and Explainable Artificial Intelligence."
    )

    st.divider()

    # PROJECT OVERVIEW

    st.header("Project Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Original Dataset", "5,856")
    c2.metric("AI Architectures", "5")
    c3.metric("Target Classes", "2")

    st.divider()

    # TECHNOLOGY STACK

    st.header("Technology Stack")

    technologies = [
        ("Python", "Core Programming"),
        ("Pandas & NumPy", "Data Engineering"),
        ("Scikit-learn", "Machine Learning"),
        ("TensorFlow & Keras", "Deep Learning"),
        ("Matplotlib & Plotly", "Data Visualization"),
        ("Streamlit", "Web Application")
    ]

    for i in range(0, len(technologies), 3):

        columns = st.columns(3)

        for col, item in zip(
            columns, technologies[i:i+3]
        ):

            with col:

                with st.container(border=True):

                    st.subheader(item[0])
                    st.caption(item[1])

    st.divider()

    # PROJECT ARCHITECTURE

    st.header("System Architecture")

    pipeline = [

        (
            "01 | Dataset Collection",
            "Public chest X-ray image dataset."
        ),

        (
            "02 | Data Engineering",
            "EDA, grayscale conversion, resizing, "
            "normalization and duplicate auditing."
        ),

        (
            "03 | Model Development",
            "Logistic Regression, Random Forest, "
            "SVM, Custom CNN and MobileNetV2."
        ),

        (
            "04 | Model Evaluation",
            "Accuracy, Precision, Recall, "
            "Specificity, F1-score and ROC-AUC."
        ),

        (
            "05 | Explainable AI",
            "Grad-CAM activation visualization "
            "for the Custom CNN model."
        ),

        (
            "06 | Application Development",
            "Interactive Streamlit dashboard "
            "with dataset sample classification."
        )
    ]

    for title, description in pipeline:

        with st.container(border=True):

            st.subheader(title)
            st.write(description)

    st.divider()

    # RESEARCH FINDINGS

    st.header("Research Findings")

    metrics = metadata["test_metrics"]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Test Accuracy",
        f"{metrics['Accuracy']:.2%}"
    )

    c2.metric(
        "Test ROC-AUC",
        f"{metrics['ROC-AUC']:.2%}"
    )

    c3.metric(
        "Test Specificity",
        f"{metrics['Specificity']:.2%}"
    )

    st.write(
        "The selected model demonstrates strong "
        "recall but limited specificity on the "
        "project test dataset."
    )

    st.divider()

    # FUTURE IMPROVEMENTS

    left, right = st.columns(2)

    with left:

        st.subheader("Research Limitations")

        st.markdown("""
- Low-resolution model inputs
- Limited verified patient identifiers
- Validation and test performance gap
- Potential dataset-specific bias
- No external clinical validation
        """)

    with right:

        st.subheader("Future Improvements")

        st.markdown("""
- Higher-resolution image experiments
- Verified patient-level data separation
- Validation-based threshold optimization
- Investigation of dataset bias
- Independent external evaluation
        """)

    st.divider()

    st.header("Dataset Source")

    st.markdown(
        "[Chest X-Ray Images (Pneumonia) - Kaggle]"
        "(https://www.kaggle.com/datasets/"
        "paultimothymooney/chest-xray-pneumonia)"
    )

    st.warning(
        "This application is for educational "
        "research only. It must not be used "
        "for medical diagnosis or treatment decisions."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "PneumoVision AI | Data Science & Deep Learning "
    "| Educational Research Project"
)
