# PneumoVision AI

### End-to-End Computer Vision and Explainable AI Research

PneumoVision AI is an educational data science project
that explores chest X-ray image classification using
Machine Learning, Deep Learning, Transfer Learning,
and Explainable AI.

## Live Application

[Launch PneumoVision AI](https://pneumovision-research.streamlit.app)

- Interactive research dashboard
- CNN classification on 16 fixed dataset samples
- Grad-CAM visualization
- Model performance analytics

Personal medical image uploads are disabled.

Educational research only. Not for medical diagnosis.

## Project Highlights

- 5,856 original chest X-ray images
- Five machine learning and deep learning models
- Binary image classification
- Model performance benchmarking
- Grad-CAM activation visualization
- Interactive Streamlit application
- Lazy model loading and caching

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- TensorFlow and Keras
- Matplotlib and Seaborn
- Plotly
- Streamlit
- Jupyter Notebook

## Models Evaluated

1. Logistic Regression
2. Random Forest
3. Support Vector Machine
4. Custom CNN
5. MobileNetV2

## Project Architecture

```mermaid
graph TD
    A[Dataset Collection] --> B[Exploratory Data Analysis]
    B --> C[Image Preprocessing]
    C --> D[Data Leakage Auditing]
    D --> E[Model Training]
    E --> F[Model Evaluation]
    F --> G[Model Serialization]
    G --> H[Streamlit Application]
    H --> I[Grad-CAM Visualization]
```

## Selected Model

**Custom CNN**

### Reported Test Performance

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 77.40% |
| Precision | 73.80% |
| Recall | 98.97% |
| Specificity | 41.45% |
| F1-score | 84.56% |
| Balanced Accuracy | 70.21% |
| ROC-AUC | 93.56% |

## Research Findings

The selected model achieved high recall and ROC-AUC
on the project test dataset, but demonstrated limited
specificity and a substantial validation-to-test
performance gap.

These findings highlight the importance of evaluating
model generalization beyond validation accuracy.

## Application Features

- Interactive research dashboard
- Dataset distribution visualization
- Model performance analytics
- Public dataset sample classification
- Normal and pneumonia class scores
- Grad-CAM activation maps
- Model ranking and comparison heatmap
- Research methodology and limitations

## Dataset

Chest X-Ray Images (Pneumonia):

https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

The original dataset is not included in the repository.

Review the dataset terms before redistribution.

## Local Installation

Install the dependencies:

```bash
pip install -r requirements.txt
```

Place the authorized dataset and trained model in
their required project directories.

Run the application:

```bash
python -m streamlit run app.py
```

The application requires the saved model and metadata.
The trained CNN and 16 demonstration samples are included.

## Research Limitations

- Low-resolution 64 x 64 model inputs
- Limited verified patient identifiers
- Potential dataset-specific bias
- Validation-to-test generalization gap
- Limited specificity
- No independent clinical validation
- Uncalibrated model class scores

## Future Improvements

- Higher-resolution image experiments
- Verified patient-level dataset separation
- Validation-based threshold optimization
- Dataset bias investigation
- Independent external evaluation

## Research Notebook

[View the complete research notebook](PneumoVision_AI_Portfolio_Final_Review.ipynb)

The notebook documents exploratory data analysis,
image preprocessing, model benchmarking, leakage
investigation, group-based splitting, retraining,
evaluation and Grad-CAM visualization.

Notebook format and Python syntax have been validated.
Same-machine end-to-end execution verified: 109/109 code cells completed without errors, and 7/7 reported test metrics matched within 1e-8.

[View the reproducibility report](REPRODUCIBILITY_REPORT.md)

Independent external replication remains pending.

## Model Benchmarking

| Model | Validation Balanced Accuracy |
|---|---:|
| Custom CNN | 97.85% |
| SVM | 95.66% |
| MobileNetV2 | 94.71% |
| Logistic Regression | 94.61% |
| Random Forest | 92.33% |

[Full model comparison](outputs/model_comparison.csv)

[Final test results](outputs/final_test_results.csv)

The selected CNN achieved 77.40% test accuracy,
with a validation-to-test accuracy gap of approximately
20.5 percentage points.

## Repository Structure

```text
PneumoVision-AI/
|-- app.py
|-- gradcam_utils.py
|-- PneumoVision_AI_Portfolio_Final_Review.ipynb
|-- models/
|-- outputs/
|-- chest_xray/demo_review/
|-- .streamlit/
|-- requirements.txt
|-- DATASET_ATTRIBUTION.md
|-- README.md
```

Dataset attribution:
[Original dataset and attribution](DATASET_ATTRIBUTION.md)

## Disclaimer

This project is intended for educational research only.

It is not a medical diagnostic tool and must not be
used for diagnosis or treatment decisions.

Grad-CAM visualizations represent relative model
activation, not the location of a medical condition.

