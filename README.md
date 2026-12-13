# Hybrid Quantum-Classical Deepfake Video Detection Using Adaptive Variational Quantum Circuits

A hybrid classical–quantum machine learning framework for analysing video content and classifying it as REAL or DEEPFAKE using classical computer vision, deep feature extraction, dimensionality reduction, and cascaded Variational Quantum Circuits.

---

## 1. Project Overview

Deepfake technology uses artificial intelligence and deep learning techniques to manipulate or generate realistic-looking visual content. As manipulated videos become increasingly convincing, automated methods for analysing and identifying potentially fake content are important for digital media verification.

This project implements a hybrid quantum-classical deepfake video analysis pipeline. It combines classical computer vision and deep learning with simulator-based quantum machine learning to investigate how Variational Quantum Circuits can be incorporated into a video classification workflow.

The system processes an uploaded video, detects faces, extracts deep visual features, reduces their dimensionality, and passes the resulting representation through a cascaded quantum classification architecture.

An adaptive routing mechanism manages the staged quantum inference process. The final prediction is presented through an interactive Streamlit dashboard.

**Important:** The project uses quantum circuit simulation. It does not execute on physical quantum hardware and does not claim a demonstrated quantum advantage over classical methods.

---

## 2. Project Objectives

- Develop an end-to-end video-based deepfake analysis pipeline.
- Detect facial regions from video frames using YuNet.
- Extract visual representations using a pretrained ResNet18 feature extractor.
- Apply PCA-based dimensionality reduction to obtain compact feature representations.
- Integrate multiple Variational Quantum Circuits into a hybrid classification architecture.
- Implement adaptive routing for staged quantum inference.
- Generate REAL or DEEPFAKE predictions from uploaded videos.
- Provide an interactive dashboard for inference, decision tracing, experimental evidence, and reproducibility auditing.

---

## 3. System Architecture

The project follows a sequential hybrid quantum-classical architecture.

```text
                  INPUT VIDEO
                       |
                       v
              VIDEO FRAME EXTRACTION
                       |
                       v
                FACE DETECTION
                  (YuNet)
                       |
                       v
               FACE REGION CROPPING
                       |
                       v
            DEEP FEATURE EXTRACTION
                  (ResNet18)
                       |
                       v
             DIMENSIONALITY REDUCTION
                    (PCA-16)
                       |
                       v
              QUANTUM CLASSIFICATION
                       |
                       v
                 QVC CASCADE
                       |
             +---------+---------+
             |         |         |
             v         v         v
           QVC4      QVC3      QVC2
             |         |         |
             +---------+---------+
                       |
                       v
                      QVC1
                       |
                       v
                ADAPTIVE ROUTER
                       |
                       v
              FINAL PROBABILITY
                       |
                       v
               CLASSIFICATION
                       |
                +------+------+
                |             |
                v             v
               REAL        DEEPFAKE
                       |
                       v
               STREAMLIT DASHBOARD
```

*Note: The diagram represents the project's overall processing stages. The actual routing and circuit-execution sequence should be understood from the implemented inference code and decision trace.*

---

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| PyTorch | Deep learning inference |
| Torchvision | ResNet18 model and preprocessing |
| PennyLane | Quantum circuit simulation |
| OpenCV | Video processing and frame handling |
| YuNet | Face detection |
| ResNet18 | Deep visual feature extraction |
| PCA | Feature dimensionality reduction |
| Scikit-learn | Supporting machine learning operations |
| NumPy | Numerical computation |
| Pandas | Experimental data handling |
| Matplotlib | Result visualisation |
| Streamlit | Interactive analysis dashboard |

---

## 5. Methodology

### 5.1 Video Input and Frame Processing

The system accepts an uploaded video file through the Streamlit dashboard.

The video is processed using OpenCV, which provides the functionality required to read video frames and prepare them for subsequent analysis.

### 5.2 Face Detection Using YuNet

YuNet is used to detect faces within the extracted video frames.

The detected facial regions are cropped and prepared for feature extraction. This allows the pipeline to focus on facial visual information rather than processing the entire frame as a single input.

### 5.3 Deep Feature Extraction Using ResNet18

ResNet18 is used as the classical deep learning feature extractor.

The face crops are passed through the configured ResNet18 feature extraction pipeline to obtain numerical representations of the detected faces.

These representations encode visual characteristics that can subsequently be used by the classification stages.

### 5.4 Dimensionality Reduction Using PCA

The extracted feature representations are reduced using a previously fitted PCA transformation.

The project uses a 16-dimensional PCA representation (PCA-16).

Dimensionality reduction provides a compact feature vector for the downstream quantum processing stages.

### 5.5 Variational Quantum Circuits

The quantum machine learning component is implemented using PennyLane.

The architecture contains four cascaded Variational Quantum Circuit classifiers, identified in the project artifacts as:

- QVC4
- QVC3
- QVC2
- QVC1

Variational Quantum Circuits are parameterised quantum circuits whose trainable parameters are adjusted during model optimisation.

In a typical variational circuit, classical input features are encoded into quantum states. Parameterised quantum operations transform these states, and measurements produce numerical outputs that can be used by a classical classification pipeline.

The trained quantum circuit parameters are used during inference.

The project uses quantum simulation rather than physical quantum processors.

### 5.6 Adaptive Routing

An adaptive routing mechanism is incorporated after the cascaded quantum classification stages.

Its purpose is to support staged inference and resource-aware decision-making.

The project configuration records an adaptive exit threshold of 0.55.

The router and its learned parameters are loaded from the saved project artifacts. Its actual routing decisions should be interpreted using the implemented routing logic and dashboard decision trace.

### 5.7 Final Classification

The final classification is based on the probability produced by the implemented inference pipeline.

The configured final classification threshold is 0.50.

The dashboard displays the resulting prediction as either:

- REAL
- DEEPFAKE

The output is a model prediction, not a guaranteed forensic determination of authenticity.

---

## 6. Interactive Streamlit Dashboard

The project includes an interactive dashboard with five major sections.

### 6.1 Live Video Analysis

Allows users to upload a video and execute the implemented inference pipeline.

The prediction is generated from the uploaded video rather than being substituted with a previously stored prediction.

### 6.2 Quantum Decision Trace

Provides visibility into the quantum classification and adaptive routing stages.

It is intended to help understand how the system progresses through the implemented quantum inference pipeline.

### 6.3 Resource–Performance Analysis

Presents the available resource and performance evaluation information from the project experiments.

### 6.4 Experimental Evidence

Provides access to the available experimental comparisons and saved project evaluation results.

### 6.5 Reproducibility Audit

Displays the available artifact and reproducibility checks used to verify the project configuration and saved model components.

---

## 7. Model Artifacts

The implementation uses the following saved project components:

| Artifact | Purpose |
|---|---|
| B4 QVC checkpoint | Saved quantum classifier parameters |
| Adaptive router checkpoint | Saved adaptive routing model |
| YuNet ONNX model | Face detection |
| PCA-16 checkpoint | Feature dimensionality reduction |
| Architecture configuration | Model configuration |
| Project results | Saved experimental results |
| Experimental comparison | Model comparison data |
| Resource tradeoff | Resource-performance evaluation |
| Adaptive routing evaluation | Routing evaluation |
| Real video validation | Real-video validation results |

The original project uses Google Drive to store these artifacts.

Large checkpoints and datasets should be managed separately rather than committed directly to GitHub.

---

## 8. Experimental Considerations and Limitations

- Quantum execution is simulator-based; physical quantum hardware execution has not been demonstrated.
- The project does not establish a quantum advantage over an equivalent classical model.
- Classification results depend on the training data, model parameters, preprocessing and evaluation conditions.
- Performance on videos outside the evaluated data distribution requires further validation.
- Face detection and feature extraction quality can influence downstream classification.
- The system's prediction should not be treated as definitive proof that a video is authentic or manipulated.
- Model evaluation claims should be based on the saved experimental results and documented test methodology.

---

## 9. Future Scope

Potential extensions include:

- Evaluating the framework on larger and more diverse deepfake datasets.
- Comparing the quantum architecture against appropriately matched classical baselines.
- Investigating additional quantum circuit architectures and feature encoding strategies.
- Evaluating inference latency and resource consumption across different hardware configurations.
- Exploring execution on available quantum hardware.
- Improving robustness against previously unseen manipulation techniques.
- Extending the dashboard with additional explainability and confidence-calibration analysis.

---

## 10. Acknowledgements

This project was developed as an academic exploration of hybrid quantum-classical machine learning, computer vision, and deepfake video analysis.

---

## 11. Disclaimer

This repository presents an academic research implementation. Predictions are model-generated classifications and should not be interpreted as conclusive forensic evidence.

The quantum components are executed using simulation. No claim of quantum advantage or physical quantum hardware execution is made.

---

