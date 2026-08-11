# AI-Based-RF-Signal-Quality-Multi-Fault-Detection

An AI-driven RF signal diagnostics system that analyzes complex I/Q
(In-phase and Quadrature) samples to identify abnormal signal conditions
and provide engineering recommendations.

The project combines digital signal processing, machine learning,
deep learning, and an interactive Streamlit dashboard for RF signal
analysis.

---

## Project Overview

RF systems can experience different signal impairments such as:

- Noise
- Interference
- Distortion
- Signal attenuation
- Frequency-related abnormalities
- Abnormal amplitude behavior

Traditional RF troubleshooting often requires manual analysis of
time-domain and frequency-domain measurements.

This project explores an AI-based approach where raw I/Q signal samples
are processed and analyzed automatically.

The system extracts signal characteristics from I/Q data and uses
machine learning models to classify the signal condition.

---

## Key Features

### 1. I/Q Signal Visualization

The system displays the:

- In-phase (I) component
- Quadrature (Q) component
- Signal amplitude
- Time-domain behavior

### 2. Frequency-Domain Analysis

FFT-based frequency analysis is performed to identify abnormal
frequency-domain characteristics.

### 3. Machine Learning Diagnosis

Machine learning models are trained to identify RF signal conditions.

Models explored include:

- Random Forest
- MLP Classifier
- CNN

### 4. AI-Based Diagnosis

The application provides:

- Predicted signal condition
- Model confidence
- Signal characteristics
- Engineering recommendation

### 5. Interactive Dashboard

A Streamlit-based interface allows users to analyze RF I/Q samples
through a web-based dashboard.

---

## System Architecture

```text
             RF / SDR Signal
                   |
                   v
              I/Q Samples
                   |
                   v
          Data Preprocessing
                   |
                   v
       Feature Extraction / FFT
                   |
          +--------+--------+
          |                 |
          v                 v
   Time Domain         Frequency Domain
      Analysis              Analysis
          |                 |
          +--------+--------+
                   |
                   v
             ML / CNN Model
                   |
                   v
          Signal Diagnosis
                   |
          +--------+--------+
          |                 |
          v                 v
     Fault Class        Confidence
          |                 |
          +--------+--------+
                   |
                   v
          Engineering Recommendation
                   |
                   v
          Streamlit Dashboard
