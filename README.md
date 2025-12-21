# Web-Based Federated Learning System for Diabetes Prediction

## 📌 Project Overview
This project implements a **privacy-preserving diabetes prediction system** using **Federated Learning (FL)**.  
Multiple hospitals (clients) train local machine learning models on their own patient data without sharing raw data.  
The locally trained models are then aggregated using the **Federated Averaging (FedAvg)** algorithm to produce a global model.

The final global model is deployed through a **web-based application** that allows real-time diabetes prediction and visual comparison of model performance.

---

## 🎯 Key Objectives
- Predict diabetes using machine learning
- Preserve patient data privacy using Federated Learning
- Analyze **IID vs Non-IID** data distribution effects
- Compare **local hospital models vs global federated model**
- Provide a **web-based interface** for prediction and visualization

---

## 🧠 System Architecture
- **Local Clients (Hospitals):**
  - Train neural network models independently
  - Use private patient datasets
- **Federated Server:**
  - Aggregates model weights using FedAvg
- **Global Model:**
  - Learns from all hospitals
  - Provides stable and generalized predictions
- **Web Application:**
  - Flask-based backend
  - HTML/CSS frontend
  - Chart-based visualizations

---

## 🛠️ Technology Stack
- **Programming Language:** Python
- **Machine Learning:** TensorFlow, Keras
- **Data Processing:** Pandas, NumPy, Scikit-learn
- **Federated Learning:** Custom FedAvg implementation
- **Web Framework:** Flask
- **Visualization:** Chart.js
- **Frontend:** HTML, CSS

---

## 📂 Project Structure
