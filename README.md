# 🧠 CogniScan — AI Fake News & Cognitive Bias Detector

> 🚀 An advanced AI system that detects **fake news** and identifies **cognitive biases** behind misinformation using **Explainable AI (XAI)** and **Ensemble NLP models**.

---

## 📌 Overview

**CogniScan** is a research-driven project designed to tackle the growing problem of misinformation in digital media.

Unlike traditional fake news detectors, CogniScan not only classifies content as **FAKE or REAL** but also explains:

* 🔍 *Why it is fake*
* 🧠 *Which cognitive bias is being exploited*
* ⚙️ *What linguistic patterns triggered the decision*

---

## 🎯 Problem Statement

* 📈 Fake news spreads **6x faster than real news** (MIT Study)
* 🧠 Humans are vulnerable to **cognitive biases**
* ❌ Existing systems lack **transparency & explainability**

---

## 💡 Key Features

### 🔹 1. Fake News Detection

* Rule-Based + Machine Learning Hybrid
* Multi-layer analysis for high accuracy

### 🔹 2. Cognitive Bias Classification

Detects psychological manipulation like:

* Fear Bias
* Conspiracy Bias
* Authority Bias
* Bandwagon Effect
* Confirmation Bias
* Framing Bias
* Denial Bias

### 🔹 3. Explainable AI (XAI)

* Provides **evidence-based reasoning**
* Shows **which rules were triggered**
* Transparent decision-making

### 🔹 4. Ensemble Machine Learning Model

* Logistic Regression
* Naive Bayes
* Random Forest
* TF-IDF + Custom Feature Engineering

### 🔹 5. Feature Engineering

* Lexical Features
* Syntactic Features
* Semantic Patterns
* Clickbait Detection
* Credibility Signals

---

## 🏗️ System Architecture

```
Input Text
   ↓
Feature Extraction
   ↓
Rule-Based Engine
   ↓
ML Ensemble Model
   ↓
Bias Detection
   ↓
Final Verdict + Explanation
```

---

## 📂 Project Structure

```
CogniScan-AI-Fake-News-Detector/
│
├── cogniscan_project.py     # Main application
├── README.md                # Project documentation

```

---

## ⚙️ Installation

```bash
# Clone the repository
git clone https://github.com/your-username/CogniScan-AI-Fake-News-Detector.git

```

---

## ▶️ Usage

### 🔹 Run Interactive Mode

```bash
python cogniscan_project.py
```

### 🔹 Run Automated Demo

```bash
python cogniscan_project.py --demo
```

### 🔹 Run Evaluation

```bash
python cogniscan_project.py --eval
```

---

## 📊 Sample Output

```
🔴 FAKE NEWS DETECTED
Confidence: 92%

Bias Detected: APPEAL_TO_FEAR

Evidence:
- Excessive capitalization detected
- High exclamation density
- Clickbait language present

Recommendation:
Do NOT share without verification
```

---

## 🧪 Research Contribution

This project is based on the research paper:

> **"Multi-Modal Fake News Detection with Cognitive Bias Classification using Ensemble NLP and Explainability Techniques"**

### 🔬 Novel Contributions:

* Fake news detection + bias classification combined
* Explainable AI for transparency
* Hybrid rule-based + ML architecture
* Cognitive psychology integration (Kahneman framework)

---

## 📈 Performance Metrics

* Accuracy: ~85–95% (dataset dependent)
* Bias Detection Accuracy: High for labeled categories
* Explainability: 100% transparent decisions

---

## 🛠️ Technologies Used

* Python
* Scikit-learn
* NLTK
* NumPy
* NLP Techniques
* Machine Learning

---

## 🚀 Future Improvements

* Deep Learning (BERT / Transformers)
* Real-time API integration
* Web Interface (Flask / React)
* Social Media Monitoring
* Multilingual Support

---

## 👨‍💻 Author

**Yash Jain**
---

## 📜 License

This project is licensed under the MIT License.

---

## 🌟 Support

If you like this project:

⭐ Star the repository
🍴 Fork it
📢 Share it

---


> 💬 *"Understanding misinformation is the first step to defeating it."*
