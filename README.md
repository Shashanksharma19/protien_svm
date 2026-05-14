# 🧬 Protein Structural Class Prediction using SVMs

A machine learning system for predicting the structural class of proteins using Support Vector Machines (SVM), Neural Networks, and Decision Trees. Built as part of B.Tech (AI & ML) at Malla Reddy University.

## 📌 Problem Statement
Predicting the structural class of proteins is crucial for understanding their functions in biological systems. Traditional experimental methods are time-consuming. This project uses ML to provide accurate and efficient predictions.

## 🏗️ Architecture
```
Data Collection → Preprocessing → Feature Selection → Model Training → Evaluation → Prediction
     ↓                ↓                  ↓                  ↓               ↓
PDB / CB513    Missing values,     Structural        SVM (Primary)    Accuracy,
Protein DB     Redundancy removal  features          Neural Network   Precision,
                                                     Decision Tree    Recall, AUC
```

## 📁 Project Structure
```
protein-svm/
├── app.py                  # Flask web application
├── requirements.txt
├── modules/
│   ├── preprocessing.py    # Data preprocessing pipeline
│   ├── models.py           # SVM, Neural Network, Decision Tree, K-Means
│   └── evaluation.py       # Metrics, confusion matrix, ROC curve
├── templates/
│   └── index.html          # Web UI dashboard
├── data/                   # Upload datasets here
├── models/                 # Saved trained models
└── reports/                # Generated charts and plots
```

## 🧠 ML Algorithms Used
- **SVM** — Primary algorithm; effective in high-dimensional spaces
- **Neural Network (MLP)** — Deep layered structure for complex pattern recognition
- **Decision Tree** — Interpretable model for categorical and numerical data
- **K-Means Clustering** — Groups proteins by structural similarity

## 📊 Evaluation Metrics
Accuracy · Precision · Recall · F1 Score · AUC-ROC · MAE · MSE · RMSE · Confusion Matrix

## 🗂️ Datasets
| Dataset | Source |
|---------|--------|
| PDB (Protein Data Bank) | https://www.rcsb.org |
| CB513 | Secondary structure benchmark dataset |
| Protein Food Dataset | Kaggle |

## 🚀 Setup & Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
python app.py
```
Visit: http://localhost:5000

1. Upload your protein CSV dataset
2. Enter the target column name
3. Click **Upload & Train** — all 3 models train automatically
4. View accuracy, confusion matrix, ROC curves
5. Use the **Predict** panel to classify new protein data

## 🛠️ Tech Stack
Python · scikit-learn · Flask · Pandas · NumPy · Matplotlib · Seaborn

## 👨‍💻 Author
Shashank Balrama Somayajula  
B.Tech — AI & ML, Malla Reddy University, Hyderabad
