# 🤖 ML Classification Pipeline with CML

A complete machine learning classification pipeline integrated with Continuous Machine Learning (CML) for automated model training, evaluation, and reporting on every push.

## 📋 Overview

This project implements a full classification pipeline that:
- ✅ Loads and preprocesses data (Iris dataset)
- ✅ Splits data into training and testing sets
- ✅ Scales features using StandardScaler
- ✅ Trains a Random Forest classifier
- ✅ Generates comprehensive metrics
- ✅ Creates automated reports via GitHub Actions

## 🏗️ Project Structure

```
simple-cml/
├── .github/
│   └── workflows/
│       └── cml.yml          # GitHub Actions workflow
├── data/                    # Generated data files
│   ├── features.csv
│   └── targets.csv
├── model/                   # Saved models
│   ├── classifier.pkl
│   └── scaler.pkl
├── src/
│   └── train.py            # Main training script
├── metrics.json            # Generated metrics
├── report.md               # Generated report
├── requirements.txt        # Python dependencies
└── README.md
```

## 🚀 Getting Started

### Prerequisites

- Python 3.11+
- pip

### Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd simple-cml
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Local Execution

Run the training pipeline locally:
```bash
python src/train.py
```

This will:
1. Load the Iris dataset
2. Preprocess and split the data
3. Train a Random Forest classifier
4. Generate `metrics.json` with performance metrics
5. Create `report.md` with a formatted report
6. Save models to the `model/` directory

## 📊 Pipeline Steps

### 1. Data Loading
- Uses the Iris dataset (150 samples, 4 features, 3 classes)
- Saves raw data to CSV files

### 2. Preprocessing
- Train/test split (80/20)
- Stratified sampling to maintain class distribution
- Feature scaling using StandardScaler

### 3. Model Training
- Random Forest Classifier
- 100 estimators, max depth 5
- Saved to `model/classifier.pkl`

### 4. Evaluation
Generates the following metrics:
- **Accuracy**: Overall classification accuracy
- **Precision**: Weighted average precision
- **Recall**: Weighted average recall
- **F1-Score**: Weighted average F1-score
- **Confusion Matrix**: Detailed prediction matrix
- **Per-Class Metrics**: Individual class performance

### 5. Metrics Export
All metrics are saved to `metrics.json` in JSON format for easy parsing and visualization.

### 6. Report Generation
Creates a formatted Markdown report (`report.md`) with:
- Overall performance metrics
- Confusion matrix visualization
- Per-class detailed metrics

## 🔄 CI/CD with CML

### GitHub Actions Workflow

The `.github/workflows/cml.yml` workflow automatically:

1. **Triggers** on every push to the repository
2. **Sets up** Python 3.11 environment
3. **Installs** project dependencies
4. **Runs** the training pipeline (`src/train.py`)
5. **Generates** a CML report combining metrics and results
6. **Comments** the report on the pull request/commit

### CML Integration

The workflow uses CML to:
- Parse `metrics.json` for performance metrics
- Include the generated `report.md` content
- Post results as a GitHub comment automatically

### Viewing Results

After each push:
1. Go to the "Actions" tab in your repository
2. Click on the latest workflow run
3. View the automated comment on your commit/PR with model metrics

## 📈 Metrics Output

Example `metrics.json`:
```json
{
  "accuracy": 0.9667,
  "precision": 0.9722,
  "recall": 0.9667,
  "f1_score": 0.9667,
  "confusion_matrix": [[10, 0, 0], [0, 9, 1], [0, 0, 10]],
  "classification_report": {...}
}
```

## 🛠️ Customization

### Using Your Own Dataset

Modify the `load_data()` function in `src/train.py`:
```python
def load_data():
    # Replace with your data loading logic
    X = pd.read_csv('your_features.csv')
    y = pd.read_csv('your_targets.csv')
    return X, y
```

### Changing the Model

Modify the `train_model()` function:
```python
from sklearn.svm import SVC

def train_model(X_train, y_train):
    model = SVC(kernel='rbf', C=1.0)
    model.fit(X_train, y_train)
    return model
```

## 📦 Dependencies

- `pandas>=2.0.0` - Data manipulation
- `numpy>=1.24.0` - Numerical operations
- `scikit-learn>=1.3.0` - ML algorithms and metrics
- `joblib>=1.3.0` - Model serialization

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Push and create a pull request
5. View automated CML reports on your PR

## 📝 License

This project is open source and available for educational purposes.

## 🔗 Resources

- [CML Documentation](https://cml.dev/)
- [GitHub Actions](https://docs.github.com/en/actions)
- [scikit-learn](https://scikit-learn.org/)

---

*Built with ❤️ using CML and GitHub Actions*
