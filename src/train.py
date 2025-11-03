import pandas as pd
import numpy as np
import json
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
import joblib
import os


def load_data():
    """Load the Iris dataset"""
    print("Loading data...")
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name="target")

    # Save raw data
    os.makedirs("data", exist_ok=True)
    X.to_csv("data/features.csv", index=False)
    y.to_csv("data/targets.csv", index=False)

    print(f"Data loaded: {X.shape[0]} samples, {X.shape[1]} features")
    return X, y


def preprocess_data(X, y):
    """Preprocess the data: split and scale"""
    print("\nPreprocessing data...")

    # Split data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save scaler
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")

    return X_train_scaled, X_test_scaled, y_train, y_test


def train_model(X_train, y_train):
    """Train a Random Forest classifier"""
    print("\nTraining model...")

    model = RandomForestClassifier(
        n_estimators=100, max_depth=5, random_state=42, n_jobs=-1
    )

    model.fit(X_train, y_train)

    # Save model
    joblib.dump(model, "models/classifier.pkl")
    print("Model trained and saved")

    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate the model and generate metrics"""
    print("\nEvaluating model...")

    # Make predictions
    y_pred = model.predict(X_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted")
    recall = recall_score(y_test, y_pred, average="weighted")
    f1 = f1_score(y_test, y_pred, average="weighted")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    # Classification report
    class_report = classification_report(y_test, y_pred, output_dict=True)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": cm.tolist(),
        "classification_report": class_report,
    }


def save_metrics(metrics):
    """Save metrics to JSON file"""
    print("\nSaving metrics...")

    os.makedirs("metrics", exist_ok=True)
    with open("metrics/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("Metrics saved to metrics/metrics.json")


def generate_report(metrics):
    """Generate a markdown report"""
    print("\nGenerating report...")

    report = []
    report.append("# 🎯 Model Performance Report\n")
    report.append("## 📊 Overall Metrics\n")
    report.append(f"- **Accuracy**: {metrics['accuracy']:.4f}")
    report.append(f"- **Precision**: {metrics['precision']:.4f}")
    report.append(f"- **Recall**: {metrics['recall']:.4f}")
    report.append(f"- **F1-Score**: {metrics['f1_score']:.4f}\n")

    report.append("## 🔢 Confusion Matrix\n")
    report.append("| | Predicted 0 | Predicted 1 | Predicted 2 |")
    report.append("|---------|-------------|-------------|-------------|")
    cm = np.array(metrics["confusion_matrix"])
    for i, row in enumerate(cm):
        report.append(f"| **Actual {i}** | {row[0]} | {row[1]} | {row[2]} |")
    report.append("")

    report.append("## 📈 Per-Class Metrics\n")
    report.append("| Class | Precision | Recall | F1-Score | Support |")
    report.append("|-------|-----------|--------|----------|---------|")

    class_report = metrics["classification_report"]
    for class_name in ["0", "1", "2"]:
        if class_name in class_report:
            cls = class_report[class_name]
            report.append(
                f"| {class_name} | {cls['precision']:.4f} | "
                f"{cls['recall']:.4f} | {cls['f1-score']:.4f} | "
                f"{int(cls['support'])} |"
            )

    # Add summary rows
    if "macro avg" in class_report:
        macro = class_report["macro avg"]
        report.append(
            f"| **Macro Avg** | {macro['precision']:.4f} | "
            f"{macro['recall']:.4f} | {macro['f1-score']:.4f} | "
            f"{int(macro['support'])} |"
        )

    if "weighted avg" in class_report:
        weighted = class_report["weighted avg"]
        report.append(
            f"| **Weighted Avg** | {weighted['precision']:.4f} | "
            f"{weighted['recall']:.4f} | {weighted['f1-score']:.4f} | "
            f"{int(weighted['support'])} |"
        )

    report_content = "\n".join(report)

    with open("report.md", "w") as f:
        f.write(report_content)

    print("Report saved to report.md")


def main():
    """Main pipeline execution"""
    print("=" * 50)
    print("Starting ML Classification Pipeline")
    print("=" * 50)

    # Step 1: Load data
    X, y = load_data()

    # Step 2: Preprocess data
    X_train, X_test, y_train, y_test = preprocess_data(X, y)

    # Step 3: Train model
    model = train_model(X_train, y_train)

    # Step 4: Evaluate model
    metrics = evaluate_model(model, X_test, y_test)

    # Step 5: Save metrics
    save_metrics(metrics)

    # Step 6: Generate report
    generate_report(metrics)

    print("\n" + "=" * 50)
    print("Pipeline completed successfully! ✅")
    print("=" * 50)


if __name__ == "__main__":
    main()
