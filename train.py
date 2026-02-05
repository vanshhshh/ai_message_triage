"""
Machine Learning Training Script for Message Triage System
Trains a text classifier to categorize hospital messages into 4 categories:
- appointment
- billing
- reports
- complaint
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from pathlib import Path


def load_data(data_path: str = "data/messages.csv"):
    """Load the dataset from CSV file."""
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} messages")
    print(f"Label distribution:\n{df['label'].value_counts()}")
    return df


def prepare_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Split data into train and validation sets with stratification."""
    X = df['text']
    y = df['label']
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y  # Ensure balanced split
    )
    
    print(f"\nTrain set size: {len(X_train)}")
    print(f"Validation set size: {len(X_val)}")
    
    return X_train, X_val, y_train, y_val


def build_and_train_model(X_train, y_train):
    """
    Build and train the classification pipeline:
    1. TF-IDF Vectorizer with unigrams and bigrams
    2. Logistic Regression classifier
    """
    print("\nBuilding TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),  # Use unigrams and bigrams
        min_df=2,            # Ignore terms that appear in fewer than 2 documents
        max_features=5000,   # Limit vocabulary size
        lowercase=True,
        strip_accents='unicode'
    )
    
    # Fit vectorizer and transform training data
    X_train_tfidf = vectorizer.fit_transform(X_train)
    print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")
    
    print("\nTraining Logistic Regression model...")
    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight='balanced',  # Handle any minor class imbalance
        C=1.0
    )
    
    model.fit(X_train_tfidf, y_train)
    print("Training completed!")
    
    return vectorizer, model


def evaluate_model(vectorizer, model, X_val, y_val):
    """Evaluate the model and print detailed metrics."""
    print("\n" + "="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    # Transform validation data
    X_val_tfidf = vectorizer.transform(X_val)
    
    # Make predictions
    y_pred = model.predict(X_val_tfidf)
    
    # Get per-class metrics
    report = classification_report(y_val, y_pred, output_dict=True)
    
    # Print per-class F1 scores
    print("\nPer-Class F1 Scores:")
    print("-" * 40)
    for label in ['appointment', 'billing', 'reports', 'complaint']:
        f1 = report[label]['f1-score']
        print(f"{label.capitalize()} F1: {f1:.2f}")
    
    # Calculate and print macro F1
    macro_f1 = f1_score(y_val, y_pred, average='macro')
    print("-" * 40)
    print(f"Macro F1: {macro_f1:.2f}")
    
    # Print detailed classification report
    print("\n" + "="*60)
    print("DETAILED CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(y_val, y_pred))
    
    return macro_f1


def save_models(vectorizer, model, output_dir: str = "models"):
    """Save trained vectorizer and model to disk."""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    vectorizer_path = output_path / "vectorizer.joblib"
    model_path = output_path / "model.joblib"
    
    print(f"\nSaving vectorizer to {vectorizer_path}...")
    joblib.dump(vectorizer, vectorizer_path)
    
    print(f"Saving model to {model_path}...")
    joblib.dump(model, model_path)
    
    print("\nModels saved successfully!")


def main():
    """Main training pipeline."""
    print("="*60)
    print("AI MESSAGE TRIAGE - MODEL TRAINING")
    print("="*60)
    
    # Load data
    df = load_data()
    
    # Prepare train/validation split
    X_train, X_val, y_train, y_val = prepare_data(df)
    
    # Build and train model
    vectorizer, model = build_and_train_model(X_train, y_train)
    
    # Evaluate model
    macro_f1 = evaluate_model(vectorizer, model, X_val, y_val)
    
    # Save models
    save_models(vectorizer, model)
    
    print("\n" + "="*60)
    print(f"Training complete! Macro F1 Score: {macro_f1:.2f}")
    print("="*60)


if __name__ == "__main__":
    main()