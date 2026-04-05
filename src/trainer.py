import logging
import joblib
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score

"""
LIVER CIRRHOSIS TRAINING MODULE
---------------------------------
Handles model instantiation, cross-validation, training, 
and performance evaluation using Gradient Boosting.
"""

class LiverStageTrainer:
    def __init__(self, model_name="XGBoost_V1"):
        self.model_name = model_name
        # Production-optimized parameters for clinical tabular data
        self.model = XGBClassifier(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=6,
            min_child_weight=2,
            subsample=0.8,
            colsample_bytree=0.8,
            objective='multi:softmax',
            num_class=3,
            eval_metric='mlogloss',
            random_state=42,
            n_jobs=-1,
            early_stopping_rounds=10
        )
        self.is_trained = False

    def perform_cross_validation(self, X, y):
        """Validates model stability across 5 folds."""
        logging.info("Starting 5-Fold Stratified Cross-Validation...")
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(self.model, X, y, cv=skf, scoring='accuracy')
        
        logging.info(f"Cross-Val Accuracy: {np.mean(scores):.4f} (+/- {np.std(scores):.4f})")
        return scores

    def train(self, X_train, y_train, X_val, y_val):
        """Trains the model with early stopping to prevent overfitting."""
        try:
            logging.info(f"Initializing training for {self.model_name}...")
            
            # Fit model
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
            
            self.is_trained = True
            logging.info("Model training completed successfully.")
            
        except Exception as e:
            logging.error(f"Training Exception: {str(e)}")
            raise

    def evaluate(self, X_test, y_test):
        """Generates a detailed clinical diagnostic report."""
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation.")

        preds = self.model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        
        report = classification_report(
            y_test, preds, 
            target_names=['Stage 1 (Early)', 'Stage 2 (Middle)', 'Stage 3 (Advanced)']
        )
        
        cm = confusion_matrix(y_test, preds)
        
        logging.info(f"Evaluation finished. Accuracy: {acc:.4f}")
        return {
            "accuracy": acc,
            "report": report,
            "confusion_matrix": cm
        }

    def save_artifact(self, output_path):
        """Saves the trained model to disk for deployment."""
        if not self.is_trained:
            logging.warning("Attempting to save an untrained model.")
        
        joblib.dump(self.model, output_path)
        logging.info(f"Model artifact saved to: {output_path}")

# End of trainer logic.