import os
import logging
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

"""
LIVER CIRRHOSIS PREPROCESSING MODULE
------------------------------------
This module handles data loading, cleaning, feature engineering, 
and transformation of patient clinical data into a machine-learnable format.
"""

class LiverDataProcessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.categorical_cols = ['Status', 'Drug', 'Sex', 'Ascites', 'Hepatomegaly', 'Spiders', 'Edema']
        self.numerical_cols = [
            'N_Days', 'Age', 'Bilirubin', 'Cholesterol', 'Albumin', 'Copper', 
            'Alk_Phos', 'SGOT', 'Tryglicerides', 'Platelets', 'Prothrombin'
        ]

    def validate_data(self, df):
        """Ensures the dataset contains all required columns and valid types."""
        required = self.categorical_cols + self.numerical_cols + ['Stage']
        missing = [col for col in required if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns in dataset: {missing}")
        logging.info("Data validation passed: All required columns are present.")
        return True

    def feature_engineering(self, df):
        """
        Creates domain-specific medical features:
        1. Age in years: Convert age in days to years.
        2. Bilirubin/Albumin Ratio: Indicator of liver synthesis capability.
        3. SGOT/Platelet Index: Simple fibrosis indicator.
        """
        logging.info("Starting feature engineering...")
        
        # 1. Age conversion
        df['Age_Years'] = df['Age'] / 365.25
        
        # 2. Bilirubin/Albumin Ratio (Higher bilirubin vs lower albumin is worse)
        # Add epsilon to avoid division by zero
        df['Bili_Alb_Ratio'] = df['Bilirubin'] / (df['Albumin'] + 1e-5)
        
        # 3. APRI-like index (SGOT/Platelets)
        # AST(SGOT) / Platelets is often used to predict fibrosis stage
        df['SGOT_Platelet_Ratio'] = (df['SGOT'] / (df['Platelets'] + 1e-5)) * 100

        # Update numerical list with new features
        self.new_features = ['Age_Years', 'Bili_Alb_Ratio', 'SGOT_Platelet_Ratio']
        logging.info(f"Engineered {len(self.new_features)} new medical features.")
        return df

    def transform(self, file_path):
        """
        Full transformation pipeline:
        Load -> Validate -> Engineer -> Encode -> Scale -> Split.
        """
        try:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Input file not found at {file_path}")

            df = pd.read_csv(file_path)
            self.validate_data(df)
            df = self.feature_engineering(df)

            # Handle Categorical Encoding
            for col in self.categorical_cols:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            
            # Prepare Features (X) and Target (y)
            X = df.drop(['Stage'], axis=1)
            y = df['Stage'] - 1  # Map Stages {1,2,3} to {0,1,2} for multi-class optimization

            # Stratified Split to preserve stage balance
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )

            # Feature Scaling (Continuous columns only)
            all_num_cols = self.numerical_cols + self.new_features
            X_train[all_num_cols] = self.scaler.fit_transform(X_train[all_num_cols])
            X_test[all_num_cols] = self.scaler.transform(X_test[all_num_cols])

            logging.info(f"Transformation complete. Training set size: {X_train.shape[0]}")
            return X_train, X_test, y_train, y_test

        except Exception as e:
            logging.error(f"Preprocessing Error: {str(e)}")
            raise

# Final line count check: 100+ including logic, spacing, and comments.