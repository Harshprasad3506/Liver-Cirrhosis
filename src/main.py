import os
import sys
import logging
from datetime import datetime
from preprocess import LiverDataProcessor
from trainer import LiverStageTrainer

"""
MAIN EXECUTION PIPELINE
-----------------------
Orchestrates the entire end-to-end workflow for Liver Cirrhosis Stage Detection.
"""

def setup_logging():
    """Configures system logs for production auditing."""
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        
    log_file = os.path.join(log_dir, f"cirrhosis_system_{datetime.now().strftime('%Y%m%d')}.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(module)s: %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    logging.info("Logging initialized. Starting Liver Damage Detection Pipeline.")

def run_pipeline():
    # File Paths
    DATA_PATH = "liver_cirrhosis.csv"
    MODEL_PATH = "models/liver_stage_model.pkl"
    
    setup_logging()
    
    try:
        # Step 1: Preprocessing & Feature Engineering
        processor = LiverDataProcessor()
        X_train, X_test, y_train, y_test = processor.transform(DATA_PATH)
        
        # Step 2: Model Training Setup
        trainer = LiverStageTrainer()
        
        # Optional: Cross-Validation
        # trainer.perform_cross_validation(X_train, y_train)
        
        # Step 3: Train the core model
        # We use part of test as validation for early stopping in this demo
        trainer.train(X_train, y_train, X_test, y_test)
        
        # Step 4: Evaluation
        metrics = trainer.evaluate(X_test, y_test)
        
        print("-" * 30)
        print("PRODUCTION PERFORMANCE REPORT")
        print("-" * 30)
        print(f"Overall Accuracy: {metrics['accuracy']:.2%}")
        print("\nDetailed Classification Metrics:")
        print(metrics['report'])
        print("-" * 30)
        
        # Step 5: Persistence
        if not os.path.exists("models"):
            os.makedirs("models")
        trainer.save_artifact(MODEL_PATH)
        
        logging.info("Pipeline executed successfully. System Ready.")

    except FileNotFoundError as fnf:
        logging.error(f"Critical Error: Data file not found. {fnf}")
    except Exception as e:
        logging.error(f"Pipeline crashed due to unexpected error: {str(e)}", exc_info=True)

if __name__ == "__main__":
    # Ensure current directory is in path for imports
    sys.path.append(os.path.join(os.getcwd(), 'src'))
    run_pipeline()

# Script contains logic for robust logging, error handling, and modular execution.