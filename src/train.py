import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline

from .config import Config
from .data_io import load_data
from .preprocess import get_preprocessor
from .evaluate import calculate_metrics, save_leaderboard, plot_accuracy_comparison
from .utils import set_seed, setup_logger

logger = setup_logger(__name__)

def get_models():
    """Returns a dictionary of models to train."""
    return {
        "DecisionTree": DecisionTreeClassifier(random_state=Config.RANDOM_SEED),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=Config.RANDOM_SEED),
        "KNeighbors": KNeighborsClassifier(),
        "RandomForest": RandomForestClassifier(random_state=Config.RANDOM_SEED, n_estimators=100),
        "SVC": SVC(probability=True, random_state=Config.RANDOM_SEED)
    }

def train_all_ratios():
    """
    Trains all models across all train/test ratios.
    Saves metrics and selects the best model.
    """
    Config.setup_dirs()
    set_seed()
    
    logger.info("Loading dataset...")
    df = load_data()
    
    # Separate features and target
    X = df.drop(columns=[Config.target_col] + Config.DROP_COLS, errors='ignore')
    y = df[Config.target_col]
    
    logger.info(f"Dataset shape: {X.shape}, Target distribution: {y.value_counts().to_dict()}")
    
    all_results = []
    
    for train_ratio in Config.TRAIN_RATIOS:
        logger.info(f"\n{'='*60}")
        logger.info(f"Training with ratio {train_ratio:.0%} train / {(1-train_ratio):.0%} test")
        logger.info(f"{'='*60}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            train_size=train_ratio, 
            random_state=Config.RANDOM_SEED, 
            stratify=y
        )
        
        logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
        
        # Get preprocessor
        preprocessor = get_preprocessor()
        
        # Train each model
        models = get_models()
        for model_name, clf in models.items():
            logger.info(f"  Training {model_name}...")
            
            # Create pipeline
            pipeline = Pipeline([
                ('preprocessor', preprocessor),
                ('classifier', clf)
            ])
            
            # Fit
            pipeline.fit(X_train, y_train)
            
            # Predict
            y_pred = pipeline.predict(X_test)
            
            # Get probabilities for ROC-AUC
            try:
                y_prob = pipeline.predict_proba(X_test)[:, 1]
            except AttributeError:
                y_prob = None
            
            # Calculate metrics
            metrics = calculate_metrics(y_test, y_pred, y_prob)
            
            # Log results
            logger.info(f"    Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}, ROC-AUC: {metrics.get('roc_auc', 'N/A')}")
            
            # Store results
            result = {
                'model': model_name,
                'train_ratio': train_ratio,
                **metrics
            }
            all_results.append(result)
    
    # Save all metrics
    logger.info("\nSaving results...")
    results_df = save_leaderboard(all_results)
    
    # Save as JSON too
    with open(Config.REPORTS_DIR / "metrics_by_ratio.json", 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Plot accuracy comparison
    logger.info("Generating plots...")
    plot_accuracy_comparison(results_df)
    
    # Select best model
    logger.info("\n" + "="*60)
    logger.info("Selecting best model...")
    logger.info("="*60)
    
    # Primary: ROC-AUC, Secondary: F1, Tertiary: Accuracy
    # Filter out rows with no ROC-AUC
    valid_results = [r for r in all_results if r.get('roc_auc') is not None]
    
    if valid_results:
        best = max(valid_results, key=lambda x: (x['roc_auc'], x['f1'], x['accuracy']))
    else:
        best = max(all_results, key=lambda x: (x['f1'], x['accuracy']))
    
    logger.info(f"Best model: {best['model']} at ratio {best['train_ratio']:.0%}")
    logger.info(f"  ROC-AUC: {best.get('roc_auc', 'N/A')}, F1: {best['f1']:.4f}, Accuracy: {best['accuracy']:.4f}")
    
    # Retrain best model on best ratio
    logger.info("\nRetraining best model for export...")
    train_ratio = best['train_ratio']
    model_name = best['model']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        train_size=train_ratio, 
        random_state=Config.RANDOM_SEED, 
        stratify=y
    )
    
    preprocessor = get_preprocessor()
    clf = get_models()[model_name]
    
    best_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', clf)
    ])
    
    best_pipeline.fit(X_train, y_train)
    
    # Save the best model
    model_path = Config.MODELS_DIR / Config.MODEL_ARTIFACT_NAME
    joblib.dump(best_pipeline, model_path)
    logger.info(f"Best model saved to {model_path}")
    
    # Save metadata
    metadata = {
        "model_name": model_name,
        "train_ratio": train_ratio,
        "metrics": best,
        "feature_columns": list(X.columns),
        "version": "1.0"
    }
    
    metadata_path = Config.MODELS_DIR / "model_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Metadata saved to {metadata_path}")
    
    logger.info("\nTraining complete!")
    return results_df

if __name__ == "__main__":
    train_all_ratios()
