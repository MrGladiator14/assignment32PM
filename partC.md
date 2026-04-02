# Part C: Interview Questions

## Q1: Random Forest Tree Count Tradeoffs

**Question:** A Random Forest with 1000 trees has the same accuracy as one with 100 trees. Should you use 1000 trees anyway?

**Answer:** No, you should not use 1000 trees when 100 trees achieve the same accuracy. The tradeoffs are:

- **Compute Cost:** 1000 trees requires 10x more training time and memory usage during training
- **Prediction Latency:** 1000 trees increases prediction time proportionally, which impacts real-time applications
- **Marginal Improvement:** Zero accuracy gain means no benefit to offset the increased costs
- **Production Deployment:** Larger models increase infrastructure costs, memory footprint, and deployment complexity

**Recommendation:** Use the 100-tree model for better efficiency and lower operational costs while maintaining the same performance.

## Q2: Model Comparison Function

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.metrics import make_scorer, accuracy_score, f1_score
import time

def compare_models(X, y, models_dict):
    """
    Compare multiple models using 5-fold cross-validation.
    
    Args:
        X: Feature matrix
        y: Target vector
        models_dict: Dictionary of {model_name: model_object}
    
    Returns:
        DataFrame with performance metrics for each model
    """
    results = []
    scorers = {
        'accuracy': make_scorer(accuracy_score),
        'f1': make_scorer(f1_score, average='weighted')
    }
    
    for name, model in models_dict.items():
        # Measure training time
        start_time = time.time()
        
        # Cross-validation scores
        accuracy_scores = cross_val_score(model, X, y, cv=5, scoring=scorers['accuracy'])
        f1_scores = cross_val_score(model, X, y, cv=5, scoring=scorers['f1'])
        
        training_time = time.time() - start_time
        
        results.append({
            'Model': name,
            'Accuracy_Mean': accuracy_scores.mean(),
            'Accuracy_Std': accuracy_scores.std(),
            'F1_Mean': f1_scores.mean(),
            'F1_Std': f1_scores.std(),
            'Training_Time': training_time
        })
    
    return pd.DataFrame(results)
```

## Q3: Feature Importance Inconsistency

**Question:** Why do feature_importances_ differ completely between two identical Random Forest models?

**Answer:** The inconsistency occurs due to Random Forest's inherent randomness:

1. **Bootstrap Sampling:** Each tree trains on different random subsets of data (with replacement)
2. **Feature Randomness:** At each split, only a random subset of features is considered
3. **No Random Seed:** Without setting `random_state`, the algorithm uses different random seeds each time

**Solutions:**
- Set `random_state` parameter for reproducible results
- Use `RandomForestClassifier(n_estimators=10, random_state=42)`
- Alternatively, set global random seed with `np.random.seed(42)`

**Note:** Some variation is normal with small n_estimators (like 10). Increase trees (100+) for more stable importance rankings.
