import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, classification_report, 
                           confusion_matrix)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

def create_insurance_data(n_samples=3000):
    claim_amount = np.random.lognormal(8, 1.5, n_samples)
    claim_amount = np.clip(claim_amount, 100, 100000)
    
    age = np.random.normal(45, 15, n_samples)
    age = np.clip(age, 18, 80).astype(int)
    
    previous_claims = np.random.poisson(2, n_samples)
    previous_claims = np.clip(previous_claims, 0, 10)
    
    claim_type = np.random.choice(['Collision', 'Theft', 'Vandalism', 'Fire', 'Water'], 
                                 n_samples, p=[0.4, 0.2, 0.15, 0.15, 0.1])
    
    days_since_policy_start = np.random.exponential(365, n_samples)
    days_since_policy_start = np.clip(days_since_policy_start, 1, 3650).astype(int)
    
    witness_present = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
    
    police_report = np.random.choice([0, 1], n_samples, p=[0.6, 0.4])
    
    claim_hour = np.random.normal(14, 6, n_samples)
    claim_hour = np.clip(claim_hour, 0, 23).astype(int)
    
    fraud_prob = (
        (claim_amount > 20000) * 0.3 +
        (age < 30) * 0.2 +
        (previous_claims > 3) * 0.25 +
        (claim_type == 'Theft') * 0.15 +
        (days_since_policy_start < 30) * 0.2 +
        (witness_present == 0) * 0.15 +
        (police_report == 0) * 0.2 +
        ((claim_hour < 6) | (claim_hour > 22)) * 0.1
    )
    
    fraud_prob = np.clip(fraud_prob, 0, 1)
    fraud = np.random.binomial(1, fraud_prob, n_samples)
    
    data = pd.DataFrame({
        'claim_amount': claim_amount,
        'age': age,
        'previous_claims': previous_claims,
        'days_since_policy_start': days_since_policy_start,
        'witness_present': witness_present,
        'police_report': police_report,
        'claim_hour': claim_hour,
        'claim_type_Collision': (claim_type == 'Collision').astype(int),
        'claim_type_Theft': (claim_type == 'Theft').astype(int),
        'claim_type_Vandalism': (claim_type == 'Vandalism').astype(int),
        'claim_type_Fire': (claim_type == 'Fire').astype(int),
        'claim_type_Water': (claim_type == 'Water').astype(int),
        'fraud': fraud
    })
    
    return data

def extract_decision_tree_rules(model, feature_names):
    tree_rules = export_text(model, feature_names=feature_names)
    return tree_rules

def get_top_fraud_indicators(tree_rules):
    lines = tree_rules.split('\n')
    indicators = []
    
    for line in lines:
        if '|---' in line and ('feature_' in line or any(feature in line for feature in 
            ['claim_amount', 'age', 'previous_claims', 'days_since_policy_start', 
             'witness_present', 'police_report', 'claim_hour', 'claim_type'])):
            indicators.append(line.strip())
    
    return indicators[:3]

def calculate_cost_sensitive_metrics(y_true, y_pred, fn_cost_multiplier=10):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    fp_cost = fp * 1
    fn_cost = fn * fn_cost_multiplier
    total_cost = fp_cost + fn_cost
    
    return {
        'false_positives': fp,
        'false_negatives': fn,
        'fp_cost': fp_cost,
        'fn_cost': fn_cost,
        'total_cost': total_cost,
        'cost_per_claim': total_cost / len(y_true)
    }

def main():
    data = create_insurance_data(3000)
    
    X = data.drop('fraud', axis=1)
    y = data['fraud']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
                                                        random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
    dt_model.fit(X_train_scaled, y_train)
    
    dt_pred = dt_model.predict(X_test_scaled)
    dt_pred_proba = dt_model.predict_proba(X_test_scaled)[:, 1]
    
    param_dist = {
        'n_estimators': [50, 100, 200, 300],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2']
    }
    
    rf_model = RandomForestClassifier(random_state=42)
    rf_search = RandomizedSearchCV(rf_model, param_dist, n_iter=50, cv=5, 
                                  scoring='recall', random_state=42, n_jobs=-1)
    rf_search.fit(X_train_scaled, y_train)
    
    best_rf = rf_search.best_estimator_
    rf_pred = best_rf.predict(X_test_scaled)
    rf_pred_proba = best_rf.predict_proba(X_test_scaled)[:, 1]
    
    dt_metrics = {
        'accuracy': accuracy_score(y_test, dt_pred),
        'precision': precision_score(y_test, dt_pred),
        'recall': recall_score(y_test, dt_pred),
        'f1': f1_score(y_test, dt_pred),
        'auc': roc_auc_score(y_test, dt_pred_proba)
    }
    
    rf_metrics = {
        'accuracy': accuracy_score(y_test, rf_pred),
        'precision': precision_score(y_test, rf_pred),
        'recall': recall_score(y_test, rf_pred),
        'f1': f1_score(y_test, rf_pred),
        'auc': roc_auc_score(y_test, rf_pred_proba)
    }
    
    dt_cost_metrics = calculate_cost_sensitive_metrics(y_test, dt_pred)
    rf_cost_metrics = calculate_cost_sensitive_metrics(y_test, rf_pred)
    
    print("Model Performance Comparison:")
    print("=" * 50)
    
    comparison_df = pd.DataFrame({
        'Decision Tree': [dt_metrics['accuracy'], dt_metrics['precision'], 
                         dt_metrics['recall'], dt_metrics['f1'], dt_metrics['auc']],
        'Random Forest': [rf_metrics['accuracy'], rf_metrics['precision'], 
                         rf_metrics['recall'], rf_metrics['f1'], rf_metrics['auc']]
    }, index=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC'])
    
    print(comparison_df.round(4))
    
    print("\nCost-Sensitive Evaluation (FN cost = 10x FP cost):")
    print("=" * 55)
    
    cost_comparison = pd.DataFrame({
        'Decision Tree': [dt_cost_metrics['false_positives'], dt_cost_metrics['false_negatives'],
                         dt_cost_metrics['total_cost'], dt_cost_metrics['cost_per_claim']],
        'Random Forest': [rf_cost_metrics['false_positives'], rf_cost_metrics['false_negatives'],
                         rf_cost_metrics['total_cost'], rf_cost_metrics['cost_per_claim']]
    }, index=['False Positives', 'False Negatives', 'Total Cost', 'Cost per Claim'])
    
    print(cost_comparison)
    
    print(f"\nBest RF Parameters: {rf_search.best_params_}")
    
    tree_rules = extract_decision_tree_rules(dt_model, X.columns)
    top_indicators = get_top_fraud_indicators(tree_rules)
    
    print("\nTop 3 Fraud Indicators from Decision Tree:")
    print("=" * 45)
    for i, indicator in enumerate(top_indicators, 1):
        print(f"{i}. {indicator}")
    
if __name__ == "__main__":
    main()
