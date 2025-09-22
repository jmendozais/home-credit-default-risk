import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score
from tabulate import tabulate
from typing import Dict, Any, List
from model import get_model_pipeline
from impute import *
from utils import *

from sklearn.metrics import roc_curve
import itertools
import tqdm
import gc

METRICS = {
    'AUC-ROC': roc_auc_score,
    'Accuracy': accuracy_score,
    'Precision': precision_score,
    'Recall': recall_score,
    'F1-score': f1_score,
    'Balanced accuracy': balanced_accuracy_score
}

def fit_and_predict(pipeline_config, X_train, y_train, X_test, imputed_ds_path):
    # assert pd.isnull(X_train).sum()
    if pipeline_config['imputation'] == False:
        X_train.dropna(inplace=True, axis=1)
        X_test.dropna(inplace=True, axis=1)
        
        train_cols = set(X_train.columns)
        val_cols = set(X_test.columns)
        cols = train_cols.intersection(val_cols)
        X_train.drop(list(train_cols - cols))
        X_test.drop(list(val_cols - cols))

        assert len(X_train) != 0, f"Dropping NaNs removed all rows in X_train: {len(X_train)}"
        assert len(X_test) != 0, f"Dropping NaNs removed all rows in X_val/test: {len(X_test)}"

    else:
        imputer = BaselineImputer()
        X_train_imp, imputer = impute_or_load(X_train, y_train, imputer=imputer, dataset_path=imputed_ds_path)
        
    # Running
    print("Build pipeline")
    pipeline_config["categorical_features"] = X_train_imp.select_dtypes(include="object").columns.to_list()
    print("# num categorical features: ", len(pipeline_config["categorical_features"]))
    print(pipeline_config["categorical_features"])
    pipeline = get_model_pipeline(**pipeline_config)
    print("Fit model")
    print("X_train, y_train: ", X_train_imp.shape, y_train.shape)
    pipeline.fit(X_train_imp, y_train)
    print("Inference")
    X_test_imp = imputer.transform(X_test)

    y_pred = pipeline.predict(X_test_imp)
    y_proba = pipeline.predict_proba(X_test_imp)[:, 1] if hasattr(pipeline, 'predict_proba') else y_pred

    return y_pred, y_proba


def evaluate_model(X: pd.DataFrame, y, main_config: Dict[str, Any], pipeline_config: Dict[str, Any], n_splits: int = 3):   
    exp_name = main_config['exp_name']
    sample_suffix = main_config['sample_suffix']
    seed = pipeline_config['random_state'] 

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = {k: [] for k in METRICS}
    y_preds = np.ones(shape=y.shape) * -1

    for i, (train_idx, val_idx) in tqdm.tqdm(enumerate(skf.split(X, y))):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        imputed_ds_path = f"{exp_name}_imputed{sample_suffix}_{seed}_{i}.pkl"
        y_pred, y_proba = fit_and_predict(pipeline_config, X_train, y_train, X_val, imputed_ds_path)

        print("Calc metrics")
        scores['AUC-ROC'].append(roc_auc_score(y_val, y_proba))
        scores['Accuracy'].append(accuracy_score(y_val, y_pred))
        scores['Balanced accuracy'].append(balanced_accuracy_score(y_val, y_pred))
        scores['Precision'].append(precision_score(y_val, y_pred, zero_division=0))
        scores['Recall'].append(recall_score(y_val, y_pred, zero_division=0))
        scores['F1-score'].append(f1_score(y_val, y_pred, zero_division=0))
        y_preds[val_idx] = y_proba

        gc.collect()
        
    return {k: np.mean(v) for k, v in scores.items()}, y_preds


def ablation_study(X, y, model_type: str, full_params: Dict[str, Any], ablate_steps: List[str]):
    results = []
    # Full model
    full_scores, _ = evaluate_model(X, y, model_type, full_params)
    results.append(["Full Model"] + [f"{full_scores[m]:.2f}" for m in METRICS])
    
    # Ablations
    for step in ablate_steps:
        ablated_params = full_params.copy()
        ablated_params[step] = False
        # Special case: if imputation is disabled, drop NA rows
        if step == 'imputation':
            X_ablate = X.dropna()
            y_ablate = y.loc[X_ablate.index]
        else:
            X_ablate, y_ablate = X, y

        ablated_scores, _ = evaluate_model(X_ablate, y_ablate, model_type, ablated_params)
        row = [f"No {step.capitalize()}"]
        for m in METRICS:
            diff = ablated_scores[m] - full_scores[m]
            row.append(f"{ablated_scores[m]:.2f} ({diff:+.2f})")
        results.append(row)
    
    headers = ["Model"] + list(METRICS.keys())
    print(tabulate(results, headers=headers, tablefmt="github"))
    return results


import itertools

def evaluate_multiple_configs(X, y, main_config, pipeline_configs):
    param_names = [param_name for param_name, _ in pipeline_configs.items()]
    param_config_values = itertools.product(*(param_values if type(param_values) == list else [param_values] for _, param_values in pipeline_configs.items()))
    param_config_values = list(param_config_values)

    params_w_mult_vals = []
    for param_name, val in pipeline_configs.items():
        if type(val) == list:
            params_w_mult_vals.append(param_name)

    score_list = []
    pred_list = []

    labels = []
    for i in range(len(param_config_values)):
        param_config = dict(zip(param_names, param_config_values[i]))
        param_config['categorical_features'] = X.select_dtypes(include="object").columns.to_list()

        scores, y_pred = evaluate_model(X, y, main_config, param_config)
        score_list.append(scores)
        pred_list.append(y_pred)

        label = ""
        for j in range(len(params_w_mult_vals)):
            print("##### j:", j)
            label += "{} : {}  ".format(params_w_mult_vals[j], param_config[params_w_mult_vals[j]])
        
        labels.append(label)

    return score_list, pred_list, labels



def generate_submission(X_train, y_train, X_test, test_ids, model_config, pipeline_config: Dict[str, Any]):
    imputed_ds_path = f"{model_config["exp_name"]}_imputed_sub{model_config["sample_suffix"]}_{pipeline_config["random_state"]}.pkl"
    output_path = f"{model_config["exp_name"]}_sub{model_config["sample_suffix"]}_{pipeline_config["random_state"]}_sub.csv"
    _, y_proba = fit_and_predict(pipeline_config, X_train, y_train, X_test, imputed_ds_path)

    submission = pd.DataFrame({
        'SK_ID_CURR': test_ids,
        'TARGET': y_proba
    })
    
    submission.to_csv(output_path, index=False)
    print(f"Submission file saved to {output_path}")


def check_shape_consistency(X, y):
    assert len(X) == len(y), f"Shape mismatch: X has {len(X)} rows, y has {len(y)} rows."
