import yaml
import pickle
import os

from data_loader import *
from data_processing import *
from impute import *

def load_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    return config["main_config"], config["pipeline_config"]


def aggregate_or_load(datasets, agg_ds_path, main_cfg, pipeline_cfg):
    if not os.path.exists(agg_ds_path):
        dataset_tr, dataset_te = aggregate_and_split_datasets(datasets, main_cfg, pipeline_cfg, add_target=False)
        with open(agg_ds_path, 'wb') as f:
            pickle.dump([dataset_tr, dataset_te], f)
    else:
        with open(agg_ds_path, 'rb') as f:
            dataset_tr, dataset_te = pickle.load(f)
    return dataset_tr, dataset_te


def merge_or_load(datasets, merged_ds_path, main_cfg, pipeline_cfg, save=True):
    if not os.path.exists(merged_ds_path):
        dataset_tr, dataset_te = merge_and_split_datasets(datasets, main_cfg, pipeline_cfg)
        if save:
            with open(merged_ds_path, 'wb') as f:
                pickle.dump([dataset_tr, dataset_te], f)
    else:
        with open(merged_ds_path, 'rb') as f:
            dataset_tr, dataset_te = pickle.load(f)
            print("Dataset tr shape:", dataset_tr.shape)
    
    return dataset_tr, dataset_te


def impute_or_load(X, y, imputer, dataset_path="imp.pkl"):
    imputer_path = dataset_path.split(".")[0]
    imputer_path += "_imp.pkl"

    if True: # not os.path.exists(dataset_path) and not os.path.exists(imputer_path):
        print("Start imputation: ", dataset_path)   
        X_imputed = imputer.fit_transform(X, y)
        with open(dataset_path, 'wb') as f:
            pickle.dump(X_imputed, f)
        with open(imputer_path, 'wb') as f:
            pickle.dump(imputer, f)
    else:
        with open(dataset_path, 'rb') as f:
            X_imputed = pickle.load(f)
        with open(imputer_path, 'rb') as f:
            imputer = pickle.load(f)
    
    return X_imputed, imputer


def filter_out_cols_by_corr(X, y, thresh_num=0.01, thresh_cat=10.0):
    num_cols = X.select_dtypes(include="number").columns.to_list()
    cat_cols = X.select_dtypes(include="object").columns.to_list()

    filtered_num_cols = []
    filtered_cat_cols = []

    for col in num_cols:
        corr, _ = pearsonr(X[col].fillna(X[col].median()), y)
        if abs(corr) < thresh_num:
            filtered_num_cols.append(col)

    for col in cat_cols:
        contingency =  pd.crosstab(X[col].fillna('missing'), y)
        chi2, p, _, _ = chi2_contingency(contingency)
        if chi2 < thresh_cat:
            filtered_cat_cols.append(col)

    print("filtered cols prop", len(filtered_cat_cols)/len(cat_cols), "filtered num cols", len(filtered_num_cols)/len(num_cols))
    return filtered_cat_cols, filtered_num_cols