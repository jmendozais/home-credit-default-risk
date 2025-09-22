import argparse
import yaml
import os
from data_loader import load_data
from evaluation import evaluate_model, ablation_study, generate_submission, check_shape_consistency
from utils import *
from bayes_opt import *
import time
from functools import partial
import gc
def lgb_eval(**kwargs):
        print(kwargs)
        X = kwargs['X']
        y = kwargs['y']
        pipeline_config = kwargs['pipeline_config'] 
        main_config = kwargs['main_config']

        del kwargs['X']
        del kwargs['y']
        del kwargs['pipeline_config']
        del kwargs['main_config']

        pipeline_config['model_hp'] = kwargs
        scores, _ = evaluate_model(X, y, main_config, pipeline_config)
        
        gc.collect()

        return scores["AUC-ROC"]

def optimize_lgbm_hp(X, y, main_config, pipeline_config):
    print("pipeline_config[model_hp]", pipeline_config["model_hp"])

    model_hp = pipeline_config["model_hp"]

    lgb_eval_extra = partial(lgb_eval, X=X, y=y, main_config=main_config, pipeline_config=pipeline_config)
    lgb_opt = BayesianOptimization(lgb_eval_extra, model_hp, random_state=pipeline_config["random_state"])
    
    start = time.time()
    lgb_opt.maximize(init_points=15, n_iter=100)
    print("Maximize time: ", time.time() - start)

    # After lgb_opt.maximize(...)
    print("\nBest result:")
    print(lgb_opt.max)

    print("\nAll results:")
    for i, res in enumerate(lgb_opt.res):
        print(f"Iteration {i+1}: target={res['target']:.5f}, params={res['params']}")

    #lgb_opt.maximize(init_points=15, n_iter=100)
    
def main():
    #parser = argparse.ArgumentParser(description="Home Credit ML Framework")
    #parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    #args = parser.parse_args()
    config_path = "conf_ft_lightgbm.yaml"
    main_config, pipeline_config = load_config(config_path)
    
    print("Load data")
    datasets = load_data(main_config["data_dir"], main_config["sample_suffix"])

    print("Merge or load merged data")
    merged_ds_path = f"{main_config["exp_name"]}_merged{main_config["sample_suffix"]}.pkl"
    dataset_tr, dataset_te = merge_or_load(datasets, merged_ds_path)
    X_tr, y_tr, X_te, test_ids = setup_splits(dataset_tr, dataset_te, main_config)

    print("Optimize")
    optimize_lgbm_hp(X_tr, y_tr, main_config, pipeline_config)

if __name__ == '__main__':
    main()
