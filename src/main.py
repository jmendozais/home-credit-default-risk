import argparse
import yaml
import os
from data_loader import *
from evaluation import *
from utils import *
from visualization import *
# Example config loading
import sys

def main():
    if not sys.warnoptions:
        import warnings
        warnings.simplefilter("ignore")

    parser = argparse.ArgumentParser(description="Home Credit ML Framework")
    parser.add_argument('--config', type=str, default='conf.yaml', help='Path to config file')
    parser.add_argument('--op', type=str, default='eval', help='Options: [eval, gen_sub]')
    args = parser.parse_args()

    main_cfg, pipeline_cfg = load_config(args.config)
    merged_ds_path = f"{main_cfg["exp_name"]}_merged{main_cfg["sample_suffix"]}.pkl"
    datasets = load_data(main_cfg["data_dir"], main_cfg["sample_suffix"], main_cfg["id_col"], main_cfg["ext_id_cols"])

    print("Preparing data...")
    if pipeline_cfg.get("add_domain_features", False):
        create_domain_features(datasets)
    dataset_tr, dataset_te = merge_or_load(datasets, merged_ds_path, main_cfg, pipeline_cfg, save=True)
    
    print("Setting up splits...")
    X_tr, y_tr, X_te, test_ids = setup_splits(dataset_tr, dataset_te, main_cfg)
    # TODO: move to cross validation if you want to optimize the thersholds manually or programmatically
    if "feature_selection" in pipeline_cfg.keys() and (pipeline_cfg["feature_selection"]["thresh_num"] > 0 or pipeline_cfg["feature_selection"]["thresh_cat"] > 0):
        filt_cat_cols, filt_num_cols = filter_out_cols_by_corr(X_tr, y_tr, thresh_num=pipeline_cfg["feature_selection"]["thresh_num"], thresh_cat=pipeline_cfg["feature_selection"]["thresh_cat"])
    
    X_tr.drop(columns=filt_cat_cols + filt_num_cols, inplace=True)
    X_te.drop(columns=filt_cat_cols + filt_num_cols, inplace=True)

    print(X_tr.info())
    print("Num cols after filtering:", X_tr.shape)
    print("Cat cols after filtering:", X_te.shape)

    if args.op == "eval":
        print("Running full model evaluation...")
        scores, y_preds = evaluate_model(X_tr, y_tr, main_cfg, pipeline_cfg)
        
        print_results([scores], [pipeline_cfg['model']])
        plot_ROC_comparison(y_tr, [y_preds], [pipeline_cfg['model']])
        
    elif args.op == "gen_sub":
        print("\nGenerating submission file...")
        generate_submission(X_tr, y_tr, X_te, test_ids, main_cfg, pipeline_cfg)

if __name__ == '__main__':
    main()
