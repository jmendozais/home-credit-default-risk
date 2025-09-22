
import sys
import os

import data_loader
import pandas as pd

from data_loader import load_data

import pickle
import numpy as np
import yaml


mode_f = lambda x: x.mode(dropna=False).iloc[0]

num_stats = ['sum', 'median', 'mean', 'std', 'min', 'max']
cat_stats = ["sum", "mean"]

def encode_and_map_aggregations(df, cat_stats, num_stats):
    num_cols = df.select_dtypes(include="number")
    cat_cols = df.select_dtypes(include="object")

    df = pd.get_dummies(df)
    ohe_cols = []
    for col in df.columns:
        for cat_col in cat_cols:
            if col.startswith(cat_col + "_"):
                ohe_cols.append(col)

    agg_by_col = {}
    for col in ohe_cols:
        agg_by_col[col] = cat_stats

    for col in num_cols:
        agg_by_col[col] = num_stats
        
    return df, agg_by_col
    

def aggregate_and_split_datasets(dataset, main_cfg, pipeline_cfg, add_target=True):
    dataset_agg = {"application_train": dataset['application_train'], "application_test": dataset['application_test']}
    
    # Drop columns with all NaNs in previous_application
    for k in dataset['previous_application'].columns:
        if dataset['previous_application'][k].isna().sum() == len(dataset['previous_application']):
            dataset['previous_application'].drop(columns=k, inplace=True)

    com_df_names = ['previous_application', 'installments_payments', 'POS_CASH_balance', 'credit_card_balance', 'bureau']
    num_stats = ['sum', 'median', 'std', 'min', 'max']
    cat_stats = ['sum', 'mean']

    # Full feature history aggregation for dataframes in com_df_names
    for comp_df_name in com_df_names:
        dataset[comp_df_name], aggs_by_field = encode_and_map_aggregations(dataset[comp_df_name], 
                                                                           cat_stats=cat_stats, 
                                                                           num_stats=num_stats)
        
        dataset_agg[comp_df_name + "_by_curr"] = dataset[comp_df_name].groupby(['SK_ID_CURR']).agg(
            aggs_by_field
        ).reset_index()
        
        tmp = [(e[0], e[1]) for e in dataset_agg[comp_df_name + "_by_curr"].columns.tolist()]
        new_cols = [e[0] + "_" + e[1] if len(e[1]) > 0 else e[0] for e in dataset_agg[comp_df_name + "_by_curr"].columns.tolist()]
        dataset_agg[comp_df_name + "_by_curr"].columns = pd.Index(new_cols)

    # Aggregate last-k elements for dataframes in com_df_names_2
    date_by_dfname = {"previous_application": "DAYS_DECISION", 
                      "installments_payments": "DAYS_ENTRY_PAYMENT", 
                      "POS_CASH_balance": "MONTHS_BALANCE",
                      "credit_card_balance": "MONTHS_BALANCE", 
                      "bureau": "DAYS_CREDIT"}
    
    # Multi-scale temporal aggregation
    temporal_ms = pipeline_cfg.get("temporal_ms", False)
    if temporal_ms:
        for comp_df_name in com_df_names:
            df = dataset[comp_df_name]
            df_sorted = df.sort_values(['SK_ID_CURR', date_by_dfname[comp_df_name]], ascending=[True, False])


            for k in [1, 3, 5, 7]:
                df_last_k = df_sorted.groupby('SK_ID_CURR').head(k).reset_index(drop=True)
                if k == 1:
                    df_last_k_encoded, aggs_by_field = encode_and_map_aggregations(df_last_k,
                                                                                cat_stats=["mean"], 
                                                                                num_stats=["mean"]) # mean is food since we have only one
                else:
                    df_last_k_encoded, aggs_by_field = encode_and_map_aggregations(df_last_k,
                                                                                cat_stats=cat_stats, 
                                                                                num_stats=num_stats)
                
                dataset_agg[f"{comp_df_name}_last{k}_by_curr"] = df_last_k_encoded.groupby(['SK_ID_CURR']).agg(
                    aggs_by_field
                ).reset_index()

                new_cols = [e[0] + "_" + e[1] if len(e[1]) > 0 else e[0] for e in dataset_agg[f"{comp_df_name}_last{k}_by_curr"].columns.tolist()]
                dataset_agg[f"{comp_df_name}_last{k}_by_curr"].columns = pd.Index(new_cols)

    dataset_agg['bureau_balance_w_curr_id'] = dataset['bureau_balance'].merge(
        dataset['bureau'][['SK_ID_BUREAU', 'SK_ID_CURR']], 
        on='SK_ID_BUREAU', 
        how='left'
    )

    dataset_agg['bureau_balance_w_curr_id'], aggs_by_field = encode_and_map_aggregations(dataset_agg['bureau_balance_w_curr_id'], 
                                                                                         cat_stats=cat_stats, 
                                                                                         num_stats=num_stats)

    dataset_agg['bureau_balance_by_curr'] = dataset_agg['bureau_balance_w_curr_id'].groupby(['SK_ID_CURR']).agg(
        aggs_by_field
    ).reset_index()
    
    comp_df_name = "bureau_balance"
    new_cols = [e[0] + "_" + e[1] if len(e[1]) > 0 else e[0] for e in dataset_agg[comp_df_name + "_by_curr"].columns.tolist()]
    dataset_agg[comp_df_name + "_by_curr"].columns = pd.Index(new_cols)

    del dataset_agg['bureau_balance_w_curr_id']

    dataset_agg_tr = {"application_train": dataset_agg["application_train"]}
    dataset_agg_te = {"application_test": dataset_agg["application_test"]}
    
    for df_name, df in dataset_agg.items():
        if df_name not in ["application_train", "application_test"]:
            id_target = dataset_agg["application_train"][["SK_ID_CURR", "TARGET"]]

            dataset_agg[df_name] = dataset_agg[df_name].merge(
                id_target, 
                on="SK_ID_CURR", 
                how="left"
            )

            na_mask = dataset_agg[df_name]["TARGET"].isna()
            dataset_agg_tr[df_name] = dataset_agg[df_name][~na_mask].reset_index(drop=True)
            dataset_agg_te[df_name] = dataset_agg[df_name][na_mask].reset_index(drop=True)

            if not add_target:
                dataset_agg_tr[df_name].drop(columns=["TARGET"], inplace=True)
                dataset_agg_te[df_name].drop(columns=["TARGET"], inplace=True)
    
            id_cols = [main_cfg["id_col"]] + main_cfg["ext_id_cols"]
            agg_id_cols = []
            for id_col in id_cols:
                for col in dataset_agg[df_name].columns.to_list():
                    if col.startswith(id_col) and col != id_col:
                        agg_id_cols.append(col)

            if len(agg_id_cols) > 0:
                dataset_agg_tr[df_name].drop(columns=agg_id_cols, inplace=True)
                dataset_agg_te[df_name].drop(columns=agg_id_cols, inplace=True)

    import gc
    gc.collect()

    return dataset_agg_tr, dataset_agg_te


aggs_by_df = {
    "installments_payments": {
        'NUM_INSTALMENT_VERSION': num_stats,
        'NUM_INSTALMENT_NUMBER': num_stats, #'max',
        'DAYS_INSTALMENT': num_stats,# 'min'
        'DAYS_ENTRY_PAYMENT': num_stats, # 'min'
        'AMT_INSTALMENT': num_stats,
        'AMT_PAYMENT': num_stats
    },

    "POS_CASH_balance": {
        'MONTHS_BALANCE': num_stats,
        'CNT_INSTALMENT': num_stats,
        'CNT_INSTALMENT_FUTURE': num_stats,
        'NAME_CONTRACT_STATUS': mode_f,
        'SK_DPD': num_stats,
        'SK_DPD_DEF': num_stats
    },

    "credit_card_balance": {
        'MONTHS_BALANCE': num_stats,
        'AMT_BALANCE': num_stats,
        'AMT_CREDIT_LIMIT_ACTUAL': num_stats,
        'AMT_DRAWINGS_ATM_CURRENT': num_stats,
        'AMT_DRAWINGS_CURRENT': num_stats,
        'AMT_DRAWINGS_OTHER_CURRENT': num_stats,
        'AMT_DRAWINGS_POS_CURRENT': num_stats,
        'AMT_INST_MIN_REGULARITY': num_stats,
        'AMT_PAYMENT_CURRENT': num_stats,
        'AMT_PAYMENT_TOTAL_CURRENT': num_stats,
        'AMT_RECEIVABLE_PRINCIPAL': num_stats,
        'AMT_RECIVABLE': num_stats,
        'CNT_DRAWINGS_ATM_CURRENT': num_stats,
        'CNT_DRAWINGS_CURRENT': num_stats,
        'CNT_DRAWINGS_OTHER_CURRENT': num_stats,
        'CNT_DRAWINGS_POS_CURRENT': num_stats,
        'NAME_CONTRACT_STATUS': mode_f,
        'SK_DPD': num_stats,
        'SK_DPD_DEF': num_stats
    },    

    "previous_application": {
        'NAME_CONTRACT_TYPE': mode_f,
        'AMT_CREDIT': num_stats,
        'AMT_ANNUITY': num_stats,
        'AMT_APPLICATION': num_stats,
        'AMT_DOWN_PAYMENT': num_stats,
        'AMT_GOODS_PRICE': num_stats,

        'WEEKDAY_APPR_PROCESS_START': mode_f,
        'HOUR_APPR_PROCESS_START': mode_f,
        'FLAG_LAST_APPL_PER_CONTRACT': mode_f,
        'NFLAG_LAST_APPL_IN_DAY': mode_f,

        'RATE_DOWN_PAYMENT': num_stats,
        'RATE_INTEREST_PRIMARY': num_stats,
        'RATE_INTEREST_PRIVILEGED': num_stats,

        'NAME_CASH_LOAN_PURPOSE': mode_f,
        'NAME_CONTRACT_STATUS': mode_f,
        'DAYS_DECISION': num_stats,
        'NAME_PAYMENT_TYPE': mode_f,
        'CODE_REJECT_REASON': mode_f,
        'NAME_TYPE_SUITE': mode_f,
        'NAME_CLIENT_TYPE': mode_f,
        'NAME_GOODS_CATEGORY': mode_f,
        'NAME_PORTFOLIO': mode_f,
        'NAME_PRODUCT_TYPE': mode_f,

        'CHANNEL_TYPE': mode_f,
        'SELLERPLACE_AREA': num_stats,
        'NAME_SELLER_INDUSTRY': mode_f,
        'CNT_PAYMENT': num_stats,
        'NAME_YIELD_GROUP': mode_f,
        'PRODUCT_COMBINATION': mode_f,

        'DAYS_FIRST_DRAWING': num_stats,
        'DAYS_FIRST_DUE': num_stats,
        'DAYS_LAST_DUE_1ST_VERSION': num_stats,
        'DAYS_LAST_DUE': num_stats,
        'DAYS_TERMINATION': num_stats,
        'NFLAG_INSURED_ON_APPROVAL': mode_f
    },

    "bureau_balance": {
        'MONTHS_BALANCE': num_stats,
        'STATUS': mode_f
    },

    "bureau": {
        'CREDIT_ACTIVE': mode_f,
        'CREDIT_CURRENCY': mode_f,
        'DAYS_CREDIT': num_stats,
        'CREDIT_DAY_OVERDUE': num_stats,
        'DAYS_CREDIT_ENDDATE': num_stats,
        'DAYS_ENDDATE_FACT': num_stats,
        'AMT_CREDIT_MAX_OVERDUE': num_stats,
        'AMT_CREDIT_SUM': num_stats,
        'AMT_CREDIT_SUM_DEBT': num_stats,
        'AMT_CREDIT_SUM_LIMIT': num_stats,
        'AMT_CREDIT_SUM_OVERDUE': num_stats,
        'CNT_CREDIT_PROLONG': num_stats,
        'CREDIT_TYPE': mode_f,
        'DAYS_CREDIT_UPDATE': num_stats,
        'AMT_ANNUITY': num_stats
    }
}


def aggregate_and_split_datasets_multilevel(dataset, add_target=True):
    dataset_agg = {"application_train": dataset['application_train'], "application_test": dataset['application_test']}
    
    dataset_agg['installments_payments_by_prev'] = dataset['installments_payments'].groupby(['SK_ID_CURR', 'SK_ID_PREV']).agg(
        aggs_by_df['installments_payments']
    ).reset_index()

    new_cols = [e[0] + "_" + e[1] if len(e[1]) > 0 else e[0] for e in dataset_agg['installments_payments_by_prev'].columns.tolist()]
    dataset_agg['installments_payments_by_prev'].columns = pd.Index(new_cols)

    dataset_agg['installments_payments_by_curr'] = dataset_agg['installments_payments_by_prev'].groupby(['SK_ID_CURR']).agg(
        aggs_by_df['installments_payments']
    ).reset_index()
    del dataset_agg['installments_payments_by_prev']

    dataset_agg['POS_CASH_balance_by_prev'] = dataset['POS_CASH_balance'].groupby(['SK_ID_CURR', 'SK_ID_PREV']).agg(
        aggs_by_df['POS_CASH_balance']
    ).reset_index()
    dataset_agg['POS_CASH_balance_by_curr'] = dataset_agg['POS_CASH_balance_by_prev'].groupby(['SK_ID_CURR']).agg(
        aggs_by_df['POS_CASH_balance']
    ).reset_index()
    del dataset_agg['POS_CASH_balance_by_prev']
    
    dataset_agg['credit_card_balance_by_prev'] = dataset['credit_card_balance'].groupby(['SK_ID_CURR', 'SK_ID_PREV']).agg(
        aggs_by_df['credit_card_balance']
    ).reset_index()
    dataset_agg['credit_card_balance_by_curr'] = dataset_agg['credit_card_balance_by_prev'].groupby(['SK_ID_CURR']).agg(
        aggs_by_df['credit_card_balance']
    ).reset_index()
    del dataset_agg['credit_card_balance_by_prev']
    
    for k in dataset['previous_application'].columns:
        if dataset['previous_application'][k].isna().sum() == len(dataset['previous_application']):
            dataset['previous_application'].drop(columns=k, inplace=True)
            
    dataset_agg['previous_application_by_curr'] = dataset['previous_application'].groupby(['SK_ID_CURR']).agg(
        aggs_by_df['previous_application']
    ).reset_index()

    dataset_agg['bureau_by_curr'] = dataset['bureau'].groupby(['SK_ID_CURR']).agg(
        aggs_by_df['bureau']
    ).reset_index()
    
    import gc
    gc.collect()
    
    dataset_agg['bureau_balance_w_curr_id'] = dataset['bureau_balance'].merge(
        dataset['bureau'][['SK_ID_BUREAU', 'SK_ID_CURR']], 
        on='SK_ID_BUREAU', 
        how='left'
    )

    dataset_agg['bureau_balance_by_bureau'] = dataset_agg['bureau_balance_w_curr_id'].groupby(['SK_ID_CURR', 'SK_ID_BUREAU']).agg(
        aggs_by_df['bureau_balance']
    ).reset_index()

    dataset_agg['bureau_balance_by_curr'] = dataset_agg['bureau_balance_by_bureau'].groupby(['SK_ID_CURR']).agg(
        aggs_by_df['bureau_balance']
    ).reset_index()
    del dataset_agg['bureau_balance_w_curr_id']
    del dataset_agg['bureau_balance_by_bureau']

    gc.collect()

    dataset_agg_tr = {"application_train": dataset_agg["application_train"]}
    dataset_agg_te = {"application_test": dataset_agg["application_test"]}
    for df_name, df in dataset_agg.items():
        if df_name not in ["application_train", "application_test"]:
            id_target = dataset_agg["application_train"][["SK_ID_CURR", "TARGET"]]
            dataset_agg[df_name] = dataset_agg[df_name].merge(
                id_target, 
                on="SK_ID_CURR", 
                how="left"
            )
            na_mask = dataset_agg[df_name]["TARGET"].isna()
            dataset_agg_tr[df_name] = dataset_agg[df_name][~na_mask].reset_index(drop=True)
            dataset_agg_te[df_name] = dataset_agg[df_name][na_mask].reset_index(drop=True)

            if not add_target:
                dataset_agg_tr[df_name].drop(columns=["TARGET"], inplace=True)
                dataset_agg_te[df_name].drop(columns=["TARGET"], inplace=True)

    return dataset_agg_tr, dataset_agg_te


def merge_and_split_datasets(dataset, main_cfg, pipeline_cfg):
    dataset_tr, dataset_te = aggregate_and_split_datasets(dataset, main_cfg, pipeline_cfg, add_target=False)

    total_features = 0
    for k in dataset_tr.keys():
        if k not in ['application_train', 'application_test']:
            dataset_tr['application_train'] = dataset_tr['application_train'].merge(
                dataset_tr[k], 
                on='SK_ID_CURR', 
                how='left',
                suffixes=('', f'_tab_{k}')
            )

            dataset_te['application_test'] = dataset_te['application_test'].merge(
                dataset_te[k], 
                on='SK_ID_CURR', 
                how='left',
                suffixes=('', f'_tab_{k}')
            )
            total_features += dataset_tr[k].shape[1]

    return dataset_tr['application_train'], dataset_te['application_test']


def create_domain_features(datasets):
    # Bureau features
    num_feats_by_df = {}
    for df_name, df in datasets.items():
        num_feats_by_df[df_name] = len(df.columns)

    datasets["bureau"]['DEBT_CREDIT_RATIO'] = np.where(
            datasets["bureau"][['AMT_CREDIT_SUM_DEBT', 'AMT_CREDIT_SUM']].isna().any(axis=1),
            np.nan,
            datasets["bureau"]['AMT_CREDIT_SUM_DEBT'] / (datasets["bureau"]['AMT_CREDIT_SUM'] + 1e-6)
        )
    
    application_dfs = ["application_train", "application_test", "previous_application"]
    for df_name in application_dfs:
        if 'AMT_CREDIT' in datasets[df_name].columns and 'AMT_GOODS_PRICE' in datasets[df_name].columns:
            datasets[df_name]['CREDIT_ANNUITY_RATIO'] = np.where(
                datasets[df_name][['AMT_CREDIT', 'AMT_ANNUITY']].isna().any(axis=1),
                np.nan,
                datasets[df_name]['AMT_CREDIT'] / (datasets[df_name]['AMT_ANNUITY'] + 1e-6)
            )
            
        if 'AMT_CREDIT' in datasets[df_name].columns and 'AMT_GOODS_PRICE' in datasets[df_name].columns:
            datasets[df_name]['CREDIT_GOODS_PRICE_RATIO'] = np.where(
                datasets[df_name][['AMT_CREDIT', 'AMT_GOODS_PRICE']].isna().any(axis=1),
                np.nan,
                datasets[df_name]['AMT_CREDIT'] / (datasets[df_name]['AMT_GOODS_PRICE'] + 1e-6)
            )

    application_dfs = ["application_train", "application_test"]
    for df_name in application_dfs:
        if 'DAYS_BIRTH' in datasets[df_name].columns:
            datasets[df_name]['AGE'] = np.where(
                datasets[df_name]['DAYS_BIRTH'].isna().any(),
                np.nan,
                datasets[df_name]['DAYS_BIRTH'] / -365
            ).astype(np.int16)

        if 'AMT_CREDIT' in datasets[df_name].columns and 'AMT_INCOME_TOTAL' in datasets[df_name].columns:
            datasets[df_name]['DEBT_INCOME_RATIO'] = np.where(
                datasets[df_name][['AMT_CREDIT', 'AMT_INCOME_TOTAL']].isna().any(axis=1),
                np.nan,
                datasets[df_name]['AMT_CREDIT'] / (datasets[df_name]['AMT_INCOME_TOTAL'] + 1e-6)
            )
            
        if 'AMT_ANNUITY' in datasets[df_name].columns and 'AMT_INCOME_TOTAL' in datasets[df_name].columns:
            datasets[df_name]['PAYMENT_INCOME_RATIO'] = np.where(
                datasets[df_name][['AMT_ANNUITY', 'AMT_INCOME_TOTAL']].isna().any(axis=1),
                np.nan,
                datasets[df_name]['AMT_ANNUITY'] / (datasets[df_name]['AMT_INCOME_TOTAL'] + 1e-6)
            )

        if 'DAYS_EMPLOYED' in datasets[df_name].columns and 'DAYS_BIRTH' in datasets[df_name].columns:
            datasets[df_name]['EMPLOYED_TO_AGE_RATIO'] = np.where(
                datasets[df_name][['DAYS_EMPLOYED', 'DAYS_BIRTH']].isna().any(axis=1),
                np.nan,
                datasets[df_name]['DAYS_EMPLOYED'] / (datasets[df_name]['DAYS_BIRTH'] + 1e-6)
            )

        if 'AMT_INCOME_TOTAL' in datasets[df_name].columns and 'CNT_FAM_MEMBERS' in datasets[df_name].columns:
            datasets[df_name]['FAM_SIZE_ADJ_INCOME'] = np.where(
                datasets[df_name][['AMT_INCOME_TOTAL', 'CNT_FAM_MEMBERS']].isna().any(axis=1),
                np.nan,
                datasets[df_name]['AMT_INCOME_TOTAL'] / (datasets[df_name]['CNT_FAM_MEMBERS'] + 1e-6)
            )
            
        if 'CNT_CHILDREN' in datasets[df_name].columns and 'CNT_FAM_MEMBERS' in datasets[df_name].columns:
            datasets[df_name]['CHILDREN_FAM_RATIO'] = np.where(
                datasets[df_name][['CNT_CHILDREN', 'CNT_FAM_MEMBERS']].isna().any(axis=1),
                np.nan,
                datasets[df_name]['CNT_CHILDREN'] / (datasets[df_name]['CNT_FAM_MEMBERS'] + 1e-6)
            )

        if 'REGION_RATING_CLIENT_W_CITY' in datasets[df_name].columns and 'REGION_RATING_CLIENT' in datasets[df_name].columns:
            datasets[df_name]['REGION_RATING_DIFF'] = np.where(
                datasets[df_name][['REGION_RATING_CLIENT_W_CITY', 'REGION_RATING_CLIENT']].isna().any(axis=1),
                np.nan,
                datasets[df_name]['REGION_RATING_CLIENT_W_CITY'] - datasets[df_name]['REGION_RATING_CLIENT']
            )
        
        phone_flags = ['FLAG_MOBIL', 'FLAG_EMP_PHONE', 'FLAG_WORK_PHONE', 'FLAG_CONT_MOBILE', 'FLAG_PHONE', 'FLAG_EMAIL']
        if all(f in datasets[df_name].columns for f in phone_flags):
            datasets[df_name]['PHONE_FLAGS_SUM'] = np.where(
                datasets[df_name][phone_flags].isna().any(axis=1),
                np.nan,
                datasets[df_name][phone_flags].sum(axis=1)
            )

        ext_sources = [f for f in ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3'] if f in datasets[df_name].columns]
        if ext_sources:
            datasets[df_name]['EXT_SOURCES_MEAN'] = np.where(
                datasets[df_name][ext_sources].isna().any(axis=1),
                np.nan,
                datasets[df_name][ext_sources].mean(axis=1)
            )

            datasets[df_name]['EXT_SOURCES_MIN'] = np.where(
                datasets[df_name][ext_sources].isna().any(axis=1),
                np.nan,
                datasets[df_name][ext_sources].min(axis=1)
            )

            datasets[df_name]['EXT_SOURCES_MAX'] = np.where(
                datasets[df_name][ext_sources].isna().any(axis=1),
                np.nan,
                datasets[df_name][ext_sources].max(axis=1)
            )

    print("After creating features")
    for df_name, df in datasets.items():
        num_added_feats = len(df.columns) - num_feats_by_df[df_name]
        if num_added_feats > 0:
            print(f"Added features: ", num_added_feats, " to ", df_name)