import pandas as pd
import numpy as np
import os
from typing import Optional

def load_data(data_dir: str, 
              suffix: str,
              id_col: str, 
              ext_id_cols: Optional[list] = None) -> dict:
    keys = ["application_train", "application_test", "bureau", "previous_application", "POS_CASH_balance", "credit_card_balance", "installments_payments", "bureau_balance"]
    names = [key + suffix for key in keys]
    
    data = {}

    for i in range(len(keys)):
        df = pd.read_csv(os.path.join(data_dir, f"{names[i]}.csv"))
        
        # Convert all numerical columns to float32
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
        if id_col in num_cols:
            num_cols.remove(id_col)
        for col in ext_id_cols: 
            if col in num_cols:
                num_cols.remove(col)

        df[num_cols] = df[num_cols].astype(np.float32)
        data[keys[i]] = df

    return data

def setup_splits(dataset_tr, dataset_te, main_config):
    target_col = main_config['target_col']
    id_col = main_config['id_col']

    # Prepare splits
    y_tr = dataset_tr[target_col]
    X_tr = dataset_tr.drop([target_col, id_col], axis=1)

    test_ids = dataset_te[id_col]
    X_test = dataset_te.drop([id_col], axis=1)  

    return X_tr, y_tr, X_test, test_ids