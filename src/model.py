import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from typing import Any

class Debug(BaseEstimator, TransformerMixin):

    def transform(self, X):
        print(pd.DataFrame(X).head())
        print(X.shape)
        return X

    def fit(self, X, y=None, **fit_params):
        return self
    
    
def get_model_pipeline(model: str,
                      balancing: bool = True,
                      normalization: bool = True,
                      random_state: int = 42,
                      **kwargs) -> Any:
    # Placeholder: in practice, infer these from data or config
    categorical_features = kwargs.get('categorical_features', [])

    steps = []

    # Encoding categorical variables
    preprocessor = None
    if categorical_features is not None or len(categorical_features) > 0:
        transformers = []
        transformers.append((
            'cat',
            OneHotEncoder(sparse_output=False, handle_unknown='ignore'), # There are unknow columns in the dataset
            categorical_features
        ))
        preprocessor = ColumnTransformer(transformers, remainder='passthrough')
        steps.append(('pre', preprocessor))
        
    #steps.append(('dbg1', Debug()))
    if normalization:
        steps.append(('scaler', StandardScaler()))

    #steps.append(('dbg2', Debug()))
    if balancing:
        steps.append(('smote', SMOTE(random_state=random_state)))

    #steps.append(('dbg3', Debug()))
    if model == 'logistic_regression':
        steps.append(('clf', LogisticRegression(random_state=random_state, max_iter=1000)))
    elif model == 'lightgbm':
        steps.append(('clf', LGBMClassifier(random_state=random_state)))
    else:
        raise ValueError(f"Unknown model: {model}")
    
    if balancing:
        pipeline = ImbPipeline(steps)
    else:
        pipeline = Pipeline(steps)
        
    return pipeline
