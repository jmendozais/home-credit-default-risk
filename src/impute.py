import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.compose import ColumnTransformer

from scipy.stats import chi2_contingency, pearsonr


def split_feats_by_relevance(X, y, thresh_num=0.1, thresh_cat=10.0): 
    rel_feats_cat = []
    norel_feats_cat = []
    rel_feats_num = []
    norel_feats_num = []

    num_cols = X.select_dtypes(include="number").columns.to_list()
    cat_cols = X.select_dtypes(include="object").columns.to_list()

    for col in num_cols:
        miss_rate = X[col].isna().sum()/len(X[col])
        corr, _ = pearsonr(X[col].fillna(X[col].median()), y)

        if abs(corr) > thresh_num and miss_rate >= 0.15:
            rel_feats_num.append(col)
        else:
            norel_feats_num.append(col)

    for col in cat_cols:
        miss_rate = X[col].isna().sum()/len(X[col])
        contingency =  pd.crosstab(X[col].fillna('missing'), y)
        chi2, p, _, _ = chi2_contingency(contingency)
        
        if chi2 > thresh_cat and miss_rate >= 0.15:
            rel_feats_cat.append(col)
        else:
            norel_feats_cat.append(col)

    return rel_feats_cat, norel_feats_cat, rel_feats_num, norel_feats_num


class BaseImputer:
    def ___init__(self):
        self.cat_ct = None
        self.num_ct = None

        self.rel_feats_cat = None
        self.norel_feats_cat = None
        self.rel_feats_num = None
        self.norel_feats_num = None

    def apply_fit_transform(self, X):
        
        print("X cols before transforms")
        print(X.columns)

        self.cat_ct = ColumnTransformer(self.cat_transforms, verbose_feature_names_out=False)
        self.num_ct = ColumnTransformer(self.num_transforms, verbose_feature_names_out=False)
    
        X_imp_cat = self.cat_ct.fit_transform(X[self.rel_feats_cat + self.norel_feats_cat])
        X_imp_num = self.num_ct.fit_transform(X[self.rel_feats_num + self.norel_feats_num])
        cat_feat_names = self.cat_ct.get_feature_names_out()
        num_feat_names = self.num_ct.get_feature_names_out()
        
        X_imp_cat = pd.DataFrame(data=X_imp_cat, columns=cat_feat_names, index=X.index)
        X_imp_num = pd.DataFrame(data=X_imp_num, columns=num_feat_names, index=X.index)
        X_imp = pd.concat([X_imp_cat, X_imp_num], axis=1)

        print("X cols after transforms")
        print(X_imp.columns)
        print("Return X_imp", type(X_imp))

        return X_imp
    
    def transform(self, X):
        X_imp_cat = self.cat_ct.transform(X[self.rel_feats_cat + self.norel_feats_cat])
        X_imp_num = self.num_ct.transform(X[self.rel_feats_num + self.norel_feats_num])
        
        cat_feat_names = self.cat_ct.get_feature_names_out()
        num_feat_names = self.num_ct.get_feature_names_out()
        
        X_imp_cat = pd.DataFrame(data=X_imp_cat, columns=cat_feat_names, index=X.index)
        X_imp_num = pd.DataFrame(data=X_imp_num, columns=num_feat_names, index=X.index)
        X_imp = pd.concat([X_imp_cat, X_imp_num], axis=1)
    
        return X_imp
    

class BaselineImputer(BaseImputer):
    def __init__(self):
        super().__init__()

    def fit_transform(self, X: pd.DataFrame, y: pd.Series):
        self.rel_feats_cat, self.norel_feats_cat, self.rel_feats_num, self.norel_feats_num = split_feats_by_relevance(X, y, thresh_num=0.09, thresh_cat=500.0)
        
        self.cat_transforms = [("rel_feats_cat", SimpleImputer(strategy="most_frequent"), self.rel_feats_cat),
                    ("norel_feats_cat", SimpleImputer(strategy="most_frequent"), self.norel_feats_cat)]
        self.num_transforms = [("rel_feats_num", SimpleImputer(strategy="median"), self.rel_feats_num),
                    ("norel_feats_num", SimpleImputer(strategy="median"), self.norel_feats_num)]
        
        return self.apply_fit_transform(X)    


class HighCorrImputer(BaseImputer):
    def __init__(self):
        super().__init__()

    def high_corr_ml_imputation(self, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
        rel_feats_cat, norel_feats_cat, rel_feats_num, norel_feats_num = split_feats_by_relevance(X, y, thresh_num=0.09, thresh_cat=500.0)
        print("hc cat", len(rel_feats_cat))
        print("lc cat", len(norel_feats_cat))
        print("hc num", len(rel_feats_num))
        print("lc num", len(norel_feats_num))

        print(rel_feats_cat)
        print(rel_feats_num)
        
        self.cat_transforms = [("rel_feats_cat", SimpleImputer(strategy="most_frequent"), rel_feats_cat),
                    ("norel_feats_cat", SimpleImputer(strategy="most_frequent"), norel_feats_cat)]
        self.num_transforms = [("rel_feats_num", KNNImputer(), rel_feats_num),
                    ("norel_feats_num", SimpleImputer(strategy="median"), norel_feats_num)]

        return self.apply_fit_transform(X)
    
