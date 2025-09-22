# Simple Requirement Document

## Project Objective
Create a framework to develop and evaluate models for the Home Credit Default Risk Prediction Challenge on Kaggle.

## Development Guidelines
- Reproducibility: Set random seeds, document environments, and pin dependency versions.
- Modular Structure: Separate code into logical modules (data loading, preprocessing, modeling, evaluation, etc.).
- Clear Project Organization: Use a well-defined folder structure (e.g., src/, data/, notebooks/).
- Minimal, Reusable Functions: Write small, focused functions and classes; avoid code duplication.
- Configurable Pipelines: Use configuration files (YAML, JSON, or Python dataclasses) for parameters and paths (e.g., random seed, model type, feature lists).
- Follow PEP8 and Style Guides: Ensure code is consistently formatted and readable.
- Efficient Data Handling: Use efficient data structures (e.g., pandas, numpy) and avoid unnecessary copies.
- Evaluation and Reporting: Use standard metrics and present results in clear, human-readable tables or plots.
- Extensibility: Design code to easily add new models, features, or evaluation metrics.
- Documentation: Include brief docstrings and comments for all modules and functions.

## Data Loader Module Requirements
- Create a module to load the Home Credit Default Risk dataset.
- The data loader should follow the overview.MD and dataset.MD descriptions.
- The loader function should support loading a random subsample of the dataset.
- Include basic error handling for missing or invalid files.

## Model/Pipeline Module Requirements
- Implement a model pipeline with the following steps:
    - Feature extraction: Encode categorical variables. Create domain-specific features (e.g., Debt-to-Income Ratio, Payment-to-Income Ratio, Income-to-Credit Ratio, Employment-to-Age Ratio, Family Size Adjusted Income, etc.) as listed in HomeCredit_columns_description.txt or a maintained feature list.
    - Imputation: Fill missing values using the median strategy.
    - Balancing: Apply SMOTE to balance the dataset based on the target variable.
    - Normalization: Normalize input features.
    - Prediction: Support Logistic Regression and LightGBM as configurable prediction methods.
- The model should be fully parameterizable via config files.

## Evaluation Module Requirements
- Evaluate models using 3-fold cross-validation on the training set.
- Report AUC-ROC, accuracy, precision, recall, and F1-score (2 decimals), averaged over folds.
- Optionally, report standard deviation of metrics.
- Print metrics in a table and generate a submission file in the required format and location.
- Allow ablation study by disabling imputation, balancing, or normalization. If imputation is disabled, remove rows with NA values.
- Allow selection of prediction method for ablation study.
- Show ablation results in a human-readable table, with the difference from the full model in parentheses.

## Main Module Requirements
- Provide a CLI with two main functionalities:
  - Run the ablation study (with a CLI argument for prediction method).
  - Evaluate the full model.
- Ensure clear error messages for invalid arguments or missing files.
