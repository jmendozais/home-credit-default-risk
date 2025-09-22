# Home Credit Default Risk ML Framework

## Project Overview
This project provides a framework for developing and evaluating machine learning models for the Home Credit Default Risk Prediction Challenge. It supports feature engineering, configurable pipelines, and comprehensive evaluation with cross-validation and ablation studies.

## Getting Started
1. **Clone the repository and navigate to the project directory.**
2. **Set up the environment:**
   ```sh
   conda env create -f environment.yml
   conda activate home-credit-default-risk
   ```
3. **Configure the pipeline:**
   - Edit `src/config.yaml` to set data paths, feature lists, and pipeline options.
4. **Run the framework:**
   - Full model evaluation:
     ```sh
     python src/main.py --mode full --model lightgbm
     ```
   - Ablation study:
     ```sh
     python src/main.py --mode ablation --model logistic_regression
     ```

## Usage
- **Configurable pipeline:** All major steps (feature engineering, imputation, balancing, normalization, model selection) are controlled via `config.yaml`.
- **Evaluation:** The framework reports AUC-ROC, accuracy, precision, recall, and F1-score using 3-fold cross-validation. Results are shown in tables, and ablation studies highlight the impact of each pipeline step.
- **Submission:** The full model can generate a submission file in the required format for the competition.

## Note on Code Generation
This codebase was generated using a large language model (LLM) based on the specifications outlined in `doc/simple_requirement_document.MD`. The requirements document guided the design, structure, and features of the framework to ensure clarity, modularity, and reproducibility.

For more details, see the code and configuration files in the `src/` directory.
