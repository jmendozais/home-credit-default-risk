# Home Credit Default Risk ML Framework

## Project Overview
This project provides a framework for developing and evaluating machine learning models for the Home Credit Default Risk Prediction Challenge. It supports feature engineering, configurable pipelines, and comprehensive evaluation with cross-validation and ablation studies.

The best pipeline obtains a public score of 0.7795 (ROC-AUC) in the leaderboard of the Home Credit Default Risk Kaggle competition.  

## Getting Started
1. **Clone the repository and navigate to the project directory.**
2. **Set up the environment:**
   ```sh
   conda env create -f environment.yml
   conda activate home-credit-default-risk
   ```
3. **Configure the pipeline:**
   - Create a file `src/conf/config.yaml` to set data paths, feature lists, and pipeline options. Otherwise, you can use the existing config files in the same directory. 
4. **Run the framework:**
   - Model evaluation:
     ```sh
     python src/main.py --op eval --conf conf/config.yaml
     ```
   - Generate submission file:
     ```sh
     python src/main.py --op gen_sub --conf conf/config.yaml
     ```

## Usage
- **Configurable pipeline:** All major steps (feature engineering, imputation, balancing, normalization, model selection) are controlled via `config.yaml`.
- **Evaluation:** The framework reports AUC-ROC, accuracy, precision, recall, and F1-score using 3-fold cross-validation. Results are shown in tables, and ablation studies highlight the impact of each pipeline step.
- **Submission:** The full model can generate a submission file in the required format for the competition.


For more details, see the code and configuration files in the `src/` directory.
