# GraphShield AI — Graph-Based Transaction Fraud Research

GraphShield AI is a research-oriented fraud analytics prototype combining tabular machine learning, transaction-network analysis and graph neural network experiments. It is designed to explore how relationships between transaction participants can complement traditional fraud classification.

## Problem
A transaction can look ordinary in isolation but become suspicious when viewed alongside repeated transfers, shared counterparties or dense interaction patterns. GraphShield explores this relational perspective using the PaySim mobile-money simulation dataset.

## Project capabilities
- Transaction-level feature preparation and exploratory analysis.
- Random Forest and XGBoost tabular model experiments.
- NetworkX graph construction and graph-statistic extraction.
- GCN and GraphSAGE model experiments.
- Community and connected-component analysis for suspicious groups.
- SHAP-based model explanation artifacts.
- FastAPI prediction service and Streamlit exploration dashboard.

## Architecture
```text
PaySim transactions
      |
Data validation and feature preparation
      |
Transaction graph + tabular features
      |                         |
Tabular ML                  GNN experiments
      |                         |
Model evaluation and exploratory explanations
                  |
           FastAPI service
                  |
          Streamlit dashboard
```

## Run locally
```bash
git clone https://github.com/sharau09/GraphShieldAI.git
cd GraphShieldAI
python -m venv .venv
```
Activate the environment and install dependencies:
```bash
pip install -r requirements.txt
python main.py
```
Start the API and dashboard in separate terminals:
```bash
uvicorn api.app:app --reload
streamlit run dashboard/app.py
```
API documentation is available at http://127.0.0.1:8000/docs when the service is running.

## Tech
Python · Pandas · NumPy · scikit-learn · XGBoost · PyTorch Geometric · NetworkX · SHAP · FastAPI · Streamlit

## Dataset
The PaySim dataset is not included. Obtain it from the [PaySim dataset page](https://www.kaggle.com/datasets/ealaxi/paysim1) and place it at the path expected by the data pipeline. Follow the dataset's license and usage terms.

## Evaluation caveats
This is not a validated fraud-screening service. The existing graph construction and customer aggregates are created before the tabular split, and the GNN uses a transductive graph with a random node split. This can leak information across evaluation boundaries and inflate reported scores. Treat metrics as exploratory. A rigorous next version should use chronological or entity-disjoint splits, build graph features using training-period data only, fit preprocessing on training folds, and evaluate on an untouched later period.

## Responsible use
Predictions are model outputs, not proof of fraud. Human investigation and appropriate governance are required before any financial action. Do not use the demo to accuse, block or penalize real people.

## Author
**Sharau Jagtap** · [GitHub](https://github.com/sharau09)
