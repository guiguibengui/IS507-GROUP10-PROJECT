IS507 Final Project
Group 10 | Haijing and Jack
University of Illinois Urbana-Champaign

## Project Overview

This project investigates whether historical player performance
from the previous five competitive VALORANT matches can help
estimate the probability of winning the next match.

The dataset contains 400 player-match records from 40 players
across eight competitive ranks, resulting in 200 prediction
observations.

## Repository Files

- `final_project.py`: Complete analysis and modeling pipeline.
- `507 DATASET.xlsx`: Original dataset.
- `requirements.txt`: Required Python dependencies.

## How to Run

1. Clone or download this repository.
2. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the Python script:

   ```bash
   python final_project.py
   ```

Keep the original Excel dataset in the same directory as the
Python script, including its cell fill colors.

## Experimental Setup

- Player-level rank-stratified 60/20/20 data split.
- Fixed random seed: 42.
- Baselines: Constant Probability and Recent Win Rate.
- Primary model: Logistic Regression (C = 0.01).
- Comparison model: Decision Tree (max_depth = 1).
- Evaluation metrics: Log Loss, Accuracy, and ROC-AUC.

## Test Results

| Model | Log Loss | Accuracy | ROC-AUC |
|---|---:|---:|---:|
| Constant Probability | 0.6920 | 0.5250 | 0.5000 |
| Recent Win Rate | 0.6905 | 0.5250 | 0.5175 |
| Logistic Regression | 0.6827 | 0.6000 | 0.5439 |
| Decision Tree | 0.7235 | 0.5250 | 0.5175 |

## Reproducibility

The script prints data validation checks, hyperparameter tuning
results, and evaluation metrics, and displays 14 figures.

All five assertion-based validation checks passed. The final
script was rerun after code cleanup, reproducing the original
experimental results in the development environment.

## Data Source

[VALORANT Tracker](https://tracker.gg/valorant)
