# Models and results

## Algorithms evaluated
Eight algorithms were compared: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, AdaBoost, XGBoost, LightGBM and CatBoost. Each was trained on 5,634 customers and evaluated on the same held-out 1,409 customers.

## Why ROC-AUC is used to choose the model
Only about 26% of customers churn, so a model that predicts "stays" for everyone is already 73% accurate. ROC-AUC measures how well the model ranks churners above non-churners at every threshold, so it is used to pick the winner. Accuracy, precision, recall and F1 are reported as well.

## Best model
The selected model is LightGBM with ROC-AUC 0.844, accuracy 80.2%, precision 0.66, recall 0.51 and F1 0.58 on the test set.

## Full comparison (ROC-AUC, accuracy, F1)
- LightGBM: 0.844, 80.2%, 0.58
- XGBoost: 0.844, 80.1%, 0.58
- Gradient Boosting: 0.843, 80.6%, 0.59
- AdaBoost: 0.843, 80.2%, 0.59
- Random Forest: 0.842, 80.0%, 0.58
- Logistic Regression: 0.842, 80.6%, 0.60
- CatBoost: 0.840, 79.6%, 0.58
- Decision Tree: 0.835, 79.3%, 0.57

## Interpreting the results
The top six models are within 0.002 ROC-AUC of each other, so features matter more than the algorithm. Logistic Regression is a good, more explainable alternative. At the default 0.5 threshold the model catches about half of the churners (recall 0.51), and about 2 in 3 flagged customers really leave (precision 0.66). Lowering the threshold catches more churners at the cost of more false alarms.

## Confusion matrix of the selected model
On 1,409 test customers: 938 true negatives, 97 false positives, 182 false negatives and 192 true positives.
