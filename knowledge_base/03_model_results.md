# Models and results

## Algorithms evaluated
Eight algorithms were compared: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, AdaBoost, XGBoost, LightGBM and CatBoost. Each was tuned with a randomised search of 15 hyper-parameter settings and 5-fold cross-validation on the 5,634 training customers, then checked once on the same held-out 1,409 test customers.

## How the model is chosen
The winner is the model with the highest 5-fold cross-validated ROC-AUC on the training set, so the test set is never used to pick the model. The first version picked the model on the test set, which leaks information and makes the test score look better than it is.

## Why ROC-AUC is used to choose the model
Only about 26% of customers churn, so a model that predicts "stays" for everyone is already 73% accurate. ROC-AUC measures how well the model ranks churners above non-churners at every threshold, so it is used to pick the winner. Accuracy, precision, recall, F1 and the Brier score are reported as well.

## Best model
The selected model is CatBoost with a cross-validated ROC-AUC of 0.850 and a test ROC-AUC of 0.846. At the tuned decision threshold of 0.34 it has recall 72%, precision 56%, F1 0.63 and accuracy 77.8% on the test set. The Brier score is 0.135.

## Decision threshold
The default threshold of 0.5 only catches about half of the churners because churn is the minority class. The threshold that maximises F1 on out-of-fold predictions of the training set is 0.34. It raises recall from 52% to 72% and F1 from 0.59 to 0.63, at the cost of accuracy falling from 80.6% to 77.8%.

## Full comparison (CV ROC-AUC, test ROC-AUC)
- CatBoost: 0.850, 0.846
- AdaBoost: 0.849, 0.843
- XGBoost: 0.849, 0.847
- Gradient Boosting: 0.849, 0.847
- LightGBM: 0.849, 0.848
- Random Forest: 0.848, 0.845
- Logistic Regression: 0.847, 0.846
- Decision Tree: 0.834, 0.828

## Interpreting the results
The top seven models are within 0.003 cross-validated ROC-AUC of each other, so features and the threshold matter more than the algorithm. Calling the riskiest 20% of customers reaches 51% of all churners, and the riskiest 40% reaches 79%.

## Confusion matrix of the selected model
At the 0.34 threshold, on 1,409 test customers: 827 true negatives, 208 false positives, 105 false negatives and 269 true positives. The model catches 269 of the 374 churners.

## Engineered features
Six features are added inside the saved preprocessing pipeline: the number of protection and support add-ons, the number of streaming services, average monthly spend (TotalCharges divided by tenure), how much the current bill is above that average, an autopay flag and a new-customer flag (tenure of 6 months or less).
