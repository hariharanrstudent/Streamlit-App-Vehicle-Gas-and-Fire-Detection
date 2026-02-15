# Vehicle Gas and Fire Detection – Machine Learning Comparison

## 1. Problem Statement

The objective of this project is to classify vehicle safety states into four categories: NORMAL, GAS_LEAK, OVERHEAT, and FIRE using sensor-based features. The goal is to compare multiple machine learning models based on performance metrics and determine the most suitable model for accurate and efficient classification.

---

## 2. Dataset Description

The dataset consists of sensor-based and derived features used to detect gas leaks and fire-related events in vehicles.

### Input Features:

- `gas_raw` – Raw MQ2 gas sensor analog reading  
- `temp_c` – Temperature in degrees Celsius  
- `flame` – Flame detection indicator (0/1)  
- `gas_avg` – Moving average of gas readings  
- `temp_avg` – Moving average of temperature  
- `dGas` – Change in gas moving average  
- `dTemp` – Change in temperature moving average  

For model training, the following engineered features were used:

- `gas_avg`
- `temp_avg`
- `dGas`
- `dTemp`
- `flame`

### Target Variable:

- `0` – NORMAL  
- `1` – GAS_LEAK  
- `2` – OVERHEAT  
- `3` – FIRE  

The dataset is balanced across all four classes.

---

## 3. Models Used and Performance Comparison

The following six machine learning models were implemented and evaluated:

| ML Model Name            | Accuracy | AUC     | Precision | Recall | F1     | MCC     |
|--------------------------|----------|---------|-----------|--------|--------|---------|
| Logistic Regression      | 0.9983   | 1.0000  | 0.9983    | 0.9983 | 0.9983 | 0.9978  |
| Decision Tree            | 0.9983   | 0.9989  | 0.9983    | 0.9983 | 0.9983 | 0.9978  |
| KNN                      | 0.9983   | 0.9989  | 0.9983    | 0.9983 | 0.9983 | 0.9978  |
| Naive Bayes              | 0.9983   | 0.9997  | 0.9983    | 0.9983 | 0.9983 | 0.9978  |
| Random Forest (Ensemble) | 0.9983   | 1.0000  | 0.9983    | 0.9983 | 0.9983 | 0.9978  |
| XGBoost (Ensemble)       | 1.0000   | 1.0000  | 1.0000    | 1.0000 | 1.0000 | 1.0000  |

---

## 4. Observations on Model Performance


| ML Model Name            | Observation about the model performance
|--------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------| 
| Logistic Regression      | Logistic Regression achieved near-perfect classification performance due to the strong linear separability of the engineered features. It performed efficiently with minimal computational cost.                          |
| Decision Tree Classifier | The Decision Tree with a maximum depth of 3 successfully captured the threshold-based nature of the dataset. It provided high interpretability and achieved performance comparable to Logistic Regression.                |
| KNN                      | The KNN classifier performed extremely well because the dataset formed clearly separated clusters in feature space. However, it may require more computational resources during prediction.                               |
| Naive Bayes              | Gaussian Naive Bayes performed nearly as well as other models despite its independence assumptions. The strong statistical separation between classes enabled high accuracy.                                              |
| Random Forest (Ensemble) | Random Forest achieved performance similar to simpler models. While robust, its increased training time and complexity did not produce significant improvement over a single decision tree.                               |
| XGBoost (Ensemble)       | XGBoost achieved perfect classification performance by correcting minor boundary misclassifications. However, the performance gain over simpler models was marginal compared to the increase in computational complexity. |

---

## 5. Conclusion

All evaluated machine learning models achieved very high accuracy (>99.8%) on the dataset. The minimal performance difference between classical models and ensemble methods indicates that the dataset is highly separable based on engineered gas and temperature features.

Although XGBoost achieved 100% accuracy, simpler models such as Decision Tree and Logistic Regression provide nearly identical performance with lower computational cost. Therefore, for deployment in resource-constrained environments, a shallow Decision Tree is the most practical and efficient choice.
