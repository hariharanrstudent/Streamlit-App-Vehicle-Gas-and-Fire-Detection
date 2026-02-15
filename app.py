import streamlit as st
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef, roc_auc_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

st.title("Vehicle Gas and Fire Detection")

# Load model
model = joblib.load("models/decision_tree_classifier.pkl")


# File uploader
dataset_file = st.file_uploader("Vehicle Gas and Fire Detection", type=["csv"])

if dataset_file:
    dataset = pd.read_csv(dataset_file)

    st.subheader("Dataset Preview")
    st.dataframe(dataset.head())

    # Ensuring the presence of predictors
    if 'gas_avg' in dataset.columns and 'temp_avg' in dataset.columns and 'flame' in dataset.columns and 'dGas' in dataset.columns and 'dTemp' in dataset.columns:
        # Select one in given models
        selected_model = st.selectbox(
            "Select the Desired Machine Learning Model",
            [
                'Select Model',
                'Logistic Regression',
                'Decision Tree',
                'KNN',
                'Naive Bayes',
                'Random Forest',
                'XGBoost'
            ]
        )

        # getting the predictors and classes
        x_test = dataset[[ 'flame', 'gas_avg', 'temp_avg', 'dGas', 'dTemp']]
        y_test = dataset['label']

        # getting the model info
        model = None
        if selected_model == 'Logistic Regression':
            model = joblib.load("models/logistic_regression.pkl")
        elif selected_model == 'Decision Tree':
            model = joblib.load("models/decision_tree_classifier.pkl")
        elif selected_model == 'KNN':
            model = joblib.load("models/knn_classifier.pkl")
        elif selected_model == 'Naive Bayes':
            model = joblib.load("models/naive_bayes_classifier.pkl")
        elif selected_model == 'Random Forest':
            model = joblib.load("models/random_forest_classifier.pkl")
        elif selected_model == 'XGBoost':
            model = joblib.load("models/xgboost_classifier.pkl")
        else:
            st.warning("Please select the model")

        if model:
            y_predicted = model.predict(x_test)
            y_probability = model.predict_proba(x_test)

            # Evaluating and showing the model performance
            st.subheader(f"Model Evaluation Metrics - {selected_model}")

            accuracy = accuracy_score(y_test, y_predicted)
            precision = precision_score(y_test, y_predicted, average='macro')
            recall = recall_score(y_test, y_predicted, average='macro')
            f1_score = f1_score(y_test, y_predicted, average='macro')
            matthews_coeff = matthews_corrcoef(y_test, y_predicted)
            auc_score = roc_auc_score(y_test, y_probability, multi_class='ovr')
            report = classification_report(y_test, y_predicted, output_dict=True)
            conf_matrix = confusion_matrix(y_test, y_predicted)

            column1, column2 = st.columns(2)
            column1.metric("Accuracy", f"{accuracy:.4f}")
            column2.metric("Precision", f"{precision:.4f}")

            column3, column4 = st.columns(2)
            column3.metric("Recall", f"{recall:.4f}")
            column4.metric("F1 Score", f"{f1_score:.4f}")

            column5, column6 = st.columns(2)
            column5.metric("MCC", f"{matthews_coeff:.4f}")
            column6.metric("ROC AUC", f"{auc_score:.4f}")

            # Classification Report
            st.subheader("Classification Report")
            st.dataframe(pd.DataFrame(report).transpose())

            # Confusion Matrix
            fig, ax = plt.subplots()

            class_labels = ["NORMAL", "GAS_LEAK", "OVERHEAT", "FIRE"]
            sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False, xticklabels=class_labels, yticklabels=class_labels,)
            ax.set_xlabel("Predicted Label")
            ax.set_ylabel("True Label")
            ax.set_title("Confusion Matrix")

            st.pyplot(fig)

    else:
        st.warning("Please ensure the uploaded CSV file has gas_avg, temp_avg, flame, dGas and dTemp columns in it")

else:
    st.warning("Please upload the vehicle Gas and Fire Detection Dataset to proceed")
