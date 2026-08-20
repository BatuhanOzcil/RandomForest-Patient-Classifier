# Machine Learning Disease Prediction

An end-to-end Machine Learning pipeline developed in Python to predict patient diagnoses based on structured health data.

This project demonstrates core data science competencies, including data parsing, preprocessing, feature selection, and predictive modeling using ensemble learning techniques.

## Features
* **Data Parsing & Preprocessing:** Extracts and cleans raw patient data from unstructured text files, converting it into a structured Pandas DataFrame for analysis.
* **Model Training:** Utilizes Scikit-Learn's `RandomForestClassifier` to train a robust predictive model on labeled health records.
* **Predictive Analytics:** Processes a masked test dataset to generate binary classification predictions for undiagnosed patients.
* **NumPy Integration:** Exports the final model predictions as a standardized `.npy` binary array format for automated evaluation systems.

## Tech Stack
* **Language:** Python
* **Libraries:** Pandas, NumPy, Scikit-Learn
* **Environment:** Jupyter Notebook

## Project Structure
* `Assignment.ipynb` - The main notebook containing the data processing and machine learning workflow.
* `all_info.txt` / `all_target.txt` - Raw dataset and labels (Note: Excluded from repo for data privacy).
* `*.npy` - The exported binary array containing the final predictions.
