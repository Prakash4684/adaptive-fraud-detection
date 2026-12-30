# Adaptive Credit Card Fraud Detection System Project

### Overview 
I will aim to create a credit card fraud detection system that is adaptive by identifying fraudulent transactions and monitoring changes in data, and subsequently adapting the system by training new data. The project will incorporate statistical drift detection and adaptive model retraining to help mainatain the predictive performance

### Problem statement
Credit card fraud happens daily, and poses a significant threat to both the consumer and the bank. Detecting these instances is challenging, as new techniques may appear, making it harder to combat this issue. This project aims to address this issue through supervised machine learning, anomaly detection, statistical drift monitoring, and simulated adaptive retraining

### Project status
Data acquisition and preparation completed.

The next stage focuses on chronological experimental
design, exploratory data analysis and feature engineering.

### Dataset
The primary dataset selected for this project is the simulated credit card transaction dataset developed for the Fraud Detection Handbook.

Source: https://github.com/Fraud-Detection-Handbook/simulated-data-raw

The synthetic nature of the dataset provides opportunities for controlled experimentation with changing fraud patterns. Findings will be interpreted within the limitations of the simulation.

## Data Preparation

- Acquired and validated 183 daily transaction files.
- Consolidated 1,754,155 transactions into a single dataset.
- Conducted structural and transaction-level data quality audits.
- Reduced estimated DataFrame memory consumption by 82.61%.
- Reduced dataset representation size by 64.75% using Parquet.
- Preserved all original transactions and variables.
- Verified the saved dataset through strict round-trip validation.

### Technologies/Libraries
- Python
- NumPy
- pandas
- Matplotlib
- Seaborn
- SciPy
- scikit-learn
- PyArrow
- JupyterLab
- Conda
- Git and GitHub

### Author

Prakash Padala
Masters student of Data Science & Statistics

This project is independent and is not affiliated with any organization. Any predictions should not be interpreted as definitive proof of fraudulent activity
