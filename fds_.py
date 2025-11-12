import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from colorama import Fore, Style

# ------------------------------
# Step 1: Load the dataset
# ------------------------------
df = pd.read_csv(r"C:\Users\sss\OneDrive\Desktop\creditcard.csv")

X = df.drop(columns=["Class"])
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------
# Step 2: Priors
# ------------------------------
prior_fraud = (y_train == 1).mean()
prior_non = 1 - prior_fraud

print(Fore.CYAN + "\n" + "="*58)
print("        BAYESIAN FRAUD DETECTION SUMMARY")
print("="*58 + Style.RESET_ALL)
print(f"{'Total Transactions:':25} {len(df):>10}")
print(f"{'Fraudulent Cases:':25} {sum(y==1):>10}")
print(f"{'Non-Fraud Cases:':25} {sum(y==0):>10}")
print(f"{'P(Fraud):':25} {prior_fraud:>10.5f}")
print(f"{'P(Non-Fraud):':25} {prior_non:>10.5f}")
print(Fore.CYAN + "="*58 + Style.RESET_ALL)

# ------------------------------
# Step 3: Simple Gaussian Model
# ------------------------------
features = ["Amount", "Time"]
params = {}
for cls in [0, 1]:
    subset = X_train[y_train == cls]
    params[cls] = {f: (subset[f].mean(), subset[f].std(ddof=0)) for f in features}

def gaussian_pdf(x, mu, sigma):
    return (1 / (np.sqrt(2*np.pi)*sigma)) * np.exp(-((x - mu)**2) / (2*sigma**2))

def predict_proba(x_dict):
    score_fraud = prior_fraud
    score_non = prior_non
    for f in features:
        mu_fraud, sigma_fraud = params[1][f]
        mu_non, sigma_non = params[0][f]
        score_fraud *= gaussian_pdf(x_dict[f], mu_fraud, sigma_fraud)
        score_non *= gaussian_pdf(x_dict[f], mu_non, sigma_non)
    return score_fraud / (score_fraud + score_non)

# ------------------------------
# Step 4: Show Predictions
# ------------------------------
print(Fore.YELLOW + "\nSample Transaction Predictions:" + Style.RESET_ALL)
print("-"*58)
print(f"{'ID':<6}{'Predicted P(Fraud)':<25}{'Actual Class':<15}{'Risk Level'}")
print("-"*58)

for i in range(5):
    row = X_test.iloc[i]
    prob = predict_proba({f: row[f] for f in features})
    actual = int(y_test.iloc[i])

    # Assign fraud risk category for display
    if prob < 0.1:
        risk = Fore.GREEN + "Low" + Style.RESET_ALL
    elif prob < 0.5:
        risk = Fore.YELLOW + "Medium" + Style.RESET_ALL
    else:
        risk = Fore.RED + "High" + Style.RESET_ALL

    print(f"{i+1:<6}{prob:<25.6f}{actual:<15}{risk}")

print("-"*58)

# ------------------------------
# Step 5: Evaluate Model
# ------------------------------
threshold = 0.5
y_pred = [
    1 if predict_proba({f: row[f] for f in features}) >= threshold else 0
    for _, row in X_test.iterrows()
]
report = classification_report(y_test, y_pred, output_dict=True)

print(Fore.GREEN + "\nModel Performance Metrics:" + Style.RESET_ALL)
print("-"*58)
print(f"{'Class':<15}{'Precision':<12}{'Recall':<12}{'F1-Score':<12}{'Support'}")
print("-"*58)
print(f"{'Non-Fraud (0)':<15}{report['0']['precision']:<12.2f}{report['0']['recall']:<12.2f}{report['0']['f1-score']:<12.2f}{int(report['0']['support'])}")
print(f"{'Fraud (1)':<15}{report['1']['precision']:<12.2f}{report['1']['recall']:<12.2f}{report['1']['f1-score']:<12.2f}{int(report['1']['support'])}")
print("-"*58)

print(Fore.CYAN + "\n" + "="*58)
print("         END OF BAYESIAN MODEL REPORT")
print("="*58 + Style.RESET_ALL)
