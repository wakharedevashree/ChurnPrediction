import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

# Load dataset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Preprocessing
df = df.drop(columns=["customerID"])
df["TotalCharges"] = df["TotalCharges"].replace(" ", "0.0").astype(float)
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# Encode categorical features
encoders = {}
for col in df.select_dtypes(include="object").columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# Split
X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# SMOTE
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train_smote, y_train_smote)

# SAVE MODEL
model_data = {
    "model": model,
    "features_names": X.columns.tolist()
}

with open("customer_churn_model.pkl", "wb") as f:
    pickle.dump(model_data, f)

# SAVE ENCODERS
with open("encoders.pkl", "wb") as f:
    pickle.dump(encoders, f)

print("✅ Model and encoders saved successfully!")
