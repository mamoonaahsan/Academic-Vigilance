
"Academic Vigilance" 

"""LIBRARIES""" 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Linear Regression
from sklearn.linear_model import LinearRegression

# Logistic Regression
from sklearn.linear_model import LogisticRegression

# Random Forest
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import plot_tree

#k mean clustering
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Train-test split & metrics
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, confusion_matrix,mean_squared_error, classification_report, accuracy_score,silhouette_score

"""DATASET LOADING"""
path=r"C:\Users\Hp\OneDrive\Desktop\Academic Vigilance\academic_vigilance.csv"
data = pd.read_csv(path)
print(data.head())
print(data.tail())

"""LABEL ENCODER"""

le = LabelEncoder()
data['Cheating_Type_Encoded'] = le.fit_transform(data['Cheating_Type'])

data['Change_Count_Category'] = data['Answer_Change_Count'].astype(str)

le_rf = LabelEncoder()
data['Change_Count_Encoded'] = le_rf.fit_transform(data['Change_Count_Category'])

""" Features"""

feature_cols = [ 'Answer_Similarity', 'Seat_Distance','Response_Consistency', 'Final_Marks']
X = data[feature_cols]

# Targets
y_marks = data['Time_Per_Question']           # Linear Regression target (numeric)
y_label = data['Change_Count_Encoded']           #Random Forest
y_lo = data['Late_Submission_Flag']                  # Logistic Regression target (binary)
X_cluster = data[['Answer_Similarity','Seat_Distance','Response_Consistency']]

"""TRAIN-TEST SPLIT / SCALING"""

# Linear Regression
X_train_lr, X_test_lr, y_train_lr, y_test_lr = train_test_split(X, y_marks, test_size=0.2, random_state=42)

# Logistic Regression
X_train_log, X_test_log, y_train_log, y_test_log = train_test_split(X, y_lo, test_size=0.2, random_state=42)

# Random Forest
X_train_rf, X_test_rf, y_train_rf, y_test_rf = train_test_split(X, y_label, test_size=0.2, random_state=42)


#kmeans
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cluster)
kmeans = KMeans(n_clusters=3, random_state=42)

""" MODEL FITTING"""

# Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(X_train_lr, y_train_lr)

#logistics Regression
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train_log, y_train_log)

#Random Forest
rf_clf = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=None)
rf_clf.fit(X_train_rf, y_train_rf)

"""PREDICTION"""

y_pred_lr = lin_reg.predict(X_test_lr)   #Linear regression
y_pred_log = log_reg.predict(X_test_log) #Logistic regression
y_pred_rf = rf_clf.predict(X_test_rf)    #Random forest
data['Cluster'] = kmeans.fit_predict(X_scaled)

print(y_pred_lr)
print(y_pred_log)
print(y_pred_rf)
print(data[['Student_ID', 'Cluster']].head(50))

"""EVALUATION"""

# Linear Regression
r2_lr = r2_score(y_test_lr, y_pred_lr)
print("Linear Regression R² Score:", r2_lr)

# Logistic Regression
cm_log = confusion_matrix(y_test_log, y_pred_log)
acc_log = accuracy_score(y_test_log, y_pred_log)
print("\nLogistic Regression Confusion Matrix:\n", cm_log)
print("Accuracy:", acc_log)
print("Classification Report:\n", classification_report(y_test_log, y_pred_log))

# Random Forest
cm_rf = confusion_matrix(y_test_rf, y_pred_rf)
acc_rf = accuracy_score(y_test_rf, y_pred_rf)
print("\nRandom Forest Confusion Matrix:\n", cm_rf)
print("Accuracy:", acc_rf)
print("Classification Report:\n", classification_report(y_test_rf, y_pred_rf))

sil_score = silhouette_score(X_scaled, data['Cluster'])
print("Silhouette Score:", sil_score)

"""loss"""

#Loss Data Comparison

# Linear Regression Loss
mse_lr = mean_squared_error(y_test_lr, y_pred_lr)
# Logistic Regression Error
error_log = 1 - acc_log
# Random Forest Error
error_rf = 1 - acc_rf
loss_dict = {
    "Linear Regression (MSE)": mse_lr,
    "Logistic Regression (Error)": error_log,
    "Random Forest (Error)": error_rf
}
print(loss_dict)

# Accuracy Comparison
accuracy_dict = {
    "Linear Regression (R²)": r2_lr,
    "Logistic Regression": acc_log,
    "Random Forest": acc_rf
}
print(accuracy_dict)

"""PLOTTING"""

#overall data loss comparison
plt.figure(figsize=(8,5))
sns.barplot(x=list(loss_dict.keys()), y=list(loss_dict.values()))
plt.title("Overall Loss/Error Comparison")
plt.ylabel("Loss / Error")
plt.show()

#accuracy comparison graph
plt.figure(figsize=(8,5))
sns.barplot(x=list(accuracy_dict.keys()), y=list(accuracy_dict.values()))
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy / R²")
plt.ylim(0,1)
plt.show()

# Linear Regression: Actual vs Predicted Marks
plt.figure(figsize=(6,6))
plt.scatter(y_test_lr, y_pred_lr, color='purple')
plt.plot([y_test_lr.min(), y_test_lr.max()], [y_test_lr.min(), y_test_lr.max()], 'r--')
plt.xlabel("Actual Time Per Question")
plt.ylabel("Predicted Time Per Question")

plt.title("Linear Regression: Actual vs Predicted Marks")
plt.show()

# Logistic Regression Feature Importance
importance = np.mean(np.abs(log_reg.coef_), axis=0)

plt.figure(figsize=(8,5))
sns.barplot(x=importance, y=feature_cols)
plt.title("Logistic Regression Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.show()

#Random forest
plt.figure(figsize=(25,10))
plot_tree(rf_clf.estimators_[0],
          feature_names=feature_cols,
          filled=True,
          impurity=False,
          rounded=True)
plt.show()

#importance
importances = rf_clf.feature_importances_

plt.figure(figsize=(8,5))
sns.barplot(x=importances, y=feature_cols)
plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")

plt.show()
data['Cheating_Risk'] = rf_clf.predict_proba(X)[:,1]
data[['Student_ID','Cheating_Risk']].head(250).tail(250)

plt.figure(figsize=(10,6))
sns.scatterplot(
    x=data['Answer_Similarity'],
    y=data['Time_Per_Question'],
    hue=data['Cluster'],
    palette='Set2',
    s=100
)
plt.xlabel("Answer Similarity")
plt.ylabel("Time Per Question")
plt.title("K-Means Clustering of Students")
plt.legend(title="Cluster")
plt.show()