import pandas as pd
import numpy as numpy
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.metrics import accuracy_score
import pickle

#load dataset
df=pd.read_csv('heart.csv')

print(df.head())
print(df.shape)
print(df.columns)

print("\nMissing values:")
print(df.isnull().sum())
print("\nTarget distribution:")
print(df['target'].value_counts())

X=df.drop('target',axis=1)
y=df['target']

#split datset 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#random forest
rf=RandomForestClassifier(n_estimators=100,random_state=42)
rf.fit(X_train,y_train)

#gradient boosting
gb=GradientBoostingClassifier(n_estimators=100,random_state=42)
gb.fit(X_train,y_train)

#accuracy
rf_acc=accuracy_score(y_test,rf.predict(X_test))
gb_acc=accuracy_score(y_test,gb.predict(X_test))

print(f"\n Random Forest Accuracy: {rf_acc*100:.2f}%")
print(f"\n Gradient Boosting Accuracy: {gb_acc*100:.2f}%")

#To save model
with open('model.pkl', 'wb') as f:
    pickle.dump(rf, f)

print("\nModel saved successfully!")
