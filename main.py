import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
data=pd.read_csv("Titanic-Dataset.csv")
print(data.head())


# data visualization
sns.countplot(x='Survived', data=data)
plt.title("Survival Count")
plt.savefig("survival_count.png")
plt.show()

le=LabelEncoder()
data["Sex"]=le.fit_transform(data["Sex"])
data["Embarked"]=le.fit_transform(data["Embarked"])

data["Age"].fillna(data["Age"].mean(), inplace=True)
x=data[["Pclass","Sex","Age","SibSp","Parch","Fare","Embarked"]]
y=data["Survived"]




# print(x.isnull().sum())



x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=1)

model=LogisticRegression()
model.fit(x_train,y_train)

y_pred=model.predict(x_test)
print("the predicted output:",y_pred)

# evaluation
print("the accuracy:",accuracy_score(y_test,y_pred))
print("the confusion matrix:",confusion_matrix(y_test,y_pred))
print("classification report:",classification_report(y_test,y_pred))