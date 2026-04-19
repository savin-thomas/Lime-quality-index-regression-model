# -*- coding: utf-8 -*-
"""
Created on Sun Mar  1 16:31:45 2026

@author: savin
"""

import pandas as pd
import numpy as np
from sklearn import metrics
import matplotlib.pyplot as plt
import seaborn as sns
from pandas import Series



data = pd.read_excel("C:/Users/savin/OneDrive/Desktop/Ratul sir's/Lime quality index project/lime quality filtered data set.xlsx",sheet_name="Sheet1")

corr = data.corr()


#Features to drop: CaCOâ‚ƒ (%)	Moisture (%)	Avg Particle Size (mm)	Temp Profile (Â°C)	
# Retention Time (hr)	Fuel Consumption (kg)	Available CaO (%)	Reactivity (sec)


# data = data.fillna(-999)
# data.isnull().sum()

# pd.set_option('display.max_rows', None)
# (data.isnull().sum() / len(data)) * 100

# Spliting target variable and independent variables
X = data.drop(['Lime Quality Index'], axis = 1)
y = data['Lime Quality Index']

# Splitting to training and testing data

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size = 0.3, random_state = 4)

# Import library for Linear Regression
from sklearn.linear_model import LinearRegression

# Create a Linear regressor
lm = LinearRegression()

# Train the model using the training sets
lm.fit(X_train, y_train)

y_pred = lm.predict(X_train)


# Model Evaluation
print('R^2:',metrics.r2_score(y_train, y_pred))


plt.scatter(y_train, y_pred)
plt.xlabel("Lime quality index")
plt.ylabel("Predicted Lime quality index")
plt.title("Lime quality index vs Predicted Lime quality index")
plt.show()


# Checking Normality of errors
sns.distplot(y_train-y_pred)
plt.title("Histogram of Residuals")
plt.xlabel("Residuals")
plt.ylabel("Frequency")
plt.show()


y_test_pred = lm.predict(X_test)

print('R^2:', metrics.r2_score(y_test, y_test_pred))



plt.scatter(y_test, y_test_pred)
plt.xlabel("Lime quality index")
plt.ylabel("Predicted Lime quality index")
plt.title("Lime quality index vs Predicted Lime quality index")
plt.show()

# Checking Normality of errors
sns.distplot(y_test-y_test_pred)
plt.title("Histogram of Residuals")
plt.xlabel("Residuals")
plt.ylabel("Frequency")
plt.show()

# relationship between input parameters and lime qualitiy index ---------

plt.scatter(data["Kiln Feed Rate (tons/hour)"], y)
plt.xlabel("Kiln Feed Rate (tons/hour)")
plt.ylabel("Lime quality index")
plt.title("Kiln Feed Rate (tons/hour) vs Lime quality index")
plt.show()


plt.scatter(data["Kiln Temperature (Â°C)"], y)
plt.xlabel("Kiln Temperature (Â°C)")
plt.ylabel("Lime quality index")
plt.title("Kiln Temperature (Â°C) vs Lime quality index")
plt.show()


plt.scatter(data["Airflow Rate (mÂ³/min)"], y)
plt.xlabel("Airflow Rate (mÂ³/min)")
plt.ylabel("Lime quality index")
plt.title("Airflow Rate (mÂ³/min) vs Lime quality index")
plt.show()

#--------------------------------------------



print(y_pred.mean())

print(y_test_pred.mean())





