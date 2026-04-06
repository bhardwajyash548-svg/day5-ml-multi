import pandas as pd
from sklearn.linear_model import LinearRegression
from sympy import true

#load data 
df = pd.read_csv("students_multi.csv")

# inputs (2 features now)
x = df[["Hours", "Sleep"]]

#output
y = df["Marks"]

#model
model = LinearRegression()
model.fit(x,y)

#user input
while true:
 Hours = float(input("enter study Hours(o to exit):"))
 if Hours == 0:
  break
Sleep = float(input("enter Sleep Hours:"))

prediction =  model.predict([[Hours, Sleep]])

print(f"expected Marks:,{prediction[0]:.2f}")

print("accuracy:",model.score(x,y))

import matplotlib.pyplot as plt

plt.scatter(df["Hours"],df["Marks"])

plt.xlabel("study Hours")
plt.ylabel("Marks")
plt.title("Hours vs Marks")
plt.show()


