import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
data=pd.read_csv("sales_data.csv")
x=data[["month"]]
y=data["sales"]
model=LinearRegression()
model.fit(x,y)
new_data=pd.DataFrame({"month":[13]})
prediction=model.predict(new_data)
print("prediction for month 13:",prediction[0])
trend=model.predict(x)
plt.scatter(data["month"],data["sales"],label="real sales")
plt.plot(data["month"],trend,color="red",label="prediction line")
plt.xlabel("month")
plt.ylabel("sales")
plt.title("sales prediction")
plt.legend()
plt.show()