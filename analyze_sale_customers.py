import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
matplotlib.use('TkAgg')


#read file
cols = ["CustomerKey", "CustomerName", "Year", "TotalSales"]
df = pd.read_csv("results.csv", names=cols)

df['Year'] = df['Year'].astype(int)
df = df.sort_values(["CustomerKey", "Year"])

y= df.groupby(["CustomerKey", "Year"])['TotalSales'].sum().reset_index(name='yearly_sales')
y['pct_change'] = y.groupby('CustomerKey')['yearly_sales'].pct_change() * 100

yearly = df.groupby("Year", as_index=False)["TotalSales"].sum()
yearly["YoY_pct_all"] = yearly["TotalSales"].pct_change() * 100

#plot totalsale for every customer
# for key, group in y.groupby("CustomerKey"):
#     plt.figure(figsize=(8,4))
#     plt.plot(group['Year'], group['yearly_sales'], marker='o')
#     plt.title(f"Total Sales per Year for Customer {key}")
#     plt.xlabel("Year")
#     plt.ylabel("Total Sales")
#     plt.grid(True, alpha=0.3)
#     plt.show()

#plot whole sale
# plt.figure(figsize=(8,4))
# plt.plot(yearly['Year'], yearly['YoY_pct_all'], marker='o')
# plt.title("Total Sales per Year")
# plt.xlabel("Year")
# plt.ylabel("Total Sales")
# plt.grid(True, alpha=0.3)
# plt.show()

yearly = yearly.dropna(subset=['YoY_pct_all'])
X = yearly[['Year']]
y = yearly['TotalSales']

#teach and predict
model = LinearRegression()
model.fit(X, y)
next_year = [[yearly['Year'].max() + 1]]
y_pred = model.predict(next_year)
print(model.predict(next_year))






