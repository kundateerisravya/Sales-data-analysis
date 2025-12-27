import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from io import StringIO
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
data = StringIO("""
Order ID,Date,Product,Category,Quantity,Price,City
1001,2024-01-05,Laptop,Electronics,2,50000,Delhi
1002,2024-01-06,Mobile,Electronics,3,20000,Mumbai
1003,2024-01-07,Headphones,Accessories,5,2000,Bangalore
1004,2024-02-02,Laptop,Electronics,1,50000,Delhi
1005,2024-02-10,Mobile,Electronics,2,20000,Chennai
1006,2024-03-15,Keyboard,Accessories,4,1500,Mumbai
1007,2024-03-20,Mouse,Accessories,6,800,Bangalore
1008,2024-03-25,Tablet,Electronics,2,30000,Delhi
""")

df = pd.read_csv(data)

print("===== RAW DATA =====")
display(df)
df.columns = (
    df.columns
      .str.strip()
      .str.lower()
      .str.replace(" ", "_")
)

print("===== NORMALIZED COLUMNS =====")
print(df.columns.tolist())
df['date'] = pd.to_datetime(df['date'])
df.drop_duplicates(inplace=True)
df.fillna(0, inplace=True)
df['total_sales'] = df['quantity'] * df['price']
df['month'] = df['date'].dt.month
df['year'] = df['date'].dt.year
df['day'] = df['date'].dt.day

print("===== DATA AFTER FEATURE ENGINEERING =====")
display(df.head())
total_revenue = df['total_sales'].sum()
average_order_value = df['total_sales'].mean()
total_orders = df['order_id'].nunique()

print("\n===== BUSINESS KPIs =====")
print("Total Revenue:", total_revenue)
print("Average Order Value:", round(average_order_value, 2))
print("Total Orders:", total_orders)
product_sales = df.groupby('product')['total_sales'].sum().sort_values(ascending=False)
city_sales = df.groupby('city')['total_sales'].sum().sort_values(ascending=False)
monthly_sales = df.groupby('month')['total_sales'].sum()
plt.figure(figsize=(8,5))
plt.plot(monthly_sales.index, monthly_sales.values, marker='o')
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.grid(True)
plt.show()
plt.figure(figsize=(8,5))
sns.barplot(x=product_sales.index, y=product_sales.values)
plt.title("Top Selling Products")
plt.xticks(rotation=45)
plt.show()
plt.figure(figsize=(8,5))
sns.barplot(x=city_sales.index, y=city_sales.values)
plt.title("City-wise Sales")
plt.show()
plt.figure(figsize=(6,4))
sns.histplot(df['total_sales'], bins=10, kde=True)
plt.title("Sales Distribution")
plt.show()
X = df[['quantity', 'price', 'month']]
y = df['total_sales']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n===== MODEL PERFORMANCE =====")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)
future_prediction = model.predict([[5, 20000, 4]])
print("\nPredicted Sales for Quantity=5, Price=20000, Month=4:")
print(round(future_prediction[0], 2))
print("\n===== FINAL INSIGHTS =====")
print("Best Selling Product:", product_sales.idxmax())
print("Top City by Sales:", city_sales.idxmax())
print("Best Month:", monthly_sales.idxmax())

print("\n✅ ADVANCED SALES DATA ANALYSIS COMPLETED SUCCESSFULLY")
