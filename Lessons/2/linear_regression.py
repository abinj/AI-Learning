
from sklearn.linear_model import LinearRegression

# Features: house area
X = [
    [1000, 1],
    [1500, 1],
    [2000, 2],
    [2500, 2],
    [3000, 3]
]

# Labels: actual house prices
y = [
    220000,
    330000,
    440000,
    550000,
    660000
]

# 1. Create an untrained model
model = LinearRegression()

# 2. Learn parameters from training data
model.fit(X, y)

# 3. Inspect learned parameters
print("Weight:", model.coef_)
print("Bias:", model.intercept_)

# 4. Perform inference on new data
prediction = model.predict([[1750, 3]])

print("Predicted price:", prediction[0])
