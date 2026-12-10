
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Features: [monthly spending, monthly purchases]
customers = [
    [100, 2],
    [120, 3],
    [950, 18],
    [1100, 20],
    [450, 9],
    [500, 10],
    [150, 3],
    [1000, 19],
    [480, 8]
]

# Normalize feature scales
scaler = StandardScaler()
X = scaler.fit_transform(customers)

# Find three clusters
model = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

model.fit(X)

for customer, cluster in zip(customers, model.labels_):
    print(f"{customer} -> Cluster {cluster}")

# Assign a new customer to a cluster
new_customer = scaler.transform([[1050, 21]])

print("New customer cluster:",
      model.predict(new_customer))
