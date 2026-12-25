import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import RobustScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN

# Load dataset
df = pd.read_csv(r"C:\Users\Nishka Bisht\Desktop\COLLEGE\Project\use-this-1-device-final.csv")

columns = ['AY', 'AZ', 'WX', 'WY']

data = df[columns].copy()

# Sliding window feature extraction
window = 5

features = pd.DataFrame(index=data.index)

for col in columns:

    features[col + '_std'] = (
        data[col].rolling(window).std(ddof=0)
    )

    features[col + '_max_change'] = (
        data[col].diff().abs().rolling(window - 1).max()
    )

features = features.dropna()

print(features.describe().T)

# Feature correlation analysis
plt.figure(figsize=(12, 8))

sns.heatmap(
    features.corr(),
    annot=True,
    cmap='coolwarm',
    fmt='.2f',
    vmin=-1,
    vmax=1
)

plt.title("Feature Correlation Matrix")
plt.show()

# Feature scaling
scaler = RobustScaler()

X = scaler.fit_transform(features)

# K-distance graph
min_samples = 10

neighbors = NearestNeighbors(n_neighbors=min_samples)

neighbors.fit(X)

distances, indices = neighbors.kneighbors(X)

k_distances = np.sort(distances[:, -1])

plt.figure(figsize=(12, 6))

plt.plot(k_distances)

plt.xlabel("Points sorted by distance")
plt.ylabel("10th nearest neighbour distance")
plt.title("K-Distance Graph for DBSCAN")

plt.grid(True)
plt.show()

# Distance percentiles
for p in [80, 85, 90, 95, 97, 98, 99, 100]:
    print(f"{p}th percentile: {np.percentile(k_distances, p):.4f}")

# DBSCAN implementation

eps = 2.0
min_samples = 10

dbscan = DBSCAN(
    eps=eps,
    min_samples=min_samples
)

labels = dbscan.fit_predict(X)

features['cluster'] = labels

print("\nCluster distribution:")
print(features['cluster'].value_counts())

n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

n_noise = np.sum(labels == -1)

noise_percentage = (n_noise / len(labels)) * 100

print("Number of clusters:", n_clusters)
print("Number of anomalous windows:", n_noise)
print("Noise percentage:", round(noise_percentage, 2), "%")

eps_values = [1.5, 1.8, 2.0, 2.2, 2.5, 3.0]

results = []

for e in eps_values:

    model = DBSCAN(eps=e, min_samples=10)

    predicted = model.fit_predict(X)

    clusters = len(set(predicted)) - (
        1 if -1 in predicted else 0
    )

    noise = np.sum(predicted == -1)

    results.append({
        'eps': e,
        'Clusters': clusters,
        'Noise': noise,
        'Noise Percentage': round(
            noise / len(predicted) * 100, 2
        )
    })

print(pd.DataFrame(results))

plt.figure(figsize=(12, 6))

plt.plot(k_distances, color='blue')

plt.axhline(
    y=2.0,
    color='red',
    linestyle='--',
    label='eps = 2.0'
)

plt.xlabel("Points sorted by distance")
plt.ylabel("10th nearest neighbour distance")
plt.title("K-Distance Graph for DBSCAN")

plt.legend()
plt.grid(True)
plt.show()

# Final preliminary DBSCAN model

dbscan = DBSCAN(eps=2.0, min_samples=10)

features['cluster'] = dbscan.fit_predict(X)

# Extract anomalous windows

anomalies = features[features['cluster'] == -1].copy()

print("\nAnomalous window indices:")

print(anomalies.index.tolist())

fig, axes = plt.subplots(4, 1, figsize=(18, 12),
                         sharex=True)

for i, col in enumerate(columns):

    axes[i].plot(
        data.index,
        data[col],
        color='steelblue',
        linewidth=0.8,
        label='Sensor readings'
    )

    axes[i].scatter(
        anomalies.index,
        data.loc[anomalies.index, col],
        color='red',
        s=25,
        label='Anomalous window end',
        zorder=3
    )

    axes[i].set_ylabel(col)
    axes[i].legend()
    axes[i].grid(alpha=0.3)

plt.xlabel("Sample Number")
plt.suptitle("DBSCAN Road Event Detection")
plt.tight_layout()
plt.show()

# Temporal merging

threshold = 2

anomalies['sample'] = anomalies.index

anomalies['gap'] = anomalies['sample'].diff()

anomalies['event_id'] = (
    anomalies['gap'] > threshold
).cumsum() + 1

print(anomalies[['sample', 'gap', 'event_id']])

events = anomalies.groupby('event_id').agg(

    first_flag=('sample', 'min'),
    last_flag=('sample', 'max'),

    window_count=('sample', 'size'),

    peak_AY=('AY_max_change', 'max'),
    peak_AZ=('AZ_max_change', 'max'),
    peak_WX=('WX_max_change', 'max'),
    peak_WY=('WY_max_change', 'max')

)

print(events)

print("\nTotal anomalous windows:", len(anomalies))

print("Total suspected road events:", len(events))

sampling_interval = 0.2

events['start_sample'] = events['first_flag'] - 4

events['end_sample'] = events['last_flag']

events['start_time'] = (
    events['start_sample'] * sampling_interval
)

events['end_time'] = (
    events['end_sample'] * sampling_interval
)

print(events)

events.to_csv("detected_road_events.csv")

features.to_csv("dbscan_results.csv")

features['event'] = (
    features['cluster'] == -1
).astype(int)

print(features['event'].value_counts())

features.to_csv("random_forest_dataset.csv")