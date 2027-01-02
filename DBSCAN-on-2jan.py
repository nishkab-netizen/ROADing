import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import RobustScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.neighbors import KDTree
from sklearn.cluster import DBSCAN

# Load dataset
df = pd.read_csv(r"C:\Users\Nishka Bisht\Desktop\COLLEGE\Project\2jan-dataset-final.csv")
columns = ['AY', 'AZ', 'GX', 'GY']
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
#print(features.describe().T)

# Feature correlation analysis
'''plt.figure(figsize=(12, 8))

sns.heatmap(
    features.corr(),
    annot=True,
    cmap='coolwarm',
    fmt='.2f',
    vmin=-1,
    vmax=1
)

plt.title("Feature Correlation Matrix")
plt.show()'''

# Feature scaling - Basically this brings all the features on the same footing, ie gives them equal weightage
# so that DBSCAN can be carried out properly by incorporating all of them equally
scaler = RobustScaler()

X = scaler.fit_transform(features)

# K-distance graph
min_samples = 10
neighbors = NearestNeighbors(n_neighbors=min_samples)
neighbors.fit(X)
distances, indices = neighbors.kneighbors(X)
k_distances = np.sort(distances[:, -1])
'''
plt.figure(figsize=(12, 6))
plt.plot(k_distances)
plt.xlabel("Points sorted by distance")
plt.ylabel("10th nearest neighbour distance")
plt.title("K-Distance Graph for DBSCAN")
plt.grid(True)
plt.show()

# Distance percentiles
for p in [80, 85, 90, 95, 97, 98, 99, 100]:
    print(f"{p}th percentile: {np.percentile(k_distances, p):.4f}")'''

# DBSCAN implementation

eps = 1.46
min_samples = 10
X = np.asarray(X, dtype=np.float64)

# Construct KDTree
tree = KDTree(X)

# Calculate distance to 10th nearest neighbour
distances, _ = tree.query(X, k=min_samples)
kth_distances = distances[:, -1]
k_distances = np.sort(kth_distances)

# Function for memory-efficient DBSCAN noise detection

def dbscan_detection(X, eps, kth_distances):

    # Identify core points
    core_mask = kth_distances <= eps
    # Initially mark all points as noise
    labels = np.full(len(X), -1, dtype=int)
    # Mark core points as non-noise
    labels[core_mask] = 0

    # Identify border points
    if np.any(core_mask) and np.any(~core_mask):
        core_tree = KDTree(X[core_mask])
        non_core_indices = np.where(~core_mask)[0]
        nearest_dist, _ = core_tree.query(
            X[non_core_indices],
            k=1
        )
        border_mask = nearest_dist[:, 0] <= eps
        labels[non_core_indices[border_mask]] = 0

    return labels


# Testing different epsilon values

eps_values = [0.8, 0.9, 1.0, 1.1, 1.2,
              1.3, 1.4, 1.46, 1.5, 1.8, 2.0]

results = []

for e in eps_values:

    predicted = dbscan_detection(
        X, e, kth_distances
    )

    noise = np.sum(predicted == -1)
    normal = np.sum(predicted == 0)

    results.append({
        'eps': e,
        'Normal Windows': normal,
        'Anomalous Windows': noise,
        'Noise Percentage': round(
            noise / len(predicted) * 100, 3
        )
    })

print("\nEpsilon comparison:")
print(pd.DataFrame(results))

# K-Distance Graph

plt.figure(figsize=(12, 6))
plt.plot(k_distances, color='blue')

plt.axhline(
    y=eps,
    color='red',
    linestyle='--',
    label=f'eps = {eps}'
)

plt.xlim(int(len(k_distances) * 0.90),
         len(k_distances))

plt.ylim(0, 3)

plt.xlabel("Points sorted by distance")
plt.ylabel("10th nearest neighbour distance")
plt.title("K-Distance Graph for DBSCAN")

plt.legend()
plt.grid(True)
plt.show()


# Final preliminary DBSCAN noise detection

labels = dbscan_detection(
    X, eps, kth_distances
)
features['cluster'] = labels
print("\nLabel distribution:")
print(features['cluster'].value_counts())

n_noise = np.sum(labels == -1)

noise_percentage = (n_noise / len(labels)) * 100

print("Total windows:", len(labels))
print("Number of anomalous windows:", n_noise)
print("Number of normal windows:", len(labels) - n_noise)
print("Noise percentage:", round(noise_percentage, 3), "%")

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
    peak_WX=('GX_max_change', 'max'),
    peak_WY=('GY_max_change', 'max')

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