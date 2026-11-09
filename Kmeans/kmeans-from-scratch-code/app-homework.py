from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt
from kmeansHomework import KMeans
import pandas as pd

centroids = [(-5, -5), (5, 5)]

cluster_std = [1, 1]

X, y = make_blobs(n_samples=100, n_features=2, centers=centroids, cluster_std=cluster_std, random_state=2)

km = KMeans(n_clusters=2, max_iter=100)

y_means = km.fit_predict(X)

plt.scatter(X[y_means==0, 0], X[y_means==0, 1], color='red')
plt.scatter(X[y_means==1, 0], X[y_means==1, 1], color='blue')
plt.show()
