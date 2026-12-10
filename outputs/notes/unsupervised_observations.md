# Unsupervised Support Analyses

- PCA needs ~24 components for 90% variance and ~29 for 95%.
- Selected k=2 by K-Means silhouette ({2: 0.11102854014417617, 3: 0.07473567194732245, 4: 0.07048037285541196, 5: 0.07145663762273854, 6: 0.07136327647475085}).
- Hierarchical clustering used the same k=2.
- DBSCAN eps=5.356, clusters=1, noise points=102.
- Clusters differ in attrition rate (support for workforce profiling).
- For classification, cluster indicators are fed into `cluster_features_logistic`.
