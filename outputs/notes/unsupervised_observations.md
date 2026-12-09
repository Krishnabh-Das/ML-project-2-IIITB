# Unsupervised Support Analyses

- PCA needs ~24 components for 90% variance and ~29 for 95%.
- Selected clustering k=2 by silhouette score ({2: 0.11102854014417617, 3: 0.07473567194732245, 4: 0.07048037285541196, 5: 0.07145663762273854, 6: 0.07136327647475085}).
- Clusters differ in attrition rate, suggesting heterogeneous employee risk profiles.
- These methods support the supervised task (EDA / segmentation) and are not used as the final attrition classifier.
