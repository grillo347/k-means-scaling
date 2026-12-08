#Python function for k-means clustering with selectable data scaling methods (standard, robust, quantile)
#By: Esteban Alfaro
#September 2026

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, RobustScaler, QuantileTransformer, Normalizer

def kMeanSca(X, n, s, nq):
    """K-means clustering with selectable data scaling methods (standard, robust, quantile)

    input: X: data array (each column is a feature)
           n: number of clusters
           s: 1 if data follows normal distribution and scaling is required (StandardScaler)
              2 if data follows a not normal distribution is scaling is required (RobustScaler)
              3 if data follows a not normal distribution is scaling is required (QuantileTransformer)
          nq: in case QuantileTransformer scaling is required, then nq should to be a positive integer. If QuatileTransformer is not required, then nq=0
              
    output: cluster identification for each point
    """

    if s==1:
        scalador = StandardScaler()
        X_scaled = scalador.fit_transform(X)
    
    elif s==2:
        scalador = RobustScaler()
        X_scaled = scalador.fit_transform(X)
        
    elif s==3:
        scalador = QuantileTransformer(n_quantiles=nq)
        X_scaled = scalador.fit_transform(X)
        
    kmeans = KMeans(n_clusters = n, random_state=0, n_init="auto")
    kmeans.fit(X_scaled)
    labels = kmeans.labels_
    centers = scalador.inverse_transform(kmeans.cluster_centers_)

    return labels
