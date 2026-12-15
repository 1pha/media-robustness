import numpy as np
from sklearn.metrics.pairwise import rbf_kernel
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr


def linear_CKA_with_nan(X, Y):
    # create mask for positions with NaN
    mask = ~(np.isnan(X) | np.isnan(Y))
    
    # apply mask to remove NaNs
    X_filtered = X[mask]
    Y_filtered = Y[mask]
    
    # return NaN if there is insufficient data
    if len(X_filtered) < 2:
        return np.nan
    
    # center the data
    X_centered = X_filtered - X_filtered.mean()
    Y_centered = Y_filtered - Y_filtered.mean()
    
    # compute CKA
    XTX = X_centered.T @ X_centered
    YTY = Y_centered.T @ Y_centered
    XTY = X_centered.T @ Y_centered
    
    hsic = np.sum(XTY * XTY)
    normalization = np.sqrt(np.sum(XTX * XTX) * np.sum(YTY * YTY))
    
    return hsic / normalization


def kernel_CKA_with_nan(X, Y, sigma=1.0):
    # create mask for positions with NaN
    mask = ~(np.isnan(X) | np.isnan(Y))
    
    # apply mask to remove NaNs
    X_filtered = X[mask].reshape(-1, 1)
    Y_filtered = Y[mask].reshape(-1, 1)
    
    # return NaN if there is insufficient data
    if len(X_filtered) < 2:
        return np.nan
    
    # compute kernels
    K = rbf_kernel(X_filtered, gamma=1/(2*sigma**2))
    L = rbf_kernel(Y_filtered, gamma=1/(2*sigma**2))
    
    # center kernel matrices
    K_centered = K - K.mean(axis=0) - K.mean(axis=1)[:, np.newaxis] + K.mean()
    L_centered = L - L.mean(axis=0) - L.mean(axis=1)[:, np.newaxis] + L.mean()
    
    # compute HSIC
    hsic = np.sum(K_centered * L_centered)
    normalization = np.sqrt(np.sum(K_centered * K_centered) * np.sum(L_centered * L_centered))
    
    return hsic / normalization


def rsa_correlation_with_nan(X, Y):
    # create mask for positions with NaN
    mask = ~(np.isnan(X) | np.isnan(Y))
    
    # apply mask to remove NaNs
    X_filtered = X[mask]
    Y_filtered = Y[mask]
    
    # return NaN if there is insufficient data (need at least 3 points for RDM)
    if len(X_filtered) < 3:
        return np.nan, np.nan
    
    # compute RDM using non-NaN data
    rdm_X = squareform(pdist(X_filtered.reshape(-1, 1), metric='euclidean'))
    rdm_Y = squareform(pdist(Y_filtered.reshape(-1, 1), metric='euclidean'))
    
    # select upper-triangular entries only
    triu_indices = np.triu_indices_from(rdm_X, k=1)
    rdm_X_vec = rdm_X[triu_indices]
    rdm_Y_vec = rdm_Y[triu_indices]
    
    # compute Spearman correlation
    corr, p = spearmanr(rdm_X_vec, rdm_Y_vec)
    return corr, p
