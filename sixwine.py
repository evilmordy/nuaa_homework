import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

X = pd.read_csv('wine/wine.data',header=None)

def pca(X):
    X = (X-X.mean(axis = 0))/X.std(axis=0)

    X = np.array(X)
    cov = (X.T @ X)/X.shape[0]

    U,S,V = np.linalg.svd(cov)

    return U,S,V

U,S,V=pca(X)
# print(U,S,V)

def project_data(X,U,k):
    U_reduced = U[:,:k]
    return np.dot(X,U_reduced)
Z1 = project_data(X,U,2)
Z2 = project_data(X,U,3)


def recover_data(Z,U,k):
    U_reduced = U[:,:k]
    return np.dot(Z,U_reduced.T)
X_recovered = recover_data(Z1,U,2)
# print(X_recovered)

fig,ax = plt.subplots(figsize=(12,8))
ax.scatter(list(Z1[:,0]),list(Z1[:,1]))
plt.show()
print(Z1.shape)
fig = plt.figure(figsize=(12,8))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(list(Z2[:,0]), list(Z2[:,1]), list(Z2[:,2]))
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('z')
plt.show()
