import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

iris_data = pd.read_csv('iris/iris.data',header=None,names=['sepal length','sepal width','petal length','petal width','type'])
iris_data = iris_data.drop('type',axis=1)
print(iris_data.shape)
print(iris_data.head(20))

#处理数据
cols = iris_data.shape[1]
rows = iris_data.shape[0]
rows1 = int(rows*0.75)
iris_temp = iris_data.copy()

means = np.array(iris_data.mean().values).reshape(1,4) #把平均值保存下来并且化为array类型
std = np.array(iris_data.std().values).reshape(1,4) #保存mean std


iris_data = (iris_data - iris_data.mean(axis=0))/iris_data.std(axis=0) #data.mean(axis=0)表示每列替换为平均值

iris_data.insert(0,'ones',1)
iris_temp.insert(0,'ones',1)


X = iris_data.loc[0:rows1, ['ones','sepal length','sepal width','petal width']]
Y = iris_data.loc[0:rows1, 'petal length']
X2 = iris_temp.loc[rows1:,['ones','sepal length','sepal width','petal width']]
Y2 = iris_temp.loc[rows1:,'petal length']

X = np.array(X.values)
Y = np.array(Y.values)
theta_begin = np.zeros(4).reshape(1,4)
print(X.shape)
print(theta_begin.shape)
print(Y.shape)

# 代价函数
def cost_function(X, Y, theta):
    inner = np.power((X @ theta.T) - Y, 2)
    return np.sum(inner) / (2 * len(X))

#梯度下降
iters = 500
cost = np.zeros(iters) #存储每一步的结果

def gradientDescent(X, y, theta, alpha, iters):
    temp = np.zeros(theta.shape)
    parameters = theta.ravel().shape[0]
    global cost

    for i in range(iters):
        error = (X @ theta.T) - y

        for j in range(parameters):
            term = np.multiply(error, X[:, j].reshape(-1, 1))
            temp[0, j] = theta[0, j] - ((alpha / len(X)) * np.sum(term))

        theta = temp.copy()
        cost[i] = cost_function(X, Y, theta)

    return theta

def theta_back(theta,means,std):
    thetaback = theta.copy()

    thetaback[0,0] = (theta[0,0]-(np.sum((means[0,:-1]*theta[0,1:])/std[0,:-1])))*std[0,-1]+means[0,-1] #目标变量也被标准化

    thetaback[0,1:] = (theta[0,1:]/std[0,:-1])*std[0,-1]
    return thetaback

def val(X,G):
    back = X @ G.T
    return back



g = gradientDescent(X, Y, theta_begin, 0.001, iters)
print(g)
gf = theta_back(g,means,std)
print(gf)
back = val(X2,gf)
print(back)
print(Y2)

fig2, ax2 = plt.subplots(figsize=(12, 8))
ax2.plot(np.arange(iters), cost, 'r')
ax2.set_xlabel('Iterations')
ax2.set_ylabel('Cost')
ax2.set_title('cost_change')
plt.show()

