import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy import optimize as opt

cols_name = ['ID','MorB']
cols_name.extend([f'{i}' for i in range(30)])

data = pd.read_csv('breast+cancer+wisconsin+diagnostic/wdbc.data',header=None,names=cols_name
)

noise = np.random.randn(data.shape[0],30)

data['result'] = data['MorB'] == 'M'
data = data.drop(['ID','MorB'],axis = 1)

data.iloc[:, 0:30] += noise

means = np.array(data.iloc[:,0:30].mean().values).reshape(1,30)
std = np.array(data.iloc[:,0:30].std().values).reshape(1,30)

data.iloc[:,0:30] = (data.iloc[:,0:30] - data.iloc[:,0:30].mean(axis=0))/data.iloc[:,0:30].std(axis=0) #data.mean(axis=0)表示每列替换为平均值

data.insert(0, 'Ones', 1)
temp = data.copy()

rows = data.shape[0]
cols = data.shape[1]
rows1 = int(rows*0.7)

data_train = data.loc[:rows1,:]
data_val = data.loc[rows1:,:]

positive = data_train.loc[data['result'].isin([1]),:]
negative = data_train.loc[data['result'].isin([0]),:]



cols = data_train.shape[1]
X = data_train.iloc[:, 0:cols - 1]  # X是所有行去掉最后一列
Y = data_train.iloc[:, cols - 1:cols]
X = np.array(X.values)
Y = np.array(Y.values).reshape(-1,1)



theta_begin = np.zeros(31)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def cost_function(theta,x,y):
    theta = theta.reshape(1, -1)
    f = sigmoid(x @ theta.T)
    term1 = y * np.log(f)
    term2 = (1 - y) * np.log(1 - f)
    cost = -np.mean(term1 + term2)
    return cost

def gradient(theta, x, y):
    theta = theta.reshape(-1, 1)
    h = sigmoid(x @ theta)
    error = h - y.reshape(-1, 1)
    grad = (x.T @ error) / len(y)
    return grad.ravel()

loss_h = []

def log_loss_callback(params):
    loss_h.append(cost_function(params, X, Y))


# 使用优化算法求解最优参数
result = opt.fmin_tnc(func=cost_function, x0=theta_begin, fprime=gradient, args=(X, Y),callback=log_loss_callback)
optimal_theta = result[0]
print(f'Optimal theta: {optimal_theta}')

# 计算最优参数下的代价
final_cost = cost_function(optimal_theta, X, Y)
print(f'Final cost: {final_cost}')

plt.figure(figsize=(10, 6))
plt.plot(loss_h, label='Loss')
plt.xlabel('Iterations')
plt.ylabel('Loss')
plt.title('Log Loss Function Convergence')
plt.legend()
plt.show()