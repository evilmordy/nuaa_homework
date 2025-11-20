import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

# 我不想再思考变量名了，能看就看吧
class NN:   
    def __init__(self, put=13, l1_neu=128, l2_neu=64, xl_neu=1, lr=0.001):
        self.lr = lr
        self.w1 = np.random.randn(put, l1_neu) * np.sqrt(2.0 / put)
        self.b1 = np.zeros((1, l1_neu))
        self.w2 = np.random.randn(l1_neu, l2_neu) * np.sqrt(2.0 / l1_neu)
        self.b2 = np.zeros((1, l2_neu))
        self.w3 = np.random.randn(l2_neu, xl_neu) * np.sqrt(2.0 / l2_neu)
        self.b3 = np.zeros((1, xl_neu))
        self.xun_sun = []
        self.yd_sun = []
    def relu(self, x):
        return np.maximum(0, x)
    
    def relu_dao(self, x):
        return (x > 0).astype(float)
    
    def qian_xiang(self, x):
        self.z1 = np.dot(x, self.w1) + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = np.dot(self.a1, self.w2) + self.b2
        self.a2 = self.relu(self.z2)
        self.z3 = np.dot(self.a2, self.w3) + self.b3
        self.yc = self.z3
        
        return self.yc
    
    def fan_xiang(self, x, y):
        m = x.shape[0]

        dz3 = self.yc - y
        dw3 = np.dot(self.a2.T, dz3) / m
        db3 = np.sum(dz3, axis=0, keepdims=True) / m
        
        
        da2 = np.dot(dz3, self.w3.T)
        dz2 = da2 * self.relu_dao(self.z2)
        dw2 = np.dot(self.a1.T, dz2) / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m
        
        da1 = np.dot(dz2, self.w2.T)
        dz1 = da1 * self.relu_dao(self.z1)
        dw1 = np.dot(x.T, dz1) / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m
        
        # 更新权重（梯度下降）
        self.w1 -= self.lr * dw1
        self.b1 -= self.lr * db1
        self.w2 -= self.lr * dw2
        self.b2 -= self.lr * db2
        self.w3 -= self.lr * dw3
        self.b3 -= self.lr * db3
    
    def train(self, x_xun, y_xun, x_ce, y_ce, hui_he=100):
        for hui in range(hui_he):
            yc_xun = self.qian_xiang(x_xun)
            
            xun_sun = np.mean((yc_xun - y_xun) ** 2)
            self.xun_sun.append(xun_sun)
            
            self.fan_xiang(x_xun, y_xun)

            yc_ce = self.qian_xiang(x_ce)
            yd_sun = np.mean((yc_ce - y_ce) ** 2)
            self.yd_sun.append(yd_sun)
            
            if (hui + 1) % 20 == 0:
                print(f"轮次 {hui+1}/{hui_he} - 训练损失: {xun_sun:.4f}, 验证损失: {yd_sun:.4f}")
    
    def predict(self, x):
        return self.qian_xiang(x)
    
    def evaluate(self, y_zhen, y_yc):
        mse = np.mean((y_zhen - y_yc) ** 2)
        rmse = np.sqrt(mse)
        
        ss_res = np.sum((y_zhen - y_yc) ** 2)
        ss_tot = np.sum((y_zhen - np.mean(y_zhen)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        
        return mse, rmse, r2


def load(path):
    d = pd.read_csv(path)
    b = 0.8
    f = int(d.shape[0] * b)
    m = d[:f]
    max = m.max(axis=0)
    min = m.min(axis=0)
    dd = (d - min) / (max - min)
    dd = np.array(dd)
    x_tra = dd[:f, :-1]
    y_tra = dd[:f, -1:]
    x_test = dd[f:, :-1]
    y_test = dd[f:, -1:]
    
    return x_tra, y_tra, x_test, y_test, min, max


def draw(wang_luo):
    fig, ax = plt.subplots(figsize=(10, 5))
    
    ax.plot(wang_luo.xun_sun, label='训练损失', linewidth=2)
    ax.plot(wang_luo.yd_sun, label='验证损失', linewidth=2)
    ax.set_xlabel('训练轮次', fontsize=11)
    ax.set_ylabel('损失值 (MSE)', fontsize=11)
    ax.set_title('神经网络训练过程', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('f:\\pycharm\\vision\\homework\\pic\\four_training.png', dpi=150)
    print("训练过程图已保存到: pic/four_training.png")
    plt.show()





def main():
   
    x_tra, y_tra, x_test, y_test, min, max = load('BostonHousing.csv')
    
    
    
    wang_luo = NN(put=13, l1_neu=128, l2_neu=64, xl_neu=1, lr=0.001)
    wang_luo.train(x_tra, y_tra, x_test, y_test, hui_he=200)
    
    # 3. 评估模型
    y_pred_tra = wang_luo.predict(x_tra)
    y_pred_test = wang_luo.predict(x_test)

    mse, rmse, r2 = wang_luo.evaluate(y_test, y_pred_test)
    print([mse,rmse,r2])

    Path('f:\\pycharm\\vision\\homework\\pic').mkdir(parents=True, exist_ok=True)
    
    draw(wang_luo)


if __name__ == '__main__':
    main()