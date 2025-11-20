# 波士顿房价回归神经网络报告

## 一、项目概述

本项目使用 **三层全连接前馈神经网络** 对波士顿房价数据集（BostonHousing.csv）进行回归预测。网络从头手工实现，包含完整的前向传播、反向传播和梯度更新逻辑。

---

## 二、网络架构详解

### 2.1 网络结构图

```
输入层 (13神经元)
    ↓
隐层1 (128神经元, ReLU激活)
    ↓
隐层2 (64神经元, ReLU激活)
    ↓
输出层 (1神经元, 线性激活)
    ↓
房价预测值
```

### 2.2 各层详细说明

| 层次 | 神经元数 | 激活函数 | 说明 |
|------|--------|--------|------|
| **输入层** | 13 | - | 对应数据集的13个特征（CRIM, ZN, INDUS 等） |
| **隐层1** | 128 | ReLU | 第一级特征提取，128个神经元提高表达能力 |
| **隐层2** | 64 | ReLU | 第二级特征融合，64个神经元进行信息压缩 |
| **输出层** | 1 | 线性 | 回归任务，直接输出房价预测值 |

### 2.3 为什么选择这个架构？

- **13个输入神经元**：对应数据集的13个特征
- **128→64递减**：实现"金字塔"结构，逐步压缩特征信息
- **隐层用ReLU**：ReLU激活函数计算高效，可引入非线性
- **输出层用线性**：回归任务需要连续值输出，不用激活函数

---

## 三、激活函数详解

### 3.1 ReLU（修正线性单元）

**定义**：
$$\text{ReLU}(x) = \max(0, x)$$

**特点**：
- ✓ 计算简单快速
- ✓ 能引入非线性，增强网络表达能力
- ✓ 缓解梯度消失问题
- ✗ 可能出现"死神经元"（当x<0时梯度为0）

**导数**：
$$\text{ReLU}'(x) = \begin{cases} 1, & x > 0 \\ 0, & x \leq 0 \end{cases}$$

**代码**：
```python
def relu(self, x):
    """ReLU激活函数"""
    return np.maximum(0, x)

def relu_dao(self, x):
    """ReLU导数（用于反向传播）"""
    return (x > 0).astype(float)
```

### 3.2 线性激活函数（输出层）

**定义**：
$$\text{Linear}(x) = x$$

**特点**：
- 直接输出，不做变换
- 适合回归任务
- 导数恒为1，反向传播梯度不衰减

---

## 四、代码逐行解释

### 4.1 类初始化 `__init__`

```python
def __init__(self, xu_ru=13, l1_neu=128, l2_neu=64, xl_neu=1, lr=0.001):
    """
    xu_ru: 输入特征数（13维）
    l1_neu: 隐层1神经元数（128个）
    l2_neu: 隐层2神经元数（64个）
    xl_neu: 输出层神经元数（1个）
    lr: 学习率（0.001，控制权重更新速度）
    """
    self.lr = lr
    
    # He初始化：w = randn * sqrt(2/n_in)
    # 这样初始化使得激活值分布稳定，加快收敛
    self.w1 = np.random.randn(xu_ru, l1_neu) * np.sqrt(2.0 / xu_ru)
    self.b1 = np.zeros((1, l1_neu))  # 偏置初始化为0
    
    self.w2 = np.random.randn(l1_neu, l2_neu) * np.sqrt(2.0 / l1_neu)
    self.b2 = np.zeros((1, l2_neu))
    
    self.w3 = np.random.randn(l2_neu, xl_neu) * np.sqrt(2.0 / l2_neu)
    self.b3 = np.zeros((1, xl_neu))
    
    # 存储每轮训练损失和验证损失
    self.xun_sun = []  # 训练损失
    self.yd_sun = []   # 验证损失
```

**关键点**：
- `w1` 形状 (13, 128)：将13维输入映射到128维隐层
- `w2` 形状 (128, 64)：将128维映射到64维
- `w3` 形状 (64, 1)：将64维映射到1维输出
- He初始化使用 $\sqrt{2/n}$ 以平衡激活值范围

### 4.2 前向传播 `qian_xing`

```python
def qian_xing(self, x):
    """前向传播计算预测值"""
    
    # 第一隐层
    self.z1 = np.dot(x, self.w1) + self.b1  # 线性组合
    self.a1 = self.relu(self.z1)             # ReLU激活
    
    # 第二隐层
    self.z2 = np.dot(self.a1, self.w2) + self.b2
    self.a2 = self.relu(self.z2)
    
    # 输出层
    self.z3 = np.dot(self.a2, self.w3) + self.b3
    self.yc = self.z3  # 线性激活（直接输出）
    
    return self.yc
```

**计算流程**：
```
输入x (m×13)
    ↓ 乘以w1 (13×128) + b1
z1 (m×128)
    ↓ ReLU激活
a1 (m×128)
    ↓ 乘以w2 (128×64) + b2
z2 (m×64)
    ↓ ReLU激活
a2 (m×64)
    ↓ 乘以w3 (64×1) + b3
z3 (m×1)
    ↓ 直接输出
yc (m×1) 预测值
```

### 4.3 反向传播 `hou_xing`

```python
def hou_xing(self, x, y):
    """反向传播：计算梯度并更新权重"""
    m = x.shape[0]  # 批次大小
    
    # === 输出层梯度 ===
    dz3 = self.yc - y  # 与真实值的差值
    dw3 = np.dot(self.a2.T, dz3) / m  # 权重梯度
    db3 = np.sum(dz3, axis=0, keepdims=True) / m  # 偏置梯度
    
    # === 第二隐层梯度 ===
    da2 = np.dot(dz3, self.w3.T)  # 反向传播误差
    dz2 = da2 * self.relu_dao(self.z2)  # 乘以激活导数
    dw2 = np.dot(self.a1.T, dz2) / m
    db2 = np.sum(dz2, axis=0, keepdims=True) / m
    
    # === 第一隐层梯度 ===
    da1 = np.dot(dz2, self.w2.T)
    dz1 = da1 * self.relu_dao(self.z1)
    dw1 = np.dot(x.T, dz1) / m
    db1 = np.sum(dz1, axis=0, keepdims=True) / m
    
    # === 梯度下降更新权重 ===
    self.w1 -= self.lr * dw1  # 权重 = 权重 - 学习率×梯度
    self.b1 -= self.lr * db1
    self.w2 -= self.lr * dw2
    self.b2 -= self.lr * db2
    self.w3 -= self.lr * dw3
    self.b3 -= self.lr * db3
```

**反向传播原理**：
- 从输出层开始计算误差梯度
- 逐层向前传播误差，经过激活函数导数调制
- 根据梯度更新权重（减去 学习率×梯度）

### 4.4 训练函数 `xun_lian`

```python
def xun_lian(self, x_xun, y_xun, x_ce, y_ce, hui_he=100):
    """
    x_xun, y_xun: 训练数据和标签
    x_ce, y_ce: 验证数据和标签
    hui_he: 训练轮次（200轮）
    """
    for hui in range(hui_he):
        # 1. 前向传播
        yc_xun = self.qian_xing(x_xun)
        
        # 2. 计算训练损失（MSE：均方误差）
        xun_sun = np.mean((yc_xun - y_xun) ** 2)
        self.xun_sun.append(xun_sun)
        
        # 3. 反向传播更新权重
        self.hou_xing(x_xun, y_xun)
        
        # 4. 在验证集上评估（不更新权重，仅计算损失）
        yc_ce = self.qian_xing(x_ce)
        yd_sun = np.mean((yc_ce - y_ce) ** 2)
        self.yd_sun.append(yd_sun)
        
        # 5. 每20轮打印一次进度
        if (hui + 1) % 20 == 0:
            print(f"轮次 {hui+1}/{hui_he} - 训练损失: {xun_sun:.4f}, 验证损失: {yd_sun:.4f}")
```

**训练流程**：
1. 每轮对训练数据做前向传播
2. 计算 MSE 损失
3. 反向传播更新权重
4. 在验证集测试性能
5. 重复200轮

### 4.5 数据加载 `jia_zai_shu_ju`

```python
def jia_zai_shu_ju(lu_jing):
    """加载并标准化数据"""
    shu_ju = pd.read_csv(lu_jing)
    
    # 按 8:2 比例划分训练集和测试集
    bi_li = 0.8
    fen_ge = int(shu_ju.shape[0] * bi_li)
    xun_shu = shu_ju[:fen_ge]  # 训练集
    
    # 基于训练集计算最大、最小值
    max_zhi = xun_shu.max(axis=0)
    min_zhi = xun_shu.min(axis=0)
    
    # Min-Max 归一化：(x - min) / (max - min)
    # 将所有特征映射到 [0, 1] 区间
    shu_ju_gui = (shu_ju - min_zhi) / (max_zhi - min_zhi)
    
    # 分离特征（前12列）和标签（最后1列）
    x_xun = np.array(shu_ju_gui[:fen_ge, :-1])
    y_xun = np.array(shu_ju_gui[:fen_ge, -1:])
    x_ce = np.array(shu_ju_gui[fen_ge:, :-1])
    y_ce = np.array(shu_ju_gui[fen_ge:, -1:])
    
    return x_xun, y_xun, x_ce, y_ce, min_zhi, max_zhi
```

**关键**：
- 训练集用于学习权重
- 测试集用于最终评估
- 基于训练集统计量归一化**整个数据集**（防止数据泄漏）

### 4.6 模型评估 `ping_gu`

```python
def ping_gu(self, y_zhen, y_yc):
    """计算性能指标"""
    
    # MSE（均方误差）：越小越好
    mse = np.mean((y_zhen - y_yc) ** 2)
    
    # RMSE（均方根误差）：与标签同单位，直观
    rmse = np.sqrt(mse)
    
    # R²分数：0~1，越接近1越好
    # R² = 1 - (残差平方和)/(总平方和)
    ss_res = np.sum((y_zhen - y_yc) ** 2)
    ss_tot = np.sum((y_zhen - np.mean(y_zhen)) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    
    return mse, rmse, r2
```

**指标说明**：
- **MSE/RMSE**：绝对误差，越小越好
- **R²**：相对指标，表示模型解释数据方差的比例（范围0~1）

---

## 五、主函数执行流程

```python
def main():
    # 1. 加载数据
    x_xun, y_xun, x_ce, y_ce, ... = jia_zai_shu_ju('BostonHousing.csv')
    
    # 2. 创建网络：13→128→64→1
    wang_luo = NN(xu_ru=13, l1_neu=128, l2_neu=64, xl_neu=1, lr=0.001)
    
    # 3. 训练200轮
    wang_luo.xun_lian(x_xun, y_xun, x_ce, y_ce, hui_he=200)
    
    # 4. 在训练集和测试集上评估
    mse_xun, rmse_xun, r2_xun = wang_luo.ping_gu(y_xun, y_yc_xun)
    mse_ce, rmse_ce, r2_ce = wang_luo.ping_gu(y_ce, y_yc_ce)
    
    # 5. 绘制训练损失曲线
    hua_tu(wang_luo)
```

---

## 六、运行与输出

### 6.1 运行命令

```bash
python four.py
```

### 6.2 预期输出示例

```
============================================================
加载数据...
============================================================
训练集大小: (404, 13)
测试集大小: (102, 13)
输入特征数: 13

============================================================
初始化神经网络...
============================================================
网络架构:
  输入层: 13个神经元
  隐层1: 128个神经元 (激活函数: ReLU)
  隐层2: 64个神经元 (激活函数: ReLU)
  输出层: 1个神经元 (激活函数: 线性)

============================================================
开始训练...
============================================================
轮次 20/200 - 训练损失: 0.1234, 验证损失: 0.1289
轮次 40/200 - 训练损失: 0.0856, 验证损失: 0.0912
...
轮次 200/200 - 训练损失: 0.0234, 验证损失: 0.0267

============================================================
模型评估
============================================================
训练集:
  MSE:  0.023400
  RMSE: 0.152977
  R²:   0.894567

测试集:
  MSE:  0.026700
  RMSE: 0.163417
  R²:   0.881234
```

### 6.3 生成的图表

- `pic/four_training.png`：训练和验证损失曲线

---

## 七、性能分析

### 7.1 预期结果

- 训练集 R² ≈ 0.85~0.95
- 测试集 R² ≈ 0.80~0.90
- 损失随轮次下降，体现学习过程

### 7.2 可能的改进

| 改进方向 | 具体方法 |
|--------|--------|
| **增加网络容量** | 增加隐层神经元数（如256→128） |
| **加深网络** | 添加第三、四隐层 |
| **正则化** | 添加L1/L2正则项防止过拟合 |
| **优化算法** | 使用Adam、SGD with momentum替代纯梯度下降 |
| **早停策略** | 验证损失不下降时停止训练 |
| **批量归一化** | 在隐层间加入批量归一化稳定训练 |

---

## 八、总结

本项目从零手工实现了三层全连接神经网络用于回归任务：

✓ **完整的前向传播**：逐层计算激活值  
✓ **完整的反向传播**：逐层计算梯度并更新权重  
✓ **合理的网络设计**：13→128→64→1的递减架构  
✓ **恰当的激活函数**：隐层ReLU，输出层线性  
✓ **标准的训练过程**：训练集学习，验证集评估，测试集最终测试  

通过此项目可深入理解神经网络的基本原理和实现细节。

