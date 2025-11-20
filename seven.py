import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def get_idx(X,centers):
    idx = np.zeros(X.shape[0],dtype=int)
    for i in range(X.shape[0]):
        min = float('inf')
        for j in range(centers.shape[0]):
            d = np.sum((X[i,:]-centers[j,:])**2)
            if d<min:
                min = d
                idx[i]  =j

    return idx

def compute_centers(X,idx,K):
    m,n = X.shape
    new = np.zeros((K,n))
    for i in range(K):
        p= np.where(idx == i)
        new[i, :] = X[p].mean(axis=0)



    return new

def k_mean(X,centers,tol):
    m,n = X.shape
    k = centers.shape[0]
    idx = np.zeros(m)
    cc = centers
    i = 0
    while True:

        idx = get_idx(X,cc)
        cc_new = compute_centers(X,idx,k)
        
        change = np.sum((cc_new - cc)**2)
        if change < tol:
            print(f'在{i} 次迭代后收敛')
            break
        cc = cc_new
        i +=1

    return  idx,cc

def load(path):
    data = pd.read_csv(path)
    X = data.values[:,1:]
    min = X.min(axis=0)
    max = X.max(axis=0)
    X = (X - min)/(max - min)
    return X

def draw(pre1,k1,pre2,k2):
    fig,axes = plt.subplots(1,2,figsize=(12,6))
    axes[0].scatter(range(len(pre1)), pre1, c=pre1, cmap='viridis', s=5, alpha=0.8)
    axes[0].set_xlabel('样本索引')
    axes[0].set_ylabel('聚类标签')
    axes[0].set_title(f'K={k1}', fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[1].scatter(range(len(pre2)), pre2, c=pre2, cmap='viridis', s=5, alpha=0.8)
    axes[1].set_xlabel('样本索引')
    axes[1].set_ylabel('聚类标签')
    axes[1].set_title(f'K={k2}', fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'pic/k={k1},{k2}.png', dpi=150)
    print(f"图像已保存到: pic/k={k1},{k2}.png")


def change_k(k1,k2):
    X = load('Cleaned_Mall_Customers .csv')


    idx_begin = [0,10,20]
    centers_k1 = X[idx_begin,:]
    if k2 < k1:
        raise ValueError("k2 必须大于或等于 k1")

    extra_num = k2 - k1
    if extra_num == 0:
        centers_k2 = centers_k1.copy()
    else:
        extra_idx = np.random.choice(X.shape[0], extra_num, replace=False)
        centers_k2 = np.vstack([centers_k1, X[extra_idx, :]])
    pre1,cc1 = k_mean(X,centers_k1,1e-6)
    pre2,cc2 = k_mean(X,centers_k2,1e-6)

    for i in range(k1):
        a = np.sum(pre1==i)
        print(f'{i} 类别样本数: {a}')

    for i in range(k1):
        a = np.sum(pre2==i)
        print(f'{i} 类别样本数: {a}')
    draw(pre1,k1,pre2,k2)


def change_centers(k, center_index_sets):
    X = load('Cleaned_Mall_Customers .csv')
    results = {}

    for idx_list in center_index_sets:
        if len(idx_list) != k:
            raise ValueError(f"中心数量必须等于 K={k}，当前中心数={len(idx_list)}")

        centers = X[idx_list, :]
        labels, _ = k_mean(X, centers, 1e-6)
        results[str(idx_list)] = labels


    plt.figure(figsize=(12, 4 * len(center_index_sets)))
    for i, key in enumerate(results):
        plt.subplot(len(center_index_sets), 1, i + 1)
        plt.scatter(range(len(results[key])), results[key], c=results[key], s=5)
        plt.title(f"K={k}, 初始中心 = {key}")
        plt.xlabel("样本索引")
        plt.ylabel("类别")
    plt.tight_layout()
    plt.savefig("pic/compare_diff_centers.png")
    print("图已保存为 compare_diff_centers.png")


if __name__ == '__main__':
    change_k(3,4)

    change_centers(3, [[0, 10, 20],[50, 120, 150],[5, 80, 199]])
