import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report)
from sklearn.metrics import ConfusionMatrixDisplay
import time
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class SVM:
    def __init__(self, data_path):
        self.data_path = data_path
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.linear_svm = None
        self.kernel_svm = None
        self.linear_results = {}
        self.kernel_results = {}
        
    def load_data(self):
        data = np.genfromtxt(self.data_path, delimiter=',', 
                             dtype=str, skip_header=4)
        

        labels = data[:, 0]
        features = data[:, 1:].astype(float)

        # 转换标签为数字编码
        unique_labels = np.unique(labels)
        label_to_num = {label: idx for idx, label in enumerate(unique_labels)}
        y = np.array([label_to_num[label] for label in labels])
        
        X = features
        
        # 数据集划分
        self.X_train, self.X_test, self.y_train, self.y_test = \
            train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        # 特征标准化
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)
    
    def train_linear_svm(self):
        self.linear_svm = LinearSVC(
            C=1.0,           # 正则化参数（值越大，对错误分类的容忍度越低）
            max_iter=10000,  # 最大迭代次数
            random_state=42,
            verbose=0
        )

        start_time = time.time()
        self.linear_svm.fit(self.X_train, self.y_train)
        train_time = time.time() - start_time

        y_train_pred = self.linear_svm.predict(self.X_train)
        y_test_pred = self.linear_svm.predict(self.X_test)
        
        train_acc = accuracy_score(self.y_train, y_train_pred)
        test_acc = accuracy_score(self.y_test, y_test_pred)

        self.linear_results = {
            'model': self.linear_svm,
            'train_pred': y_train_pred,
            'test_pred': y_test_pred,
            'train_time': train_time,
            'train_acc': train_acc,
            'test_acc': test_acc
        }
        
        return y_test_pred
    
    def train_kernel_svm(self, gamma='scale', C=1.0):
        self.kernel_svm = SVC(
            C=C,
            kernel='rbf',    # 使用 RBF（径向基函数）核
            gamma=gamma,     # 核参数
            max_iter=10000,
            random_state=42,
            verbose=0
        )

        start_time = time.time()
        self.kernel_svm.fit(self.X_train, self.y_train)
        train_time = time.time() - start_time

        y_train_pred = self.kernel_svm.predict(self.X_train)
        y_test_pred = self.kernel_svm.predict(self.X_test)
        
        train_acc = accuracy_score(self.y_train, y_train_pred)
        test_acc = accuracy_score(self.y_test, y_test_pred)

        self.kernel_results = {
            'model': self.kernel_svm,
            'train_pred': y_train_pred,
            'test_pred': y_test_pred,
            'train_time': train_time,
            'train_acc': train_acc,
            'test_acc': test_acc
        }
        
        return y_test_pred
    
    def plot_confusion(self):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        cm_linear = confusion_matrix(self.y_test, self.linear_results['test_pred'])
        disp_linear = ConfusionMatrixDisplay(
            confusion_matrix=cm_linear,
            display_labels=np.unique(self.y_test)
        )
        disp_linear.plot(ax=axes[0], cmap='Blues', values_format='d')
        axes[0].set_title('线性 SVM 混淆矩阵', fontsize=12, fontweight='bold')
        
        # 核 SVM 混淆矩阵
        cm_kernel = confusion_matrix(self.y_test, self.kernel_results['test_pred'])
        disp_kernel = ConfusionMatrixDisplay(
            confusion_matrix=cm_kernel,
            display_labels=np.unique(self.y_test)
        )
        disp_kernel.plot(ax=axes[1], cmap='Greens', values_format='d')
        axes[1].set_title('核 SVM (RBF) 混淆矩阵', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('f:\\pycharm\\vision\\homework\\pic\\confusion_matrices_svm.png', dpi=150)
        print("✓ 混淆矩阵已保存到: confusion_matrices_svm.png\n")
        plt.show()
    
    def plot_comparison(self):
        linear_metrics = {
            'accuracy': self.linear_results['test_acc'],
            'precision': precision_score(self.y_test, self.linear_results['test_pred'],
                                        average='weighted', zero_division=0),
            'recall': recall_score(self.y_test, self.linear_results['test_pred'],
                                  average='weighted', zero_division=0),
            'f1': f1_score(self.y_test, self.linear_results['test_pred'],
                          average='weighted', zero_division=0)
        }
        
        kernel_metrics = {
            'accuracy': self.kernel_results['test_acc'],
            'precision': precision_score(self.y_test, self.kernel_results['test_pred'],
                                        average='weighted', zero_division=0),
            'recall': recall_score(self.y_test, self.kernel_results['test_pred'],
                                  average='weighted', zero_division=0),
            'f1': f1_score(self.y_test, self.kernel_results['test_pred'],
                          average='weighted', zero_division=0)
        }
        
        # 绘制对比柱状图
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # 指标对比
        metrics_names = list(linear_metrics.keys())
        linear_values = list(linear_metrics.values())
        kernel_values = list(kernel_metrics.values())
        
        x = np.arange(len(metrics_names))
        width = 0.35
        
        bars1 = axes[0].bar(x - width/2, linear_values, width, label='线性 SVM', color='skyblue')
        bars2 = axes[0].bar(x + width/2, kernel_values, width, label='核 SVM (RBF)', color='lightcoral')
        
        axes[0].set_ylabel('分数', fontsize=11)
        axes[0].set_title('性能指标对比', fontsize=12, fontweight='bold')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(metrics_names)
        axes[0].legend()
        axes[0].set_ylim([0, 1.05])
        axes[0].grid(axis='y', alpha=0.3)
        
        # 添加数值标签
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                axes[0].text(bar.get_x() + bar.get_width()/2., height+0.01,
                           f'{height:.3f}',
                           ha='center', va='bottom', fontsize=9)
        
        # 训练时间对比
        models = ['线性 SVM', '核 SVM']
        times = [self.linear_results['train_time'], self.kernel_results['train_time']]
        colors = ['skyblue', 'lightcoral']
        
        bars = axes[1].bar(models, times, color=colors, alpha=0.8)
        axes[1].set_ylabel('时间 (秒)', fontsize=11)
        axes[1].set_title('训练时间对比', fontsize=12, fontweight='bold')
        axes[1].grid(axis='y', alpha=0.3)
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.4f}s',
                       ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('f:\\pycharm\\vision\\homework\\pic\\svm.png', dpi=150)
        plt.show()


def main():
    data_path = 'f:\\pycharm\\vision\\homework\\image+segmentation\\segmentation.data'
    a = SVM(data_path)

    a.load_data()

    a.train_linear_svm()
    a.train_kernel_svm(gamma='scale', C=1.0)

    a.plot_confusion()
    a.plot_comparison()


if __name__ == '__main__':
    main()
