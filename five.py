import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import torchvision.transforms as transforms
from torchvision.datasets import MNIST
import numpy as np
import matplotlib.pyplot as plt
import time
from pathlib import Path
import os
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


torch.manual_seed(42)
np.random.seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"{device}")


class ThreeLayerCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(ThreeLayerCNN, self).__init__()
        
       
        self.conv1 = nn.Conv2d(
            in_channels=1,      
            out_channels=32,    
            kernel_size=5,      
            stride=1,           
            padding=0           
        )
       
        self.relu1 = nn.ReLU()
        
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
       
        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=5,
            stride=1,
            padding=0
        )
        self.relu2 = nn.ReLU()
       
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
       
        self.conv3 = nn.Conv2d(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            stride=1,
            padding=0
        )
        self.relu3 = nn.ReLU()
       
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
       
        self.fc1 = nn.Linear(128, 256)  
        self.dropout = nn.Dropout(p=0.5)         
        self.fc2 = nn.Linear(256, num_classes)  
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        
       
        x = self.conv3(x)
        x = self.relu3(x)
        x = self.pool3(x)
        
        
        x = x.view(x.size(0), -1)
        
        


        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x


class MNISTTrainer:
    def __init__(self, model, device, learning_rate=0.001, batch_size=128):
        self.model = model.to(device)
        self.device = device
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        
       

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate
        )
        self.train_losses = []
        self.train_accs = []
        self.test_losses = []
        self.test_accs = []
        self.best_test_acc = 0
    
    def load_mnist_data(self, data_path='f:\\pycharm\\vision\\homework\\MNIST'):
        transform = transforms.Compose([
            transforms.ToTensor(),  
            transforms.Normalize(   
                mean=(0.1307,),     
                std=(0.3081,)       
            )
        ])
        
       
        train_dataset = MNIST(
            root=data_path,
            train=True,
            download=True,
            transform=transform
        )
        
      
      

        test_dataset = MNIST(
            root=data_path,
            train=False,
            download=False,
            transform=transform
        )
        
      
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0
        )
        return train_loader, test_loader
    
    def train_epoch(self, train_loader):
        self.model.train()  
        
        total_loss = 0
        total_correct = 0
        total_samples = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
           
           
            self.optimizer.zero_grad()  
            loss.backward()              
            self.optimizer.step()        
            
            
            _, predicted = torch.max(outputs.data, 1)
            total_correct += (predicted == labels).sum().item()
            
            total_loss += loss.item()
            total_samples += labels.size(0)
            
            
            if (batch_idx + 1) % 100 == 0:
                print(f'  批次 [{batch_idx+1}/{len(train_loader)}], '
                      f'损失: {loss.item():.4f}')
        
        epoch_loss = total_loss / len(train_loader)
        epoch_acc = total_correct / total_samples
        
        return epoch_loss, epoch_acc
    
    def test(self, test_loader):
        self.model.eval()  
        
        total_loss = 0
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():  
            for images, labels in test_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                _, predicted = torch.max(outputs.data, 1)
                total_correct += (predicted == labels).sum().item()
                
                total_loss += loss.item()
                total_samples += labels.size(0)
        
        test_loss = total_loss / len(test_loader)
        test_acc = total_correct / total_samples
        
        return test_loss, test_acc
    
    def train(self, train_loader, test_loader, num_epochs=10):        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            # 训练
            train_loss, train_acc = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)
            
            # 测试
            test_loss, test_acc = self.test(test_loader)
            self.test_losses.append(test_loss)
            self.test_accs.append(test_acc)
            
            # 记录最佳模型
            if test_acc > self.best_test_acc:
                self.best_test_acc = test_acc
            
            print(f'\n轮次 [{epoch+1}/{num_epochs}]')
            print(f'  训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.4f}')
            print(f'  测试损失: {test_loss:.4f}, 测试准确率: {test_acc:.4f}')
        
        total_time = time.time() - start_time
        print(f"\n 总时间：{total_time:.2f} s")
        print(f"最佳测试准确率：{self.best_test_acc:.4f}\n")
    
    def plot_training_history(self):        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        
        axes[0].plot(self.train_losses, label='训练损失', marker='o', markersize=4)
        axes[0].plot(self.test_losses, label='测试损失', marker='s', markersize=4)
        axes[0].set_xlabel('训练轮次', fontsize=11)
        axes[0].set_ylabel('损失值', fontsize=11)
        axes[0].set_title('模型损失变化', fontsize=12, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[1].plot(self.train_accs, label='训练准确率', marker='o', markersize=4)
        axes[1].plot(self.test_accs, label='测试准确率', marker='s', markersize=4)
        axes[1].set_xlabel('训练轮次', fontsize=11)
        axes[1].set_ylabel('准确率', fontsize=11)
        axes[1].set_title('模型准确率变化', fontsize=12, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('f:\\pycharm\\vision\\homework\\pic\\cnn_training_history.png', dpi=150)
        print("过程图保存到：cnn_training_history.png\n")
        plt.show()
    
    def evaluate_and_analyze(self, test_loader):
        self.model.eval()
        
        correct_per_class = np.zeros(10)
        total_per_class = np.zeros(10)
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                _, predicted = torch.max(outputs.data, 1)
                
                # 按类别计算准确率
                for i in range(10):
                    mask = labels == i
                    correct_per_class[i] += ((predicted[mask] == labels[mask]).sum().item())
                    total_per_class[i] += mask.sum().item()
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
       
        lines = []
        lines.append(f"评估时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("各类别识别准确率：")
        lines.append("-" * 40)

        for i in range(10):
            if total_per_class[i] > 0:
                acc = correct_per_class[i] / total_per_class[i]
                line = f"  数字 {i}：{acc:.4f} ({int(correct_per_class[i])}/{int(total_per_class[i])})"
            else:
                line = f"  数字 {i}：无样本"
            print(line)
            lines.append(line)

        overall_acc = np.sum(correct_per_class) / np.sum(total_per_class)
        overall_line = f"\n  总体准确率：{overall_acc:.4f}\n"
        print(overall_line)
        lines.append(overall_line)



        out_path = Path(r'f:\pycharm\vision\homework\pic\five.txt')
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, 'a', encoding='utf-8') as f:
                f.write('\n'.join(lines))
                f.write('\n' + ('=' * 60) + '\n')
            print(f"评估结果已写入：{out_path}\n")
        except Exception as e:
            print(f"写入评估结果到 {out_path} 时出现错误：{e}")

        

        self._plot_confusion_matrix(all_labels, all_predictions)
    
    def _plot_confusion_matrix(self, labels, predictions):
        from sklearn.metrics import confusion_matrix
        import seaborn as sns
        
        cm = confusion_matrix(labels, predictions)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                    xticklabels=range(10), yticklabels=range(10))
        plt.xlabel('预测类别', fontsize=11)
        plt.ylabel('真实类别', fontsize=11)
        plt.title('CNN 模型混淆矩阵', fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig('f:\\pycharm\\vision\\homework\\pic\\cnn_confusion_matrix.png', dpi=150)
        print("混淆矩阵保存到：cnn_confusion_matrix.png\n")
        plt.show()
    
    def save_model(self, path='f:\\pycharm\\vision\\homework\\model\\five_model.pth'):
        torch.save(self.model.state_dict(), path)
        print(f"✓ 模型已保存到：{path}\n")
    
    def load_model(self, path='f:\\pycharm\\vision\\homework\\model\\five_model.pth'):
        self.model.load_state_dict(torch.load(path))
        print(f"✓ 模型已从以下位置加载：{path}\n")


def main():
    model = ThreeLayerCNN(num_classes=10)



    trainer = MNISTTrainer(
        model=model,
        device=device,
        learning_rate=0.001,
        batch_size=128
    )
  
    train_loader, test_loader = trainer.load_mnist_data()
    
    trainer.train(train_loader, test_loader, num_epochs=10)
    
    trainer.plot_training_history()
    
    trainer.evaluate_and_analyze(test_loader)
    trainer.save_model()
    
if __name__ == '__main__':
    main()