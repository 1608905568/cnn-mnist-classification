import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']        # 使用黑体
plt.rcParams['axes.unicode_minus'] = False          # 正常显示负号

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# 1. 加载 MNIST 数据集
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 2. 数据预处理
x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

print(f"训练集形状: {x_train.shape}, 测试集形状: {x_test.shape}")

# 3. 构建 CNN 模型
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# 4. 训练模型
history = model.fit(x_train, y_train,
                    epochs=10,
                    batch_size=128,
                    validation_split=0.1,
                    verbose=1)

# 5. 测试集评估
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\n测试集准确率: {test_acc:.4f}")

y_pred_prob = model.predict(x_test)
y_pred = np.argmax(y_pred_prob, axis=1)

print("\n分类报告：")
print(classification_report(y_test, y_pred, digits=4))

# 绘制混淆矩阵（带醒目标题）
cm = confusion_matrix(y_test, y_pred)
fig = plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('预测标签')
plt.ylabel('真实标签')
plt.title('测试集混淆矩阵', fontsize=18, pad=20)   # 增大标题字号并设置间距
# 设置窗口标题（可选，方便辨识）
fig.canvas.manager.set_window_title('混淆矩阵')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')   # 确保保存时标题也在
plt.show()

# 6. 找出误判样本
mis_idx = np.where(y_pred != y_test)[0]
print(f"\n测试集样本总数: {len(y_test)}")
print(f"误判样本数: {len(mis_idx)}")
print(f"错误率: {len(mis_idx) / len(y_test):.4f}")

# 展示前 25 个误判样本（加强标题）
fig = plt.figure(figsize=(12, 12))
for i, idx in enumerate(mis_idx[:25]):
    plt.subplot(5, 5, i + 1)
    plt.imshow(x_test[idx].reshape(28, 28), cmap='gray')
    plt.title(f"真实: {y_test[idx]}  预测: {y_pred[idx]}", fontsize=10)   # 子图标题
    plt.axis('off')
# 总标题
plt.suptitle('部分误判样本展示（真实 vs 预测）', fontsize=18, y=0.98)
# 调整布局，避免总标题与子图标题重叠
plt.tight_layout(rect=[0, 0, 1, 0.95])
fig.canvas.manager.set_window_title('误判样本')
plt.savefig('misclassified_samples.png', dpi=150, bbox_inches='tight')
plt.show()

# 7. 分析常见误判组合
error_pairs = list(zip(y_test[mis_idx], y_pred[mis_idx]))
print("\n常见误判组合（真实标签, 预测标签）:")
for pair, count in Counter(error_pairs).most_common(10):
    print(f"真实 {pair[0]} -> 预测 {pair[1]}: {count} 次")