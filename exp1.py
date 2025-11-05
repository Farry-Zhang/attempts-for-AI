'''
#直接调用模型
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics

# 读取数据
data = pd.read_csv(r'C:\vscode\Folds5x2_pp.csv')  # 请确保文件路径正确

# 提取特征和标签
X = data[['AT', 'V', 'AP', 'RH']]  # 特征
y = data['PE']  # 标签

# 按3:1的比例划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# 初始化线性回归模型
model = LinearRegression()

# 使用训练集数据拟合模型
model.fit(X_train, y_train)

# 对测试集进行预测
y_pred = model.predict(X_test)

# 计算均方误差（MSE）
mse = metrics.mean_squared_error(y_test, y_pred)

# 手动计算均方根误差（RMSE）
rmse = np.sqrt(mse)

# 输出结果
print(f'均方误差：{mse}')
print(f'均方根误差：{rmse}')

# 可视化结果
def Visualization(y_test, y_pred):
    fig, ax = plt.subplots()
    ax.scatter(y_test, y_pred)  # 绘制实际值与预测值的散点图
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=5)  # 黑色虚线
    ax.set_xlabel("实际值")
    ax.set_ylabel("预测值")
    plt.show()

# 调用可视化函数
Visualization(y_test, y_pred)
'''

#手动最小二乘法
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn import metrics

# 读取数据，确保路径正确
data = pd.read_csv(r'C:\vscode\Folds5x2_pp.csv')  # 请替换为正确的文件路径

# 提取特征和标签
X = data[['AT', 'V', 'AP', 'RH']]  # 特征
y = data['PE']  # 标签

# 添加常数项 (偏置项)
X = np.c_[np.ones(X.shape[0]), X]  # 在X矩阵前加一列1，表示截距项

# 按3:1的比例划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# ==================== 使用最小二乘法手动求解 θ =======================
# 计算 θ = (X^T X)^(-1) X^T Y
X_train_T = X_train.T  # X^T
theta_manual = np.linalg.inv(X_train_T.dot(X_train)).dot(X_train_T).dot(y_train)

# ==================== 使用手动求解的参数对测试集进行预测 =======================
y_pred = X_test.dot(theta_manual)

# ==================== 计算均方误差（MSE）和均方根误差（RMSE） =======================
mse = metrics.mean_squared_error(y_test, y_pred)  # 均方误差
rmse = np.sqrt(mse)  # 均方根误差

# 输出结果
print("手动最小二乘法求得的参数 (θ):")
print(theta_manual)

print("\n模型评估结果：")
print(f'均方误差（MSE）：{mse}')
print(f'均方根误差（RMSE）：{rmse}')

'''
# 梯度下降法
def gradient_descent(X, y, theta, alpha, iterations):
    m = len(y)
    cost_history = np.zeros(iterations)  # 用于存储每次迭代的损失值

    for i in range(iterations):
        predictions = X.dot(theta)  # 预测值
        errors = predictions - y  # 预测误差

        # 计算梯度并更新参数
        theta = theta - (alpha / m) * X.T.dot(errors)

        # 记录损失值
        cost_history[i] = compute_cost(X, y, theta)

    return theta, cost_history

# 使用梯度下降法求解最优参数
theta_optimized, cost_history = gradient_descent(X_train, y_train, theta, alpha, iterations)

# ==================== 使用优化后的参数对测试集进行预测 =======================
y_pred = X_test.dot(theta_optimized)

# ==================== 计算均方误差（MSE）和均方根误差（RMSE） =======================
mse = metrics.mean_squared_error(y_test, y_pred)  # 均方误差
rmse = np.sqrt(mse)  # 均方根误差

# 输出结果
print("通过梯度下降法优化得到的参数 (θ):")
print(theta_optimized)

print("\n模型评估结果：")
print(f'均方误差（MSE）：{mse}')
print(f'均方根误差（RMSE）：{rmse}')

# 可视化损失函数的变化
import matplotlib.pyplot as plt

plt.plot(range(iterations), cost_history)
plt.xlabel('Iterations')
plt.ylabel('Cost (MSE)')
plt.title('Cost Function Using Gradient Descent')
plt.show()
'''
