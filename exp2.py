# ============================================================
# 实验二——K-Means 聚类综合实验
# ============================================================

# ---------- 导入所需库 ----------
import numpy as np
import math
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn import metrics

# ---------- 字体设置（显示中文） ----------
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体字体
plt.rcParams['axes.unicode_minus'] = False     # 防止负号显示异常

# ============================================================
# 基础实验: 在随机二维数据上进行 KMeans 聚类
# ============================================================

# 生成一个随机二维数据集，包含3个簇
# make_blobs 会自动生成带标签的聚类样本
X, y = make_blobs(n_samples=500, n_features=2, centers=3, random_state=42)

# 将数据划分为训练集（70%）和测试集（30%）
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Step 3：创建并训练 KMeans 模型
k = 3  # 指定聚类类别数量 K
model = KMeans(n_clusters=k, random_state=42)
model.fit(X_train)  # 用训练集训练模型

# 在测试集上进行聚类预测
y_pred = model.predict(X_test)

# Step 4：计算 NMI 指标（Normalized Mutual Information）
# 衡量预测簇结果与真实标签的相似程度，范围[0,1]
nmi_score = metrics.normalized_mutual_info_score(y_test, y_pred)
print(f"NMI（Normalized Mutual Information）指标值：{nmi_score:.4f}")

# Step 5：结果可视化
plt.figure(figsize=(10, 4))

# 左图：测试集真实簇分布
plt.subplot(1, 2, 1)
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap="viridis")
plt.title("测试集真实标签分布")

# 右图：KMeans 聚类结果
plt.subplot(1, 2, 2)
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_pred, cmap="viridis")
# 绘制红色“×”表示聚类中心
plt.scatter(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1],
            c='red', marker='x', s=200, linewidths=3)
plt.title(f"KMeans 聚类结果 (NMI={nmi_score:.4f})")

plt.tight_layout()
plt.show()

# ============================================================
# KMeans 聚类在 Iris 数据集上的应用
# ============================================================

iris = load_iris()           # 加载鸢尾花数据集
X = iris.data                # 4个特征（花萼长宽、花瓣长宽）
y_true = iris.target         # 真实标签（0,1,2）
scaler = StandardScaler()
X_std = scaler.fit_transform(X)  # 标准化特征（均值0方差1）

# 使用 PCA 将 4 维特征降到 2 维，便于绘图展示
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_std)

# 使用 sklearn 提供的 KMeans 算法进行聚类
k = 3
model = KMeans(n_clusters=k)
model.fit(X_std)
y_pred = model.predict(X_std)

# 计算 NMI 指标
nmi_score = metrics.normalized_mutual_info_score(y_true, y_pred)
print(f"【基础实验】Iris 数据集的 NMI = {nmi_score:.4f}")

# 可视化真实标签 vs 聚类结果
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_true, cmap='viridis')
plt.title("Iris 数据集真实类别分布")

plt.subplot(1, 2, 2)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_pred, cmap='viridis')
plt.scatter(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1],
            c='red', marker='x', s=200)
plt.title(f"KMeans 聚类结果 (NMI={nmi_score:.4f})")
plt.tight_layout()
plt.show()

# ============================================================
# 手动实现 KMeans 算法（Iris 数据集）
# ============================================================

# Step 1：计算每个样本到每个质心的距离
def cal_dis(data, centers, k):
    dis = []
    for i in range(len(data)):
        dis.append([])
        for j in range(k):
            d = math.sqrt(np.sum((data[i] - centers[j])**2))
            dis[i].append(d)
    return np.asarray(dis)

# Step 2：为每个样本分配最近的质心（簇标签）
def divide(data, dis):
    clusterRes = [0] * len(data)
    for i in range(len(data)):
        seq = np.argsort(dis[i])  # 找到最小距离对应的质心索引
        clusterRes[i] = seq[0]
    return np.asarray(clusterRes)

# Step 3：计算每个簇的新质心（簇内样本均值）
def update_center(data, clusterRes, k):
    new_centers = []
    for i in range(k):
        idx = np.where(clusterRes == i)
        avg = data[idx].mean(axis=0)
        new_centers.append(avg)
    return np.asarray(new_centers)

# Step 4：执行一次“距离→分配→更新”迭代
def classfy(data, centers, k):
    dis = cal_dis(data, centers, k)
    clusterRes = divide(data, dis)
    new_centers = update_center(data, clusterRes, k)
    err = new_centers - centers  # 质心移动量
    return err, new_centers, clusterRes

# Step 5：循环迭代直到收敛
def kmeans_manual(data, k, max_iter=100, tol=1e-4):
    idx = np.random.choice(len(data), k, replace=False)  # 随机初始化质心
    centers = data[idx]
    for step in range(max_iter):
        err, new_centers, clusterRes = classfy(data, centers, k)
        if np.linalg.norm(err) < tol:
            print(f"手写 KMeans 第 {step} 次迭代收敛。")
            break
        centers = new_centers
    return centers, clusterRes

# 运行手写 KMeans
centers_manual, labels_manual = kmeans_manual(X_std, 3)
nmi_manual = metrics.normalized_mutual_info_score(y_true, labels_manual)
print(f"手写 KMeans 聚类 NMI = {nmi_manual:.4f}")

# 绘制手写KMeans结果
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_true, cmap='viridis')
plt.title("真实标签")
plt.subplot(1, 2, 2)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels_manual, cmap='viridis')
plt.title(f"手写 KMeans 结果 (NMI={nmi_manual:.4f})")
plt.tight_layout()
plt.show()

# ============================================================
# 不同 K 值与初始化方式对聚类结果的影响
# ============================================================

Ks = range(2, 7)                    # 尝试的 K 值范围
init_methods = ["k-means++", "random"]
results = {}

# 对不同初始化方法分别测试
for init in init_methods:
    scores = []
    for k in Ks:
        model = KMeans(n_clusters=k, init=init, random_state=42)
        model.fit(X_std)
        preds = model.predict(X_std)
        score = metrics.normalized_mutual_info_score(y_true, preds)
        scores.append(score)
    results[init] = scores

# 绘制结果对比图
plt.figure(figsize=(6, 4))
for init, scores in results.items():
    plt.plot(Ks, scores, marker='o', label=f"初始化：{init}")
plt.xlabel("K 值（聚类数）")
plt.ylabel("NMI 值")
plt.title("不同 K 值与初始化方式对聚类效果的影响（Iris 数据集）")
plt.legend()
plt.show()

# ============================================================
# 手动实现 NMI 指标计算
# ============================================================

def NMI_manual(true_labels, pred_labels):
    true_classes = np.unique(true_labels)
    pred_classes = np.unique(pred_labels)
    N = len(true_labels)
    M = np.zeros((len(true_classes), len(pred_classes)))
    
    # Step 1：计算混淆矩阵
    for i, t in enumerate(true_classes):
        for j, p in enumerate(pred_classes):
            M[i, j] = np.sum((true_labels == t) & (pred_labels == p))
    
    # Step 2：计算联合分布与边缘分布
    Pij = M / N
    Pi = np.sum(Pij, axis=1)
    Pj = np.sum(Pij, axis=0)
    
    # Step 3：互信息计算
    I = 0.0
    for i in range(len(true_classes)):
        for j in range(len(pred_classes)):
            if Pij[i, j] > 0:
                I += Pij[i, j] * np.log(Pij[i, j] / (Pi[i] * Pj[j]))
    
    # Step 4：计算熵并归一化
    Hu = -np.sum(Pi * np.log(Pi + 1e-10))
    Hv = -np.sum(Pj * np.log(Pj + 1e-10))
    return I / np.sqrt(Hu * Hv)

print("手写 NMI =", NMI_manual(y_true, y_pred))
print("Sklearn NMI =", metrics.normalized_mutual_info_score(y_true, y_pred))

# ============================================================
# 对比手写版与库函数版的结果差异
# ============================================================

nmi_lib = metrics.normalized_mutual_info_score(y_true, y_pred)
nmi_manual = metrics.normalized_mutual_info_score(y_true, labels_manual)

print(f"对比结果：")
print(f"  Sklearn KMeans NMI = {nmi_lib:.4f}")
print(f"  手写 KMeans NMI   = {nmi_manual:.4f}")

# 绘制对比图
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_pred, cmap='viridis')
plt.title(f"Sklearn KMeans (NMI={nmi_lib:.4f})")
plt.subplot(1, 2, 2)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels_manual, cmap='viridis')
plt.title(f"手写 KMeans (NMI={nmi_manual:.4f})")
plt.tight_layout()
plt.show()
