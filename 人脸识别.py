import os
import cv2
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 1️⃣ 自动裁剪训练集人脸
# ============================================================
def crop_faces_in_dataset(data_dir, output_size=(92,112)):
    X = []
    y = []
    names = []
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    people_dirs = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    
    for label_idx, person in enumerate(people_dirs):
        names.append(person)
        person_dir = os.path.join(data_dir, person)
        
        for fname in sorted(os.listdir(person_dir)):
            if fname.lower().endswith(('.png','.jpg','.jpeg','.pgm','.bmp')):
                path = os.path.join(person_dir, fname)
                img = cv2.imread(path)
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60,60))
                if len(faces) == 0:
                    print(f"{fname} 未检测到人脸，跳过")
                    continue
                
                x, y_face, w, h = faces[0]
                face_img = gray[y_face:y_face+h, x:x+w]
                face_resized = cv2.resize(face_img, output_size[::-1])
                
                X.append(face_resized.ravel().astype(np.float32))
                y.append(label_idx)
    
    X = np.array(X)
    y = np.array(y)
    return X, y, names

# ============================================================
# 2️⃣ 可视化特征人脸
# ============================================================
def visualize_eigenfaces(eigenfaces, img_shape=(92,112), cols=5, cmap='hot'):
    k = eigenfaces.shape[0]
    rows = (k + cols - 1)//cols
    plt.figure(figsize=(cols*2, rows*2))
    for i in range(k):
        ax = plt.subplot(rows, cols, i+1)
        face = eigenfaces[i].reshape(img_shape)
        face = (face - face.min()) / (face.max() - face.min() + 1e-12)
        ax.imshow(face, cmap=cmap)
        ax.set_title(f'PC {i+1}')
        ax.axis('off')
    plt.tight_layout()
    plt.show()

# ============================================================
# 3️⃣ 欧氏距离
# ============================================================
def compute_distances(train_feats, test_feats):
    return np.linalg.norm(train_feats[:, np.newaxis, :] - test_feats[np.newaxis, :, :], axis=2)

# ============================================================
# 4️⃣ 手动 PCA
# ============================================================
def manual_pca_svd(X, n_components):
    mean_vec = X.mean(axis=0)
    Xc = X - mean_vec
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    components = Vt[:n_components]
    transformed = Xc.dot(components.T)
    return mean_vec, components, transformed

# ============================================================
# 5️⃣ PCA + 1-NN 识别准确率
# ============================================================
def evaluate_pca_recognition(X_train, X_test, y_train, y_test, components, mean_vec):
    X_train_pca = (X_train - mean_vec).dot(components.T)
    X_test_pca = (X_test - mean_vec).dot(components.T)
    distances = compute_distances(X_train_pca, X_test_pca)
    indexes = np.argmin(distances, axis=0)
    y_pred = y_train[indexes]
    accuracy = np.mean(y_pred == y_test)
    return accuracy

# ============================================================
# 6️⃣ 摄像头实时识别 + 人脸检测
# ============================================================
def webcam_recognition_with_detection(mean_vec, components, X_train_pca, y_train, names, img_shape=(92,112)):
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("无法打开摄像头")
        return
    print("按 ESC 键退出摄像头识别")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60,60))
        for (x,y,w,h) in faces:
            face_img = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_img, img_shape[::-1])
            face_arr = np.asarray(face_resized, dtype=np.float32).ravel() / 255.0
            face_pca = (face_arr - mean_vec).dot(components.T)
            distances = np.linalg.norm(X_train_pca - face_pca, axis=1)
            idx = np.argmin(distances)
            label = y_train[idx]
            person_name = names[label]
            cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(frame, person_name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.imshow("Face Recognition", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
    cap.release()
    cv2.destroyAllWindows()

# ============================================================
# 7️⃣ 主实验流程
# ============================================================
def experiment(data_dir, n_components_sklearn, n_components_list):
    # 自动裁剪训练集人脸
    X, y, names = crop_faces_in_dataset(data_dir)
    if X.size == 0:
        raise ValueError("未读取到任何图片！")
    X = X / 255.0

    # 划分训练集 / 测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
    print(f"训练样本: {X_train.shape[0]}, 测试样本: {X_test.shape[0]}")

    # sklearn PCA
    pca = PCA(n_components=n_components_sklearn, svd_solver='randomized', random_state=42)
    X_train_pca = pca.fit_transform(X_train)
    eigenfaces = pca.components_[:10]
    visualize_eigenfaces(eigenfaces)
    X_test_pca = pca.transform(X_test)
    distances = compute_distances(X_train_pca, X_test_pca)
    indexes = np.argmin(distances, axis=0)
    y_pred = y_train[indexes]
    print(f"[sklearn PCA] 测试集准确率: {np.mean(y_pred==y_test):.2%}")

    # 手动 PCA
    mean_vec, components_manual, transformed_manual = manual_pca_svd(X_train, n_components_sklearn)
    acc_manual = evaluate_pca_recognition(X_train, X_test, y_train, y_test, components_manual, mean_vec)
    print(f"[手动 SVD PCA] 测试集准确率: {acc_manual:.2%}")

    # 主成分数量 vs 准确率曲线
    acc_list, valid_list = [], []
    for n in sorted(set(n_components_list)):
        if n > X_train.shape[0]:
            continue
        pca_temp = PCA(n_components=n, svd_solver='randomized', random_state=42)
        pca_temp.fit(X_train)
        acc = evaluate_pca_recognition(X_train, X_test, y_train, y_test, pca_temp.components_, pca_temp.mean_)
        acc_list.append(acc)
        valid_list.append(n)
        print(f"n_components={n} -> accuracy={acc:.2%}")
    plt.figure(figsize=(6,4))
    plt.plot(valid_list, acc_list, marker='o')
    plt.title('主成分数量对识别准确率的影响')
    plt.xlabel('主成分数量')
    plt.ylabel('识别准确率')
    plt.grid(True)
    plt.show()

    # 摄像头实时识别
    webcam_recognition_with_detection(mean_vec, components_manual, transformed_manual, y_train, names)

# ============================================================
# 8️⃣ 主入口
# ============================================================
if __name__ == '__main__':
    DATA_DIR = r"C:\vscode\FaceDB_orl\FaceDB_orl"  # 数据集路径
    n_list = [5,10,20,30,50,80,100,120,150,180,200]
    experiment(DATA_DIR, n_components_sklearn=150, n_components_list=n_list)
