import numpy as np
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE

def supply_latent_smote(x_positive_down, x_negative, n_components=20):
    """
    使用PCA降维后应用SMOTE生成样本,最后恢复原始维度
    
    参数:
    x_positive_down: 下采样后的正样本
    x_negative: 负样本
    n_components: PCA降维的目标维度,默认为20
    
    返回:
    dict: 包含生成的正样本
    """
    # 合并训练数据
    x_train = np.row_stack([x_positive_down, x_negative])
    y_train = np.concatenate([np.ones(len(x_positive_down)), np.zeros(len(x_negative))])
    
    # 记录原始维度
    original_dim = x_train.shape[1]
    
    # 如果原始维度已经小于等于目标维度，直接使用SMOTE
    if original_dim <= n_components:
        smote = SMOTE(random_state=1)
        x_resampled, y_resampled = smote.fit_resample(x_train, y_train)
        
        x_positive_resampled = x_resampled[y_resampled == 1]
        num_original_positive = len(x_positive_down)
        x_positive_generated = x_positive_resampled[num_original_positive:]
        
        return {'generated': x_positive_generated}
    
    # 1. 使用PCA降维
    pca = PCA(n_components=n_components, random_state=1)
    x_train_pca = pca.fit_transform(x_train)
    
    # 2. 在降维后的空间中使用SMOTE生成样本
    smote = SMOTE(random_state=1)
    x_resampled_pca, y_resampled = smote.fit_resample(x_train_pca, y_train)
    
    # 3. 提取生成的正样本（在PCA空间中）
    x_positive_resampled_pca = x_resampled_pca[y_resampled == 1]
    num_original_positive = len(x_positive_down)
    x_positive_generated_pca = x_positive_resampled_pca[num_original_positive:]
    
    # 4. 将生成的样本转换回原始维度
    x_positive_generated = pca.inverse_transform(x_positive_generated_pca)
    
    return {'generated': x_positive_generated}
