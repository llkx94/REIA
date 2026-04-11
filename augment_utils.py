import numpy as np
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE

def supply_smote(x_min, x_maj):
    x_train = np.row_stack([x_min, x_maj])
    y_train = np.concatenate([np.ones(len(x_min)), np.zeros(len(x_maj))])

    smote = SMOTE(random_state=1)
    x_resampled, y_resampled = smote.fit_resample(x_train, y_train)
    
    x_min_resampled = x_resampled[y_resampled == 1]
    num_original_min = len(x_min)
    x_min_generated = x_min_resampled[num_original_min:]

    return {'generated': x_min_generated}

def supply_weight(x_min, x_maj):
    x_min_generated = []

    while len(x_maj) - len(x_min) - len(x_min_generated) >= len(x_min):
        if len(x_min_generated) == 0:
            x_min_generated = x_min
        else:
            x_min_generated = np.row_stack([x_min_generated, x_min])

    add_num = len(x_maj) - len(x_min) - len(x_min_generated)
    
    if add_num > 0:
        indices = np.random.choice(range(len(x_min)), size=add_num, replace=False)
        if len(x_min_generated) == 0:
            x_min_generated = x_min[indices]
        else:
            x_min_generated = np.row_stack([x_min_generated, x_min[indices]])

    return {'generated': x_min_generated}

def supply_noise(x_min, x_maj, noise_scale=0.1):
    num_new_samples = len(x_maj) - len(x_min)

    indices = np.random.choice(len(x_min), size=num_new_samples, replace=True)
    selected_samples = x_min[indices]

    num_features = x_min.shape[1]
    noise = np.random.normal(loc=0.0, scale=noise_scale, size=(num_new_samples, num_features))

    x_min_generated = selected_samples + noise
    return {'generated': x_min_generated}

def supply_latent_smote(x_min, x_maj, n_components=20):
    x_train = np.row_stack([x_min, x_maj])
    y_train = np.concatenate([np.ones(len(x_min)), np.zeros(len(x_maj))])

    original_dim = x_train.shape[1]

    if original_dim <= n_components:
        smote = SMOTE(random_state=1)
        x_resampled, y_resampled = smote.fit_resample(x_train, y_train)

        x_min_resampled = x_resampled[y_resampled == 1]
        num_original_min = len(x_min)
        x_min_generated = x_min_resampled[num_original_min:]

        return {'generated': x_min_generated}
    
    pca = PCA(n_components=n_components, random_state=1)
    x_train_pca = pca.fit_transform(x_train)

    smote = SMOTE(random_state=1)
    x_resampled_pca, y_resampled = smote.fit_resample(x_train_pca, y_train)

    x_min_resampled_pca = x_resampled_pca[y_resampled == 1]
    num_original_min = len(x_min)
    x_min_generated_pca = x_min_resampled_pca[num_original_min:]

    x_min_generated = pca.inverse_transform(x_min_generated_pca)
    return {'generated': x_min_generated}