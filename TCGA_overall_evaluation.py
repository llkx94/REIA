import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import StandardScaler
from collections import Counter
scaler = StandardScaler()
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from diffusion_augmentation import supply_diffusion
from augment_utils import supply_smote, supply_weight, supply_noise, supply_latent_smote
from CPSC import CPSC

if __name__ == '__main__':
    all_dataset_raw = np.vstack([np.load('Data/TCGA/TCGA_X_log1p_top2000genes_minority_removed.npy')])
    all_label = np.concatenate([np.load('Data/TCGA/TCGA_Y_minority_removed.npy')])
    
    for repeat in range(20):
        # devide all data into train,val and test sets
        x_train_raw, x_test_val_raw, y_train, y_test_val = train_test_split(all_dataset_raw, all_label,test_size=0.4, stratify = all_label, 
                                                                     shuffle=True, random_state=9001+repeat)
        x_val_raw, x_test_raw, y_val, y_test = train_test_split(x_test_val_raw, y_test_val, test_size=0.5, stratify = y_test_val,
                                                        random_state=9001+repeat)

        # 只用训练集拟合 scaler，再 transform 到三个集合
        scaler = StandardScaler()
        scaler.fit(x_train_raw)
        x_train = scaler.transform(x_train_raw)
        x_val   = scaler.transform(x_val_raw)
        x_test  = scaler.transform(x_test_raw)

        label_counts = Counter(y_train)
        y_most_common = label_counts.most_common(1)[0]
        x_most_common = x_train[y_train == y_most_common[0]]

        other_labels = [label for label in label_counts.keys() if label != y_most_common[0]]

        break_threshold_low = 0.95 # already get enough generated samples

        # parameters used to clean
        deltas = [0,0.1,0.2,0.3]
        temperatures = [1,10,100]
        
        # results
        results_dict = {'Delta':[],'T':[],'Model': [], 
                        'Imbalance Acc Val':[], 'Raw Acc Val':[],'Clean Acc Val': [], 'Noise Acc Val': [], 'Weight Acc Val': [],
                        'Imbalance Acc Test':[], 'Raw Acc Test':[],'Clean Acc Test': [], 'Noise Acc Test': [], 'Weight Acc Test': [],
                        'Imbalance F1 Val':[], 'Raw F1 Val':[],'Clean F1 Val': [], 'Noise F1 Val': [], 'Weight F1 Val': [],
                        'Imbalance F1 Test':[], 'Raw F1 Test':[],'Clean F1 Test': [], 'Noise F1 Test': [], 'Weight F1 Test': [],
                        'Imbalance Roc Val':[], 'Raw Roc Val':[],'Clean Roc Val': [], 'Noise Roc Val': [], 'Weight Roc Val': [],
                        'Imbalance Roc Test':[], 'Raw Roc Test':[],'Clean Roc Test': [], 'Noise Roc Test': [], 'Weight Roc Test': []}
        
        x_noise_final = x_train.copy()
        y_noise_final = y_train.copy()
        x_weight_final = x_train.copy()
        y_weight_final = y_train.copy()


        # baseline
        for label in other_labels:
            x_low = x_train[y_train == label] #x_positive_down
            x_low_cal = np.vstack([x_low]) # Calibrate samples #x_positive_cal

            x_noise_generated = supply_noise(x_low = x_low_cal, x_most_common = x_most_common)['generated']
            x_noise_final = np.vstack([x_noise_final, x_noise_generated])
            y_noise_final = np.concatenate([y_noise_final, np.ones(len(x_noise_generated)) * label])
            
            x_weight_generated = supply_weight(x_low = x_low_cal, x_most_common = x_most_common)['generated']
            x_weight_final = np.vstack([x_weight_final, x_weight_generated])
            y_weight_final = np.concatenate([y_weight_final, np.ones(len(x_weight_generated)) * label])
        
        for delta in deltas:
            for temperature in temperatures:
                x_final = x_train[y_train == y_most_common[0]]
                y_final = np.ones(len(x_final)) * y_most_common[0]
                x_raw_final = x_train.copy()
                y_raw_final = y_train.copy()
                
                for label in other_labels:
                    x_low = x_train[y_train == label] #x_positive_down
                    x_low_cal = np.vstack([x_low]) # Calibrate samples #x_positive_cal
                    x_low_uncleaned = [] # uncleaned generated samples #x_positive_uncleaned
                    get_raw_data = 0

                    while True:
                        #SMOTE
                        x_low_generated = supply_smote(x_min = x_low_cal, x_maj = x_most_common)['generated']

                        #WEIGHT
                        #x_low_generated = supply_weight(x_min = x_low_cal, x_maj = x_most_common)['generated']
                        
                        #noise
                        #x_low_generated = supply_noise(x_min = x_low_cal, x_maj = x_most_common)['generated']
                        
                        #diffusion
                        #x_low_generated = supply_diffusion(x_min = x_low_cal, x_maj = x_most_common, diffusion_epochs=500)['generated']
                        
                        #latent_SMOTE
                        #supply_latent_smote = supply_smote_with_pca(x_min = x_low_cal, x_maj = x_most_common)['generated']

                        if get_raw_data == 0:
                            x_low_uncleaned = x_low_generated
                            x_raw_final = np.vstack([x_raw_final, x_low_uncleaned])
                            y_raw_final = np.concatenate([y_raw_final, np.ones(len(x_low_uncleaned)) * label])
                            
                            get_raw_data = 1

                        x_cal_train = np.vstack([x_low_cal, x_most_common])
                        y_cal_train = np.concatenate([np.ones(len(x_low_cal)), np.zeros(len(x_most_common))])
                        
                        cpsc = CPSC(delta,0.5,temperature) # delta,epsilon,temperature
                        cpsc.fit(x_cal_train = x_cal_train, y_cal_train=y_cal_train)
                        exce_labeled_idx, p_value_exce = cpsc.CPSC_clean(x_new = x_low_generated, excellent_labeled_threshold = 0.9)
                       
                        x_low_generated_exce = x_low_generated[exce_labeled_idx] # excellent generated samples

                        # stop iterating if no synthetic sample is retained this round (avoid infinite loop)
                        if len(exce_labeled_idx) == 0:
                            print(f"!!! [WARNING] no synthetic sample retained this round; stopping early (kept={len(x_low_cal)}, target={int(len(x_most_common) * break_threshold_low)}, delta={delta}, T={temperature}, label={label})")
                            break
                        #print("exce rate: ", len(x_low_generated_exce)/len(x_low_generated))

                        x_low_cal = np.vstack([x_low_cal, x_low_generated_exce])

                        #last round
                        if len(x_low_cal) >= len(x_most_common) * break_threshold_low :
                            break
                

                    x_final = np.vstack([x_final, x_low_cal])
                    y_final = np.concatenate([y_final, np.ones(len(x_low_cal)) * label])
                    
                #Initialize the models to be tested
                #rf_base = RandomForestClassifier(n_estimators = 100, random_state=42)
                knn_base = KNeighborsClassifier(n_neighbors=5)
                #gbc_base = GradientBoostingClassifier(n_estimators=100, random_state=42)
                svc_base = SVC(probability=True, random_state=42)
                #mpl_base = MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42)
                #gnb_base = GaussianNB()

                
                models = [knn_base, svc_base]
                model_names = ['KNN', 'SVC']
                for idx in range(len(model_names)):
                    #print('Model: ',model_names[idx])
                    name = model_names[idx]
                    mdl_imbalance = models[idx]
                    mdl_raw = models[idx]
                    mdl_clean = models[idx]
                    mdl_noise = models[idx]
                    mdl_weight = models[idx]
                    
                    #Fit the model with imbalance data and evaluate the model on the validation set and test set
                    mdl_imbalance.fit(x_train, y_train)
                    
                    # use validation set to calculate 3 scores
                    y_pred_val_imbalance = mdl_imbalance.predict(x_val)
                    y_prob_val_imbalance = mdl_imbalance.predict_proba(x_val)
                    imbalance_acc_val = accuracy_score(y_val, y_pred_val_imbalance)
                    imbalance_f1_score_val = f1_score(y_val, y_pred_val_imbalance, average='micro')
                    imbalance_roc_auc_score_val = roc_auc_score(y_val, y_prob_val_imbalance, multi_class='ovr')

                    # use test set to calculate 3 scores
                    y_pred_imbalance = mdl_imbalance.predict(x_test)
                    y_prob_imbalance = mdl_imbalance.predict_proba(x_test)
                    imbalance_acc_test = accuracy_score(y_test, y_pred_imbalance)
                    imbalance_f1_score_test = f1_score(y_test, y_pred_imbalance, average='micro')
                    imbalance_roc_auc_score_test = roc_auc_score(y_test, y_prob_imbalance, multi_class='ovr')

                    #Fit the model with uncleaned data and evaluate the model on the validation set and test set
                    mdl_raw.fit(x_raw_final, y_raw_final)
                    
                    # use validation set to calculate 3 scores
                    y_pred_val_raw = mdl_raw.predict(x_val)
                    y_prob_val_raw = mdl_raw.predict_proba(x_val)
                    raw_acc_val = accuracy_score(y_val, y_pred_val_raw)
                    raw_f1_score_val = f1_score(y_val, y_pred_val_raw, average='micro')
                    raw_roc_auc_score_val = roc_auc_score(y_val, y_prob_val_raw, multi_class='ovr')

                    # use test set to calculate 3 scores
                    y_pred_raw = mdl_raw.predict(x_test)
                    y_prob_raw = mdl_raw.predict_proba(x_test)
                    raw_acc_test = accuracy_score(y_test, y_pred_raw)
                    raw_f1_score_test = f1_score(y_test, y_pred_raw, average='micro')
                    raw_roc_auc_score_test = roc_auc_score(y_test, y_prob_raw, multi_class='ovr')

                    #Fit the model with clean training data and evaluate the model on the validation set and test set
                    mdl_clean.fit(x_final, y_final)
                    
                    # use validation set to calculate 3 scores
                    y_pred_val_clean = mdl_clean.predict(x_val)
                    y_prob_val_clean = mdl_clean.predict_proba(x_val)
                    clean_acc_val = accuracy_score(y_val,y_pred_val_clean)
                    clean_f1_score_val = f1_score(y_val, y_pred_val_clean, average='micro')
                    clean_roc_auc_score_val = roc_auc_score(y_val, y_prob_val_clean, multi_class='ovr')

                    # use test set to calculate 3 scores
                    y_pred_clean = mdl_clean.predict(x_test)
                    y_prob_clean = mdl_clean.predict_proba(x_test)
                    clean_acc_test = accuracy_score(y_test,y_pred_clean)
                    clean_f1_score_test = f1_score(y_test, y_pred_clean, average='micro')
                    clean_roc_auc_score_test = roc_auc_score(y_test, y_prob_clean, multi_class='ovr')
                    
                    
                    #Fit the model with noise data and evaluate the model on the validation set and test set
                    mdl_noise.fit(x_noise_final, y_noise_final)

                    # use validation set to calculate 3 scores
                    y_pred_val_noise = mdl_noise.predict(x_val)
                    y_prob_val_noise = mdl_noise.predict_proba(x_val)
                    noise_acc_val = accuracy_score(y_val, y_pred_val_noise)
                    noise_f1_score_val = f1_score(y_val, y_pred_val_noise, average='micro')
                    noise_roc_auc_score_val = roc_auc_score(y_val, y_prob_val_noise, multi_class='ovr')

                    # use test set to calculate 3 scores
                    y_pred_noise = mdl_noise.predict(x_test)
                    y_prob_noise = mdl_noise.predict_proba(x_test)
                    noise_acc_test = accuracy_score(y_test, y_pred_noise)
                    noise_f1_score_test = f1_score(y_test, y_pred_noise, average='micro')
                    noise_roc_auc_score_test = roc_auc_score(y_test, y_prob_noise, multi_class='ovr')

                    #Fit the model with weight data and evaluate the model on the validation set and test set
                    mdl_weight.fit(x_weight_final, y_weight_final)

                    # use validation set to calculate 3 scores
                    y_pred_val_weight = mdl_weight.predict(x_val)
                    y_prob_val_weight = mdl_weight.predict_proba(x_val)
                    weight_acc_val = accuracy_score(y_val, y_pred_val_weight)
                    weight_f1_score_val = f1_score(y_val, y_pred_val_weight, average='micro')
                    weight_roc_auc_score_val = roc_auc_score(y_val, y_prob_val_weight, multi_class='ovr')

                    # use test set to calculate 3 scores
                    y_pred_weight = mdl_weight.predict(x_test)
                    y_prob_weight = mdl_weight.predict_proba(x_test)
                    weight_acc_test = accuracy_score(y_test, y_pred_weight)
                    weight_f1_score_test = f1_score(y_test, y_pred_weight, average='micro')
                    weight_roc_auc_score_test = roc_auc_score(y_test, y_prob_weight, multi_class='ovr')
                    
                    
                    results_dict['Delta'].append(delta)
                    results_dict['T'].append(temperature)
                    results_dict['Model'].append(name)
                    results_dict['Imbalance Acc Val'].append(imbalance_acc_val)
                    results_dict['Raw Acc Val'].append(raw_acc_val)
                    results_dict['Clean Acc Val'].append(clean_acc_val)
                    results_dict['Noise Acc Val'].append(noise_acc_val)
                    results_dict['Weight Acc Val'].append(weight_acc_val)
                    results_dict['Imbalance Acc Test'].append(imbalance_acc_test)
                    results_dict['Raw Acc Test'].append(raw_acc_test)
                    results_dict['Clean Acc Test'].append(clean_acc_test)
                    results_dict['Noise Acc Test'].append(noise_acc_test)
                    results_dict['Weight Acc Test'].append(weight_acc_test)
                    results_dict['Imbalance F1 Val'].append(imbalance_f1_score_val)
                    results_dict['Raw F1 Val'].append(raw_f1_score_val)
                    results_dict['Clean F1 Val'].append(clean_f1_score_val)
                    results_dict['Noise F1 Val'].append(noise_f1_score_val)
                    results_dict['Weight F1 Val'].append(weight_f1_score_val)
                    results_dict['Imbalance F1 Test'].append(imbalance_f1_score_test)
                    results_dict['Raw F1 Test'].append(raw_f1_score_test)
                    results_dict['Clean F1 Test'].append(clean_f1_score_test)
                    results_dict['Noise F1 Test'].append(noise_f1_score_test)
                    results_dict['Weight F1 Test'].append(weight_f1_score_test)
                    results_dict['Imbalance Roc Val'].append(imbalance_roc_auc_score_val)
                    results_dict['Raw Roc Val'].append(raw_roc_auc_score_val)
                    results_dict['Clean Roc Val'].append(clean_roc_auc_score_val)
                    results_dict['Noise Roc Val'].append(noise_roc_auc_score_val)
                    results_dict['Weight Roc Val'].append(weight_roc_auc_score_val)
                    results_dict['Imbalance Roc Test'].append(imbalance_roc_auc_score_test)
                    results_dict['Raw Roc Test'].append(raw_roc_auc_score_test)
                    results_dict['Clean Roc Test'].append(clean_roc_auc_score_test)
                    results_dict['Noise Roc Test'].append(noise_roc_auc_score_test)
                    results_dict['Weight Roc Test'].append(weight_roc_auc_score_test)
                
                    '''
                    df.loc[(df['Delta'] == delta) & (df['T'] == temperature), 'Noise Acc Val'] = noise_acc_val
                    df.loc[(df['Delta'] == delta) & (df['T'] == temperature), 'Noise Acc Test'] = noise_acc_test
                    df.loc[(df['Delta'] == delta) & (df['T'] == temperature), 'Noise F1 Val'] = noise_f1_score_val
                    df.loc[(df['Delta'] == delta) & (df['T'] == temperature), 'Noise F1 Test'] = noise_f1_score_test
                    df.loc[(df['Delta'] == delta) & (df['T'] == temperature), 'Noise Roc Val'] = noise_roc_auc_score_val
                    df.loc[(df['Delta'] == delta) & (df['T'] == temperature), 'Noise Roc Test'] = noise_roc_auc_score_test
                    '''
        handle = 'Repeat' + str(repeat)
        directory = 'result_data'
        if not os.path.exists(directory):
            os.makedirs(directory)

        handle = os.path.join(directory, handle)
        df = pd.DataFrame(results_dict)
        df.to_csv(handle + '_Results.csv')
            
