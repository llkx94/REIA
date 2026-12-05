import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import StandardScaler
from collections import Counter
scaler = StandardScaler()
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from augment_utils import supply_smote, supply_weight, supply_noise, supply_latent_smote
from CPSC import CPSC


if __name__ == '__main__':
    all_dataset_raw = np.vstack([np.load('Data/TCGA/TCGA_X_log1p_top2000genes_minority_removed.npy')])
    all_label = np.concatenate([np.load('Data/TCGA/TCGA_Y_minority_removed.npy')])

    unique_labels, counts = np.unique(all_label, return_counts=True)
    num_classes = len(unique_labels)

    unique_labels, counts = np.unique(all_label, return_counts=True)
    sorted_indices = np.argsort(counts)[::-1]
    sorted_labels = unique_labels[sorted_indices]
    #LumA(555) > LumB(210) > Basal(184) > HER2(81)
    class_names_sorted = ['LumA', 'LumB', 'Basal', 'HER2']
    label_to_name = {sorted_labels[i]: class_names_sorted[i] for i in range(len(sorted_labels))}

    for repeat in range(20):
        print('Repeat: ', repeat)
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

        break_threshold_low = 0.95 # already get enough generated samples

        # parameters used to clean
        delta = 0.3
        temperature = 100
        
        # results
        results_dict_imbalance = {'Model': [], 'Imbalance Acc Val':[], 'Imbalance Acc Test':[], 'Imbalance F1 Val':[], 
                                'Imbalance F1 Test':[], 'Imbalance Roc Val':[], 'Imbalance Roc Test':[]}
            
        results_dict_raw = {'Model': [], 'Rounds': [], 'Raw Acc Val':[], 'Raw Acc Test':[], 'Raw F1 Val':[], 
                            'Raw F1 Test':[], 'Raw Roc Val':[], 'Raw Roc Test':[]}
        
        results_dict_clean = {'Model': [], 'Rounds': [], 'Clean Acc Val':[], 'Clean Acc Test':[], 'Clean F1 Val':[], 
                            'Clean F1 Test':[], 'Clean Roc Val':[], 'Clean Roc Test':[]}
        
        # 新增：记录每个类样本增加的数量
        results_dict_class_growth = {'Repeat': [], 'Round': [], 'Label': [], 
                                    'Generated_Count': [], 'Cleaned_Count': []}

        #rf_base = RandomForestClassifier(n_estimators = 100, random_state=42)
        knn_base = KNeighborsClassifier(n_neighbors=5)
        #svc_base = SVC(probability=True, random_state=42)
        #mpl_base = MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42)
        #gnb_base = GaussianNB()

        models = [knn_base]
        model_names = ['KNN']

        for idx in range(len(model_names)):
            print('Model: ',model_names[idx])
            name = model_names[idx]
            mdl_imbalance = models[idx]
            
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

            results_dict_imbalance['Model'].append(name)
            results_dict_imbalance['Imbalance Acc Val'].append(imbalance_acc_val)
            results_dict_imbalance['Imbalance Acc Test'].append(imbalance_acc_test)
            results_dict_imbalance['Imbalance F1 Val'].append(imbalance_f1_score_val)
            results_dict_imbalance['Imbalance F1 Test'].append(imbalance_f1_score_test)
            results_dict_imbalance['Imbalance Roc Val'].append(imbalance_roc_auc_score_val)
            results_dict_imbalance['Imbalance Roc Test'].append(imbalance_roc_auc_score_test)

        label_counts = Counter(y_train)
        y_most_common = label_counts.most_common(1)[0]
        x_most_common = x_train[y_train == y_most_common[0]]
        x_final = x_train.copy()
        y_final = y_train.copy()
        x_raw_round = x_train.copy()
        y_raw_round = y_train.copy()
        other_labels = [label for label in label_counts.keys() if label != y_most_common[0]]
        clean_times = 0

        while True:
            if_finished = num_classes - 1
            for label in other_labels:
                x_low = x_final[y_final == label] #x_positive_down
                if len(x_low) > len(x_most_common) * break_threshold_low:
                    if_finished -= 1
                    continue

                x_low_star = [] #x_positive_star
                p_value_star = []
                x_low_cal = np.vstack([x_low]) # Calibrate samples #x_positive_cal
                x_low_uncleaned = [] # uncleaned generated samples #x_positive_uncleaned
                
                #SMOTE
                #x_low_generated = supply_smote(x_min = x_low_cal, x_maj = x_most_common)['generated']

                #Weight
                #x_low_generated = supply_weight(x_min = x_low_cal, x_maj = x_most_common)['generated']
                
                #noise
                #x_low_generated = supply_noise(x_min = x_low_cal, x_maj = x_most_common)['generated']
                
                #Latent+SMOTE
                x_low_generated = supply_latent_smote(x_min = x_low_cal, x_maj = x_most_common)['generated']
                
                x_low_uncleaned = x_low_generated

                x_cal_train = np.vstack([x_low_cal, x_most_common])
                y_cal_train = np.concatenate([np.ones(len(x_low_cal)), np.zeros(len(x_most_common))])
                
                cpsc = CPSC(delta,0.5,temperature) # delta,epsilon,temperature
                cpsc.fit(x_cal_train = x_cal_train, y_cal_train=y_cal_train)
                exce_labeled_idx, p_value_exce = cpsc.CPSC_clean(x_new = x_low_generated, excellent_labeled_threshold = 0.9)
                x_low_generated_exce = x_low_generated[exce_labeled_idx] # excellent generated samples

                # 若本轮未保留任何合成样本，则放弃该类（标记为已处理，避免死循环）
                if len(exce_labeled_idx) == 0:
                    print(f"!!! [WARNING] no synthetic sample retained for label={label}; skipping this class")
                    if_finished -= 1
                    continue
                
                #print("exce rate: ", len(x_low_generated_exce)/len(x_low_generated))

                results_dict_class_growth['Repeat'].append(repeat)
                results_dict_class_growth['Round'].append(clean_times)
                results_dict_class_growth['Label'].append(label_to_name[label])
                results_dict_class_growth['Generated_Count'].append(len(x_low_uncleaned))
                results_dict_class_growth['Cleaned_Count'].append(len(x_low_generated_exce))

                x_low_cal = np.vstack([x_low_cal, x_low_generated_exce])

                x_raw_round = np.vstack([x_raw_round, x_low_uncleaned])
                y_raw_round = np.concatenate([y_raw_round, np.ones(len(x_low_uncleaned)) * label])
                
                x_final = np.vstack([x_final, x_low_generated_exce])
                y_final = np.concatenate([y_final, np.ones(len(x_low_generated_exce)) * label])
            
            if if_finished == 0:
                break
                
            clean_times = clean_times + 1

            for idx in range(len(model_names)):
                #print('Model: ',model_names[idx])
                name = model_names[idx]
                mdl_raw = models[idx]
                mdl_clean = models[idx]

                #Fit the model with uncleaned data and evaluate the model on the validation set and test set
                mdl_raw.fit(x_raw_round, y_raw_round)
                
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

                results_dict_raw['Model'].append(name)
                results_dict_raw['Rounds'].append(clean_times)
                results_dict_raw['Raw Acc Val'].append(raw_acc_val)
                results_dict_raw['Raw Acc Test'].append(raw_acc_test)
                results_dict_raw['Raw F1 Val'].append(raw_f1_score_val)
                results_dict_raw['Raw F1 Test'].append(raw_f1_score_test)
                results_dict_raw['Raw Roc Val'].append(raw_roc_auc_score_val)
                results_dict_raw['Raw Roc Test'].append(raw_roc_auc_score_test)

                results_dict_clean['Model'].append(name)
                results_dict_clean['Rounds'].append(clean_times)
                results_dict_clean['Clean Acc Val'].append(clean_acc_val)
                results_dict_clean['Clean Acc Test'].append(clean_acc_test)
                results_dict_clean['Clean F1 Val'].append(clean_f1_score_val)
                results_dict_clean['Clean F1 Test'].append(clean_f1_score_test)
                results_dict_clean['Clean Roc Val'].append(clean_roc_auc_score_val)
                results_dict_clean['Clean Roc Test'].append(clean_roc_auc_score_test)
            
        handle = 'Repeat' + str(repeat)
        directory = 'result_data/TCGA_round_latent'
        if not os.path.exists(directory):
            os.makedirs(directory)
        handle = os.path.join(directory, handle)

        df_imbalance  = pd.DataFrame(results_dict_imbalance)
        df_imbalance.to_csv(handle + '_imbalance_Results.csv')
        
        df_raw = pd.DataFrame(results_dict_raw)
        df_raw.to_csv(handle + '_raw_Results.csv')

        df_clean = pd.DataFrame(results_dict_clean)
        df_clean.to_csv(handle + '_clean_Results.csv')
        
        # 保存每个类样本增加的数量
        df_class_growth = pd.DataFrame(results_dict_class_growth)
        df_class_growth.to_csv(handle + '_class_growth.csv', index=False)