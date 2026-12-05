import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, precision_recall_curve, auc, f1_score
from augment_utils import supply_smote, supply_weight, supply_noise, supply_latent_smote
from CPSC import CPSC

if __name__ == '__main__':
    Train_Data, Val_Data = pd.read_csv("Data/DILI/train.csv"),pd.read_csv("Data/DILI/val.csv")
    Data = pd.concat([Train_Data,Val_Data],ignore_index=True)
    all_dataset_raw = np.vstack([np.load('Data/DILI/W2V1_CLEAN_train.npy'), np.load('Data/DILI/W2V1_CLEAN_val.npy')])
    all_label = Data['label'].values.astype(int)
    data_corpus = Data['STEM_TEXT']



    
    for repeat in range(20):
        # devide all data into train,val and test sets
        x_train_raw, x_test_val_raw, y_train, y_test_val = train_test_split(all_dataset_raw, all_label,test_size=0.4, stratify = all_label, 
                                                                     shuffle=True, random_state=9001+repeat)
        x_val_raw, x_test_raw, y_val, y_test = train_test_split(x_test_val_raw, y_test_val, test_size=0.5, stratify = y_test_val,
                                                        random_state=9001+repeat)

        # stratify = all_label
        # get x+ and x-, then cut the number of x+ down
        # 只用训练集拟合 scaler，再 transform 到三个集合
        scaler = StandardScaler()
        scaler.fit(x_train_raw)
        x_train = scaler.transform(x_train_raw)
        x_val   = scaler.transform(x_val_raw)
        x_test  = scaler.transform(x_test_raw)

        x_positive = x_train[y_train == 1]
        x_negative = x_train[y_train == 0]
        down_rates = [0.1, 0.2] # rates of x_positive/x_nagetive, 0.1, 0.2, 0.3, 0.4
        for down_rate in down_rates:
            num_negative = len(x_negative) # number of x_negative
            num_positive_to_keep = int(num_negative * down_rate) # number of x_positive that need to keep
            indices = np.random.choice(range(len(x_positive)), size = num_positive_to_keep, replace = False)
            x_positive_down = x_positive[indices]
            
            break_threshold_low = 0.95 # already get enough generated samples
            
            # results   
            results_dict_imbalance = {'Model': [], 'Imbalance Acc Val':[], 'Imbalance Acc Test':[], 'Imbalance F1 Val':[], 
                                      'Imbalance F1 Test':[], 'Imbalance Roc Val':[], 'Imbalance Roc Test':[]}
            
            results_dict_raw = {'Model': [], 'Rounds': [], 'Raw Acc Val':[], 'Raw Acc Test':[], 'Raw F1 Val':[], 
                                      'Raw F1 Test':[], 'Raw Roc Val':[], 'Raw Roc Test':[], 'Rounds added': []}
            
            results_dict_clean = {'Model': [], 'Rounds': [], 'Clean Acc Val':[], 'Clean Acc Test':[], 'Clean F1 Val':[], 
                                      'Clean F1 Test':[], 'Clean Roc Val':[], 'Clean Roc Test':[], 'Excellent_rate': [], 'Rounds added': []}
            
            delta = 0.1
            temperature = 10

            knn_base = KNeighborsClassifier(n_neighbors=5)
            models = [knn_base]
            model_names = ['KNN']

            for idx in range(len(model_names)):
                print('Model: ',model_names[idx])
                name = model_names[idx]
                mdl = models[idx]
                
                #Fit the model with imbalance data and evaluate the model on the validation set and test set
                mdl.fit(np.vstack([x_positive_down, x_negative]), 
                        np.concatenate([np.ones(len(x_positive_down)), np.zeros(len(x_negative))]))
                
                # use validation set to calculate 3 scores
                y_pred_val_imbalance = mdl.predict(x_val)
                y_prob_val_imbalance = mdl.predict_proba(x_val)[:,1]
                imbalance_acc_val = accuracy_score(y_val, y_pred_val_imbalance)
                imbalance_f1_score_val = f1_score(y_val, y_pred_val_imbalance)
                imbalance_roc_auc_score_val = roc_auc_score(y_val, y_prob_val_imbalance)

                # use test set to calculate 3 scores
                y_pred_imbalance = mdl.predict(x_test)
                y_prob_imbalance = mdl.predict_proba(x_test)[:,1]
                imbalance_acc_test = accuracy_score(y_test, y_pred_imbalance)
                imbalance_f1_score_test = f1_score(y_test, y_pred_imbalance)
                imbalance_roc_auc_score_test = roc_auc_score(y_test, y_prob_imbalance)

                results_dict_imbalance['Model'].append(name)
                results_dict_imbalance['Imbalance Acc Val'].append(imbalance_acc_val)
                results_dict_imbalance['Imbalance Acc Test'].append(imbalance_acc_test)
                results_dict_imbalance['Imbalance F1 Val'].append(imbalance_f1_score_val)
                results_dict_imbalance['Imbalance F1 Test'].append(imbalance_f1_score_test)
                results_dict_imbalance['Imbalance Roc Val'].append(imbalance_roc_auc_score_val)
                results_dict_imbalance['Imbalance Roc Test'].append(imbalance_roc_auc_score_test)
            
            x_positive_cal = np.vstack([x_positive_down]) # Calibrate samples
            x_positive_uncleaned = [] # uncleaned generated samples
            clean_times = 0

            while True:
                #SMOTE
                #x_positive_generated = supply_smote(x_min = x_positive_cal, x_maj = x_negative)['generated']

                #Weight
                #x_positive_generated = supply_copy(x_min = x_positive_cal, x_maj = x_negative)['generated']
 
                #noise
                #x_positive_generated = supply_noise(x_min = x_positive_cal, x_maj = x_negative)['generated']
                
                #Latent_SMOTE
                x_positive_generated = supply_latent_smote(x_min = x_positive_cal, x_maj = x_negative, n_components=20)['generated']

                x_positive_uncleaned = x_positive_generated

                x_cal_train = np.vstack([x_positive_cal, x_negative])
                y_cal_train = np.concatenate([np.ones(len(x_positive_cal)), np.zeros(len(x_negative))])
                
                cpsc = CPSC(delta,0.5,temperature) # delta,epsilon,temperature
                cpsc.fit(x_cal_train = x_cal_train, y_cal_train=y_cal_train)
                exce_labeled_idx, p_value_exce = cpsc.CPSC_clean(x_new = x_positive_generated, excellent_labeled_threshold = 0.9)
                x_positive_generated_exce = x_positive_generated[exce_labeled_idx] # excellent generated samples

                # stop iterating if no synthetic sample is retained this round (avoid infinite loop)
                if len(exce_labeled_idx) == 0:
                    print(f"!!! [WARNING] no synthetic sample retained this round; stopping early (kept={len(x_positive_cal)}, target={int(len(x_negative) * break_threshold_low)})")
                    break
                
                exce_rate = len(x_positive_generated_exce)/len(x_positive_generated)
                clean_times += 1

                knn_base = KNeighborsClassifier(n_neighbors=5)
                models = [knn_base]
                model_names = ['KNN']

                for idx in range(len(model_names)):
                    #print('Model: ',model_names[idx])
                    name = model_names[idx]
                    mdl_raw = models[idx]
                    mdl_clean = models[idx]

                    #Fit the model with uncleaned data and evaluate the model on the validation set and test set
                    mdl_raw.fit(np.vstack([x_positive_uncleaned, x_positive_cal, x_negative]), 
                            np.concatenate([np.ones(len(x_positive_uncleaned) + len(x_positive_cal)), np.zeros(len(x_negative))]))
                
                    # use validation set to calculate 3 scores
                    y_pred_val_raw = mdl_raw.predict(x_val)
                    y_prob_val_raw = mdl_raw.predict_proba(x_val)[:,1]
                    raw_acc_val = accuracy_score(y_val, y_pred_val_raw)
                    raw_f1_score_val = f1_score(y_val, y_pred_val_raw)
                    raw_roc_auc_score_val = roc_auc_score(y_val, y_prob_val_raw)

                    # use test set to calculate 3 scores
                    y_pred_raw = mdl_raw.predict(x_test)
                    y_prob_raw = mdl_raw.predict_proba(x_test)[:,1]
                    raw_acc_test = accuracy_score(y_test, y_pred_raw)
                    raw_f1_score_test = f1_score(y_test, y_pred_raw)
                    raw_roc_auc_score_test = roc_auc_score(y_test, y_prob_raw)

                    #Fit the model with clean training data and evaluate the model on the validation set and test set
                    mdl_clean.fit(np.vstack([x_positive_generated_exce, x_positive_cal, x_negative]), 
                        np.concatenate([np.ones(len(x_positive_generated_exce) + len(x_positive_cal)), np.zeros(len(x_negative))]))
                
                    # use validation set to calculate 3 scores
                    y_pred_val_clean = mdl_clean.predict(x_val)
                    y_prob_val_clean = mdl_clean.predict_proba(x_val)[:,1]
                    clean_acc_val = accuracy_score(y_val,y_pred_val_clean)
                    clean_f1_score_val = f1_score(y_val, y_pred_val_clean)
                    clean_roc_auc_score_val = roc_auc_score(y_val, y_prob_val_clean)

                    # use test set to calculate 3 scores
                    y_pred_clean = mdl_clean.predict(x_test)
                    y_prob_clean = mdl_clean.predict_proba(x_test)[:,1]
                    clean_acc_test = accuracy_score(y_test,y_pred_clean)
                    clean_f1_score_test = f1_score(y_test, y_pred_clean)
                    clean_roc_auc_score_test = roc_auc_score(y_test, y_prob_clean)
                    
                    
                    results_dict_raw['Model'].append(name)
                    results_dict_raw['Rounds'].append(clean_times)
                    results_dict_raw['Raw Acc Val'].append(raw_acc_val)
                    results_dict_raw['Raw Acc Test'].append(raw_acc_test)
                    results_dict_raw['Raw F1 Val'].append(raw_f1_score_val)
                    results_dict_raw['Raw F1 Test'].append(raw_f1_score_test)
                    results_dict_raw['Raw Roc Val'].append(raw_roc_auc_score_val)
                    results_dict_raw['Raw Roc Test'].append(raw_roc_auc_score_test)
                    results_dict_raw['Rounds added'].append(len(x_positive_uncleaned))

                    results_dict_clean['Model'].append(name)
                    results_dict_clean['Rounds'].append(clean_times)
                    results_dict_clean['Clean Acc Val'].append(clean_acc_val)
                    results_dict_clean['Clean Acc Test'].append(clean_acc_test)
                    results_dict_clean['Clean F1 Val'].append(clean_f1_score_val)
                    results_dict_clean['Clean F1 Test'].append(clean_f1_score_test)
                    results_dict_clean['Clean Roc Val'].append(clean_roc_auc_score_val)
                    results_dict_clean['Clean Roc Test'].append(clean_roc_auc_score_test)
                    results_dict_clean['Excellent_rate'].append(exce_rate)
                    results_dict_clean['Rounds added'].append(len(x_positive_generated_exce))

                x_positive_cal = np.vstack([x_positive_cal, x_positive_generated_exce])

                #last round
                if len(x_positive_cal) >= len(x_negative) * break_threshold_low :
                    break

            handle = 'Down Rate' + str(down_rate) + '_Repeat' + str(repeat) + '_Delta' + str(delta) + '_T' + str(temperature)
            
            directory = 'result_data'
            if not os.path.exists(directory):
                os.makedirs(directory)

            handle = os.path.join(directory, handle)
            
            df_imbalance  = pd.DataFrame(results_dict_imbalance)
            df_imbalance.to_csv(handle + '_imbalance_Results.csv')
            
            df_raw = pd.DataFrame(results_dict_raw)
            df_raw.to_csv(handle + '_raw_Results.csv')

            df_clean = pd.DataFrame(results_dict_clean)
            df_clean.to_csv(handle + '_clean_Results.csv')



