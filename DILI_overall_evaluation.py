import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.metrics import roc_auc_score, accuracy_score, precision_recall_curve, auc, f1_score
from diffusion_augmentation import supply_diffusion
from augment_utils import supply_smote, supply_weight, supply_noise, supply_latent_smote
from CPSC import CPSC


if __name__ == '__main__':
    Train_Data, Val_Data = pd.read_csv("Data/DILI/train.csv"),pd.read_csv("Data/DILI/val.csv")
    Data = pd.concat([Train_Data,Val_Data],ignore_index=True)
    all_dataset_raw = np.vstack([np.load('Data/DILI/W2V1_CLEAN_train.npy'),
                                     np.load('Data/DILI/W2V1_CLEAN_val.npy')])
    all_label = Data['label'].values.astype(int)
    data_corpus = Data['STEM_TEXT']
    print(f"[DILI] data loaded: {len(all_label)} samples ({int((all_label==1).sum())} pos / {int((all_label==0).sum())} neg)")

    #scaler.fit(all_dataset_raw)
    #all_dataset = scaler.transform(all_dataset_raw)
    print("\n===== Start =====")

    for repeat in range(20):
        # devide all data into train,val and test sets
        #x_train, x_test_val, y_train, y_test_val = train_test_split(all_dataset, all_label,test_size=0.4, stratify = all_label, 
        #                                                             shuffle=True, random_state=9001+repeat)
        #x_val, x_test, y_val, y_test = train_test_split(x_test_val, y_test_val, test_size=0.5, stratify = y_test_val,
        #                                                random_state=9001+repeat)

        # 1) 先划分「原始（未标准化）」数据
        x_train_raw, x_test_val_raw, y_train, y_test_val = train_test_split(
            all_dataset_raw, all_label, test_size=0.4, stratify=all_label,
            shuffle=True, random_state=9001+repeat)
        x_val_raw, x_test_raw, y_val, y_test = train_test_split(
            x_test_val_raw, y_test_val, test_size=0.5, stratify=y_test_val,
            random_state=9001+repeat)

        # 2) 只用「训练集」拟合 scaler，再 transform 到三个集合
        scaler = StandardScaler()
        scaler.fit(x_train_raw)
        x_train = scaler.transform(x_train_raw)
        x_val   = scaler.transform(x_val_raw)
        x_test  = scaler.transform(x_test_raw)

        print(f"\n===== Repeat {repeat+1} =====")

        # get x+ and x-, then cut the number of x+ down
        x_positive = x_train[y_train == 1]
        x_negative = x_train[y_train == 0]
        down_rates = [0.1, 0.2, 0.3, 0.4] # rates of x_positive/x_nagetive

        for down_rate in down_rates:
            num_negative = len(x_negative) # number of x_negative
            num_positive_to_keep = int(num_negative * down_rate) # number of x_positive that need to keep
            indices = np.random.choice(range(len(x_positive)), size = num_positive_to_keep, replace = False)
            x_positive_down = x_positive[indices]
            print(f"  [DR={down_rate}] pos_down={num_positive_to_keep}, neg={num_negative}")
            
            break_threshold_low = 0.95 # already get enough generated samples

            # parameters used to clean
            deltas = [0.1, 0.2, 0.3]
            temperatures = [1, 10, 100]
            
            # results
            results_dict = {'Delta':[],'T':[],'Model': [], 
                            'Imbalance Acc Val':[], 'Raw Acc Val':[],'Clean Acc Val': [], 'Noise Acc Val': [], 'Copy Acc Val': [],
                            'Imbalance Acc Test':[], 'Raw Acc Test':[],'Clean Acc Test': [], 'Noise Acc Test': [], 'Copy Acc Test': [],
                            'Imbalance F1 Val':[], 'Raw F1 Val':[],'Clean F1 Val': [], 'Noise F1 Val': [], 'Copy F1 Val': [],
                            'Imbalance F1 Test':[], 'Raw F1 Test':[],'Clean F1 Test': [], 'Noise F1 Test': [], 'Copy F1 Test': [],
                            'Imbalance Roc Val':[], 'Raw Roc Val':[],'Clean Roc Val': [], 'Noise Roc Val': [], 'Copy Roc Val': [],
                            'Imbalance Roc Test':[], 'Raw Roc Test':[],'Clean Roc Test': [], 'Noise Roc Test': [], 'Copy Roc Test': []
                            }
            
            #baseline
            x_positive_baseline = np.vstack([x_positive_down])
            x_positive_generated_noise = supply_noise(x_min = x_positive_baseline, x_maj = x_negative)['generated']
            x_positive_generated_copy = supply_weight(x_min = x_positive_baseline, x_maj = x_negative)['generated']
            
            for delta in deltas:
                for temperature in temperatures:
                    print(f"    [delta={delta}, T={temperature}] start")
                    x_positive_cal = np.vstack([x_positive_down]) # Calibrate samples
                    x_positive_uncleaned = [] # uncleaned generated samples
                    get_raw_data = 0

                    while True:
                        #SMOTE
                        x_positive_generated = supply_smote(x_min = x_positive_cal, x_maj = x_negative)['generated']

                        #Weight
                        #x_positive_generated = supply_weight(x_min = x_positive_cal, x_maj = x_negative)['generated']
                        
                        #noise
                        #x_positive_generated = supply_noise(x_min = x_positive_cal, x_maj = x_negative)['generated']
                        
                        #diffusion
                        #x_positive_generated = supply_diffusion(x_min = x_positive_cal, x_maj = x_negative, diffusion_epochs=500)['generated']
                        
                        #Latent_SMOTE
                        #x_positive_generated = supply_latent_smote(x_min = x_positive_cal, x_maj = x_negative, n_components=20)['generated']

                        #baseline
                        if get_raw_data == 0:
                            x_positive_uncleaned = x_positive_generated
                            get_raw_data = 1

                        x_cal_train = np.vstack([x_positive_cal, x_negative])
                        y_cal_train = np.concatenate([np.ones(len(x_positive_cal)), np.zeros(len(x_negative))])
                        
                        cpsc = CPSC(delta,0.5,temperature) # delta,epsilon,temperature
                        cpsc.fit(x_cal_train = x_cal_train, y_cal_train=y_cal_train)
                        exce_labeled_idx, p_value_exce = cpsc.CPSC_clean(x_new = x_positive_generated, excellent_labeled_threshold = 0.9)
                        x_positive_generated_exce = x_positive_generated[exce_labeled_idx] # excellent generated samples

                        # stop iterating if no synthetic sample is retained this round (avoid infinite loop)
                        if len(exce_labeled_idx) == 0:
                            print(f"!!! [WARNING] no synthetic sample retained this round; stopping early (kept={len(x_positive_cal)}, target={int(len(x_negative) * break_threshold_low)}, delta={delta}, T={temperature})")
                            break
                        
                        #print("exce rate: ", len(x_positive_generated_exce)/len(x_positive_generated))

                        x_positive_cal = np.vstack([x_positive_cal, x_positive_generated_exce])
                        print(f"      round: generated={len(x_positive_generated)}, kept={len(x_positive_generated_exce)}, pool={len(x_positive_cal)}/{int(len(x_negative) * break_threshold_low)}")

                        #last round
                        if len(x_positive_cal) >= len(x_negative) * break_threshold_low :
                            break

                    #Initialize the models to be tested
                    #lda_base = LinearDiscriminantAnalysis(solver='lsqr')
                    #lr_base = LogisticRegression(max_iter=200)
                    #rf_base = RandomForestClassifier(n_estimators=100, random_state=42)
                    knn_base = KNeighborsClassifier(n_neighbors=5)
                    #svc_base = CalibratedClassifierCV(SVC(random_state=42), ensemble=False)
                    #qda_base = QuadraticDiscriminantAnalysis(reg_param=0.5)
                    
                    models = [knn_base]
                    model_names = ['KNN']
                    for idx in range(len(model_names)):
                        #print('Model: ',model_names[idx])
                        name = model_names[idx]
                        mdl_imbalance = models[idx]
                        mdl_raw = models[idx]
                        mdl_clean = models[idx]
                        mdl_noise = models[idx]
                        mdl_copy = models[idx]
                        
                        #Fit the model with imbalance data and evaluate the model on the validation set and test set
                        mdl_imbalance.fit(np.vstack([x_positive_down, x_negative]), 
                                np.concatenate([np.ones(len(x_positive_down)), np.zeros(len(x_negative))]))
                        
                        # use validation set to calculate 3 scores
                        y_pred_val_imbalance = mdl_imbalance.predict(x_val)
                        y_prob_val_imbalance = mdl_imbalance.predict_proba(x_val)[:,1]
                        imbalance_acc_val = accuracy_score(y_val, y_pred_val_imbalance)
                        imbalance_f1_score_val = f1_score(y_val, y_pred_val_imbalance)
                        imbalance_roc_auc_score_val = roc_auc_score(y_val, y_prob_val_imbalance)

                        # use test set to calculate 3 scores
                        y_pred_imbalance = mdl_imbalance.predict(x_test)
                        y_prob_imbalance = mdl_imbalance.predict_proba(x_test)[:,1]
                        imbalance_acc_test = accuracy_score(y_test, y_pred_imbalance)
                        imbalance_f1_score_test = f1_score(y_test, y_pred_imbalance)
                        imbalance_roc_auc_score_test = roc_auc_score(y_test, y_prob_imbalance)

                        #Fit the model with uncleaned data and evaluate the model on the validation set and test set
                        mdl_raw.fit(np.vstack([x_positive_uncleaned, x_positive_down, x_negative]), 
                                np.concatenate([np.ones(len(x_positive_uncleaned) + len(x_positive_down)), np.zeros(len(x_negative))]))
                        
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
                        mdl_clean.fit(np.vstack([x_positive_cal, x_negative]), 
                                np.concatenate([np.ones(len(x_positive_cal)), np.zeros(len(x_negative))]))
                        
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

                        # use noise data to calculate 3 scores
                        mdl_noise.fit(np.vstack([x_positive_generated_noise, x_positive_down, x_negative]), 
                                np.concatenate([np.ones(len(x_positive_generated_noise) + len(x_positive_down)), np.zeros(len(x_negative))]))
                        
                        # use validation set to calculate 3 scores
                        y_pred_val_noise = mdl_noise.predict(x_val)
                        y_prob_val_noise = mdl_noise.predict_proba(x_val)[:,1]
                        noise_acc_val = accuracy_score(y_val, y_pred_val_noise)
                        noise_f1_score_val = f1_score(y_val, y_pred_val_noise)
                        noise_roc_auc_score_val = roc_auc_score(y_val, y_prob_val_noise)

                        # use test set to calculate 3 scores
                        y_pred_noise = mdl_noise.predict(x_test)
                        y_prob_noise = mdl_noise.predict_proba(x_test)[:,1]
                        noise_acc_test = accuracy_score(y_test, y_pred_noise)
                        noise_f1_score_test = f1_score(y_test, y_pred_noise)
                        noise_roc_auc_score_test = roc_auc_score(y_test, y_prob_noise)

                        # use copy data to calculate 3 scores
                        mdl_copy.fit(np.vstack([x_positive_generated_copy, x_positive_down, x_negative]), 
                                np.concatenate([np.ones(len(x_positive_generated_copy) + len(x_positive_down)), np.zeros(len(x_negative))]))
                        
                        # use validation set to calculate 3 scores
                        y_pred_val_copy = mdl_copy.predict(x_val)
                        y_prob_val_copy = mdl_copy.predict_proba(x_val)[:,1]
                        copy_acc_val = accuracy_score(y_val, y_pred_val_copy)
                        copy_f1_score_val = f1_score(y_val, y_pred_val_copy)
                        copy_roc_auc_score_val = roc_auc_score(y_val, y_prob_val_copy)

                        # use test set to calculate 3 scores
                        y_pred_copy = mdl_copy.predict(x_test)
                        y_prob_copy = mdl_copy.predict_proba(x_test)[:,1]
                        copy_acc_test = accuracy_score(y_test, y_pred_copy)
                        copy_f1_score_test = f1_score(y_test, y_pred_copy)
                        copy_roc_auc_score_test = roc_auc_score(y_test, y_prob_copy)

                        results_dict['Delta'].append(delta)
                        results_dict['T'].append(temperature)
                        results_dict['Model'].append(name)
                        results_dict['Imbalance Acc Val'].append(imbalance_acc_val)
                        results_dict['Raw Acc Val'].append(raw_acc_val)
                        results_dict['Clean Acc Val'].append(clean_acc_val)
                        results_dict['Noise Acc Val'].append(noise_acc_val)
                        results_dict['Copy Acc Val'].append(copy_acc_val)
                        results_dict['Imbalance Acc Test'].append(imbalance_acc_test)
                        results_dict['Raw Acc Test'].append(raw_acc_test)
                        results_dict['Clean Acc Test'].append(clean_acc_test)
                        results_dict['Noise Acc Test'].append(noise_acc_test)
                        results_dict['Copy Acc Test'].append(copy_acc_test)
                        results_dict['Imbalance F1 Val'].append(imbalance_f1_score_val)
                        results_dict['Raw F1 Val'].append(raw_f1_score_val)
                        results_dict['Clean F1 Val'].append(clean_f1_score_val)
                        results_dict['Noise F1 Val'].append(noise_f1_score_val)
                        results_dict['Copy F1 Val'].append(copy_f1_score_val)
                        results_dict['Imbalance F1 Test'].append(imbalance_f1_score_test)
                        results_dict['Raw F1 Test'].append(raw_f1_score_test)
                        results_dict['Clean F1 Test'].append(clean_f1_score_test)
                        results_dict['Noise F1 Test'].append(noise_f1_score_test)
                        results_dict['Copy F1 Test'].append(copy_f1_score_test)
                        results_dict['Imbalance Roc Val'].append(imbalance_roc_auc_score_val)
                        results_dict['Raw Roc Val'].append(raw_roc_auc_score_val)
                        results_dict['Clean Roc Val'].append(clean_roc_auc_score_val)
                        results_dict['Noise Roc Val'].append(noise_roc_auc_score_val)
                        results_dict['Copy Roc Val'].append(copy_roc_auc_score_val)
                        results_dict['Imbalance Roc Test'].append(imbalance_roc_auc_score_test)
                        results_dict['Raw Roc Test'].append(raw_roc_auc_score_test)
                        results_dict['Clean Roc Test'].append(clean_roc_auc_score_test)
                        results_dict['Noise Roc Test'].append(noise_roc_auc_score_test)
                        results_dict['Copy Roc Test'].append(copy_roc_auc_score_test)
                        print(f"    [delta={delta}, T={temperature}] done: imbalance_AUROC={imbalance_roc_auc_score_test:.4f}, clean_AUROC={clean_roc_auc_score_test:.4f}, raw_AUROC={raw_roc_auc_score_test:.4f}")
            
            handle = 'Down Rate'+ str(down_rate) +'_Repeat' + str(repeat)
            directory = 'result_data'
            if not os.path.exists(directory):
                os.makedirs(directory)

            handle = os.path.join(directory, handle)
            df = pd.DataFrame(results_dict)
            df.to_csv(handle + '_Results.csv')



