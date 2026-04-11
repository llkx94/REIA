import numpy as np

class CPSC():
    '''
    The CPSC Class
    '''

    def __init__(self, delta, epsilon, t):
        self.delta = delta
        self.epsilon = epsilon
        self.t = t

    pass

    def fit(self, x_proper_train, y_proper_train, x_cal_train, y_cal_train):
        '''
        This function fit the CPSC model with the data and labels given by users
        :param X: the feature matrix of train set with shape (N, D), np.array
        :param Y: the label of the data of train label with shape (N,), np.array
        '''

        self.num_of_classes = None
        self.class_count = []

        self.dk = None
        self.dk_hat = None
        self.mean_x_k = []
        self.mean_x_overall = []
        self.mean_x_k_hat = []
        self.mean_squared_deviation = []
        self.squared_deviation_overall = []
        self.A_train = []
        self.A_test = []


        y_proper_train = y_proper_train.reshape(-1, )
        y_cal_train = y_cal_train.reshape(-1, )

        #y_train = np.concatenate([y_proper_train, y_cal_train])
        #x_train = np.concatenate([x_proper_train, x_cal_train])
        y_train = y_cal_train
        x_train = x_cal_train
        classes, self.class_count = np.unique(y_train, return_counts=True)
        self.num_of_classes = len(classes)
        self.mean_x_k, self.mean_x_overall = self.Calculate_raw_centroids(x_train, y_train)
        self.mean_x_k_hat, self.mean_squared_deviation = self.Calculate_nomalized_contrast(x_train,
                                                                                           y_train,
                                                                                           self.mean_x_k,
                                                                                           self.mean_x_overall,
                                                                                           self.delta)
        self.A_train = self.Calculate_A_train_1(x_cal_train, y_cal_train, self.mean_x_k_hat,
                                                self.mean_squared_deviation, self.t)

    def CPSC_clean(self, x_new, excellent_labeled_threshold = 0.9):
        '''
        This function cleans the training data by: 1) removing outliers; 2) flipping likely wrongly labeled data
        params:
        outlier_threshold: the threshold on the minimum p-value for all possible labels to be deemed as an outlier
        '''
        self.exce_labeled_idx = [] #Recording the indices that are well generated
        self.A_test, self.c_k, self.sigma_k_matrix = self.Calculate_A_test_1(x_new, self.mean_x_k_hat,
                                                                             self.mean_squared_deviation, self.t)
        self.p_value = self.Calculate_pvalue(self.A_train, self.A_test)
        threshold = excellent_labeled_threshold
        for i in range(self.p_value.shape[0]): #Check for each training datum
            p_value_array = self.p_value[i,:] #Select the p-values for all possible labels for the i-th test sample
            #print("p_value for this sample: ", p_value_array[1])
            if p_value_array[1] >= threshold: #Select those indices whose p_values are largest
                self.exce_labeled_idx.append(i) #Recording the indices that are well generated
                
        p_value_exce = self.p_value[:,1][self.exce_labeled_idx] #record those p_values for sorting

        return self.exce_labeled_idx, p_value_exce

    def Calculate_raw_centroids(self, X, Y):
        '''
        This function calculate the original centroids of the training data and labels given by users
        :param X: the feature matrix of train set with shape (N, D), np.array
        :param Y: the label of the data of train label with shape (N,), np.array
        '''

        self.mean_x_k = np.zeros((self.num_of_classes, X.shape[1]))  # x_k_bar matrix(K*D)
        for k in range(self.num_of_classes):
            self.mean_x_k[k] = np.mean(X[Y == k, :], axis=0)  # (1*D)

        self.mean_x_overall = np.mean(X, axis=0).reshape(1,-1)  # mean of features of all samples(1*D)

        return self.mean_x_k, self.mean_x_overall

    def Calculate_nomalized_contrast(self, X, Y, mean_x_k, mean_x_overall, delta):
        '''
        This function calculate the nomalized contrast of the training data and labels given by users
        :param X: the feature matrix of train set with shape (N, D), np.array
        :param Y: the label of the data of train label with shape (N,), np.array
        :param mean_x_k: the mean of 'class k' data, with shape (C,D), np.array
        :param mean_x_overall: the mean of all samples, with shape(1,D),np.array
        '''


        self.squared_deviation_overall = np.zeros((1,X.shape[1]))  # s^2 (1*D)

        for k in range(self.num_of_classes):
            squared_deviation_k = np.sum(np.multiply((X[Y == k, :] - mean_x_k[k]), (X[Y == k, :] - mean_x_k[k])), axis=0).reshape(1,-1)
            self.squared_deviation_overall += squared_deviation_k

        self.mean_squared_deviation = (1 / (
                X.shape[0] - self.num_of_classes)) * self.squared_deviation_overall  # Sj^2 (1*D)
        assert self.mean_squared_deviation.shape == (1,X.shape[1])

        self.standard_deviation = np.sqrt(self.mean_squared_deviation)  # Sj (1*D)

        self.dk = (mean_x_k - mean_x_overall) / (self.standard_deviation + 1e-7)  # Normalized contrast of class k, #2*D
        self.dk = np.nan_to_num(self.dk)

        # Shrunk class centroids

        self.dk_hat = np.multiply(np.sign(self.dk), np.maximum(np.abs(self.dk) - self.delta, 0))  # delta is a hyperparameter
        self.mean_x_k_hat = mean_x_overall + np.multiply(self.standard_deviation, self.dk_hat)  # shrunken contrast
        self.remained_feature_index=[i for i in range(self.dk_hat.shape[1]) if all(np.abs(self.dk_hat[:, i]) > 1e-4)]#the features whose d to centroids are all above zeros (<1e-4) after SC


        return self.mean_x_k_hat, self.mean_squared_deviation

    def Calculate_A_train_1(self, X, Y, mean_x_k_hat, mean_squared_deviation, t):
        '''
        This function calculate the nonconformity measurement with training data and labels given by users
        :param X: the feature matrix of train set with shape (N, D), np.array
        :param Y: the label of the data of train label with shape (N,), np.array
        :param mean_x_k_hat: the shrunk mean of 'class k' data, with shape (C,D), np.array
        :param mean_squared_deviation: the mean of squared_deviation among k centroids and overall centroid, with shape(1,D),np.array
        '''
        A_label = np.zeros(X.shape[0])
        for i in range(X.shape[0]):
            label = int(Y[i]) # 0 or 1
            c_k = np.zeros(self.num_of_classes)
            sigma_k = self.Calculate_sigma(X[i], mean_x_k_hat, mean_squared_deviation) # Discriminant score
            c_k = np.exp(sigma_k / t) / (np.sum(np.exp(sigma_k /t)) + 1e-7)  # softmax (1*K) to convert the discriminant score to the predicted probability
            if np.isnan(c_k).any(): #If one label is extremely likely
                c_k= np.zeros(self.num_of_classes)
                c_k[np.argmax(sigma_k)]=1
            A_label[i] = 0.5 - 0.5 * (c_k[label] - np.max(np.delete(c_k, label)))
        return A_label

    def Calculate_sigma(self, x_new, mean_x_k_hat, mean_squared_deviation):  # Input only a SINGLE sample once
        '''
        This function calculate the discriminant score of new samples given by users
        :param x_new: the feature matrix of test set with shape (N, D), np.array
        :param mean_x_k_hat: the shrunk mean of 'class k' data, with shape (C,D), np.array
        :param mean_squared_deviation: the mean of squared_deviation among k centroids and overall centroid, with shape(1,D),np.array
        '''
        sigma_k = np.zeros(self.num_of_classes)
        pi_k = self.class_count / np.sum(self.class_count)  # prior
        contrast = np.zeros((self.num_of_classes,mean_x_k_hat.shape[1]))
        for i in range(contrast.shape[0]):
           contrast[i] = x_new - mean_x_k_hat[i]
        #contrast = np.repeat(x_new,self.num_of_classes,axis=0) - mean_x_k_hat # Broadcast manually
        sigma_k = np.log(pi_k) - np.sum(0.5 * np.multiply(contrast, contrast) / (mean_squared_deviation + 1e-7), axis=1)
        return sigma_k  # (K,)

    def Calculate_A_test_1(self, x_new, mean_x_k_hat, mean_squared_deviation,t):  # Method 1_
        '''
        This function calculate the nonconformal measurement of new samples given by users. Difference from train: all posible labels need to be tested
        :param x_new: the feature matrix of test set with shape (N, D), np.array
        :param mean_x_k_hat: the shrunk mean of 'class k' data, with shape (C,D), np.array
        :param mean_squared_deviation: the mean of squared_deviation among k centroids and overall centroid, with shape(1,D),np.array
        '''

        c_k = np.zeros((x_new.shape[0], self.num_of_classes))  # possibility of k
        A_k = np.zeros((x_new.shape[0], self.num_of_classes))  # Noncomformity measurement
        self.sigma_k_matrix = np.empty((x_new.shape[0], self.num_of_classes))  # (N_test,K)

        for i in range(x_new.shape[0]):

            sigma_k = self.Calculate_sigma(x_new[i], mean_x_k_hat, mean_squared_deviation)
            self.sigma_k_matrix[i] = sigma_k

            c_k[i] = np.exp(sigma_k/t) / (np.sum(np.exp(sigma_k/t)) + 1e-7)  # (1*K)
            if np.isnan(c_k[i]).any():
                c_k[i]= np.zeros(self.num_of_classes)
                c_k[i][np.argmax(sigma_k)]=1

            for k in range(self.num_of_classes):
                A_k[i][k] = 0.5 - 0.5 * (c_k[i][k] - np.max(np.delete(c_k[i], k)))

        return A_k, c_k, self.sigma_k_matrix

    def Calculate_pvalue(self, A_train, A_test):
        '''
        This function calculate the p_value of new samples given by users
        :param A_train: the nonconformity measurement matrix of training set, with shape of (N, 1), np.array
        :param A_test: the nonconformity measurement matrix of test data, with shape (N,C), np.array
        '''

        self.p_value = np.zeros((A_test.shape[0], self.num_of_classes))
        for m in range(A_test.shape[0]):
            for n in range(self.num_of_classes):
                cnt = len(A_train[A_train >= A_test[m, n]])
                self.p_value[m, n] = (cnt + 1) / (len(A_train) + 1)
        return self.p_value