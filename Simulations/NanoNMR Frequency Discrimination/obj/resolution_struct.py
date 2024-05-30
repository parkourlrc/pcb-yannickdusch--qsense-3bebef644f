import numpy as np
import matplotlib.pyplot as plt
import random
import time
from tensorflow import keras
from sklearn.model_selection import train_test_split

class SpinProbeResolution:  #sonde pour la simulation des mesures

    def __init__(self,g,sigma,theta,tlist,f1,f2):
        self.g = g #amplitude
        self.sigma = sigma
        self.theta = theta
        self.tlist = tlist
        self.OU_list_A1 = self.Ornstein_Uhlenbeck()
        self.OU_list_A2 = self.Ornstein_Uhlenbeck()
        self.OU_list_B1 = self.Ornstein_Uhlenbeck()
        self.OU_list_B2 = self.Ornstein_Uhlenbeck()
        self.f1 = f1
        self.f2 = f2


    def Ornstein_Uhlenbeck(self):
        OU_list = []
        delta_t = self.tlist[1] - self.tlist[0]
        for idx, t in enumerate(self.tlist):
            dW = np.random.normal(0,np.sqrt(delta_t))
            if idx == 0:
                OU_list.append(self.g)
            else:
                OU_list.append(OU_list[-1] - self.theta*OU_list[-1]*delta_t + self.sigma*dW)
        return OU_list


    def hamiltonian(self,t):
        idx = np.where(self.tlist==t)[0][0]
        return self.OU_list_A1[idx] * np.cos(self.f1*t) + self.OU_list_A2[idx] * np.cos(self.f2*t) - self.OU_list_B1[idx] * np.sin(self.f1*t) - self.OU_list_B2[idx] * np.sin(self.f2*t)


    def get_measures(self):
        measure_list = []
        for idx,t in enumerate(self.tlist):
            measure = self.hamiltonian(t)
            if measure > 0:
                measure_list.append(1)
            else:
                measure_list.append(0)
        return measure_list

class FullBayesianResolution:
    def __init__(self,f,hyp_delta,delta,sigma,theta,tlist,O_SPACE_SIZE):
        self.f = f
        self.hyp_delta = hyp_delta
        self.delta = delta
        self.f1 = f - delta/2
        self.f2 = f + delta/2
        self.g = 5/np.pi
        self.sigma = sigma
        self.theta = theta
        self.tlist = tlist
        self.Probe = SpinProbeResolution(self.g,self.sigma,self.theta,self.tlist,self.f1,self.f2)
        self.measure_list = self.Probe.get_measures()
        self.O_SPACE_SIZE = O_SPACE_SIZE

    def success_proba(self,t,Probe,delta):
        delta_t = self.tlist[1] - self.tlist[0]
        if delta == 0:
            f1 = f2 = self.f
        else:
            f1 = self.f - (delta / 2)
            f2 = self.f + (delta / 2)
        idx = np.where(self.tlist==t)[0][0]
        a1 = (Probe.OU_list_A1[idx]/f1) * (np.sin(f1*t) - np.sin(f1*(t-delta_t)))
        a2 = (Probe.OU_list_A2[idx]/f2) * (np.sin(f2*t) - np.sin(f2*(t-delta_t)))
        b1 = (Probe.OU_list_B1[idx]/f1) * (np.cos(f1*t) - np.cos(f1*(t-delta_t)))
        b2 = (Probe.OU_list_B2[idx]/f2) * (np.cos(f2*t) - np.cos(f2*(t-delta_t)))
        return (np.sin(a1+a2+b1+b2+(np.pi/2)))**2

    def likelihood_ratio(self,Probe,delta):
        sum = 0
        for idx,t in enumerate(self.tlist):
            sum += self.measure_list[idx]*np.log10(self.success_proba(t,Probe,delta)) + (1-self.measure_list[idx])*np.log10(1 - self.success_proba(t,Probe,delta))
        return sum

    def bayesian_discrimination(self):
        max_likelihood_1 = -np.inf
        max_likelihood_2 = -np.inf
        for _ in range(self.O_SPACE_SIZE):
            Probe1 = SpinProbeResolution(self.g,self.sigma,self.theta,self.tlist,self.f,self.f)
            likelihood1 = self.likelihood_ratio(Probe1,0)
            if likelihood1 > max_likelihood_1:
                max_likelihood_1 = likelihood1
            Probe2 = SpinProbeResolution(self.g,self.sigma,self.theta,self.tlist,self.f - (self.hyp_delta/2),self.f + (self.hyp_delta/2))
            likelihood2 = self.likelihood_ratio(Probe2,self.hyp_delta)
            if likelihood2 > max_likelihood_2:
                max_likelihood_2 = likelihood2
        if max_likelihood_1 > max_likelihood_2:
            return self.delta == 0
        else:
            return self.delta != 0

class CorrelationResolution:
    def __init__(self,f,hyp_delta,delta,sigma,theta,tlist,O_SPACE_SIZE):
        self.f = f
        self.hyp_delta = hyp_delta
        self.delta = delta
        self.f1 = f - delta/2
        self.f2 = f + delta/2
        self.g = 5/np.pi
        self.sigma = sigma
        self.theta = theta
        self.tlist = tlist
        self.Probe = SpinProbeResolution(self.g,self.sigma,self.theta,self.tlist,self.f1,self.f2)
        self.measure_list = self.Probe.get_measures()
        self.O_SPACE_SIZE = O_SPACE_SIZE
        self.k = 1

    def correlation_vector(self,measure_list):
        for idx,element in enumerate(measure_list):
            if element == 0:
                measure_list[idx] = -1
        Ck = []
        size = len(measure_list)
        for idx, _ in enumerate(measure_list[:-1]):
            Ck.append(measure_list[idx]*measure_list[(idx+self.k)])
        return Ck

    def correlation_discrimination(self):
        D1_min = np.inf
        D2_min = np.inf
        correlation_vector_unk = self.correlation_vector(self.measure_list)
        for _ in range(self.O_SPACE_SIZE):
            Probe1 = SpinProbeResolution(self.g,self.sigma,self.theta,self.tlist,self.f,self.f)
            measure_list1 = Probe1.get_measures()
            Probe2 = SpinProbeResolution(self.g,self.sigma,self.theta,self.tlist,self.f - (self.hyp_delta/2),self.f + (self.hyp_delta/2))
            measure_list2 = Probe2.get_measures()
            correlation_vector1 = self.correlation_vector(measure_list1)
            correlation_vector2 = self.correlation_vector(measure_list2)

            D1 = np.linalg.norm(np.subtract(correlation_vector_unk,correlation_vector1))
            D2 = np.linalg.norm(np.subtract(correlation_vector_unk,correlation_vector2))

            if D1 < D1_min:
                D1_min = D1
            if D2 < D2_min:
                D2_min = D2

        if D1_min < D2_min:
            return self.delta == 0
        else:
            return self.delta != 0


class DeepLearningResolution:
    def __init__(self,f,hyp_delta,sigma,theta,tlist,dataset_size):
        self.f = f
        self.hyp_delta = hyp_delta
        self.g = 5/np.pi
        self.sigma = sigma
        self.theta = theta
        self.tlist = tlist
        self.dataset_size = dataset_size
        model = keras.Sequential()
        model.add(keras.Input(shape=(len(tlist),)))
        model.add(keras.layers.Dense(20, activation='relu'))
        model.add(keras.layers.Dense(35, activation='relu'))
        model.add(keras.layers.Dense(1, activation='sigmoid'))
        model.compile(loss='mse')
        self.model = model

    def create_data_set(self):
        X = []
        for _ in range(self.dataset_size//2):
            Probe1 = SpinProbeResolution(self.g,self.sigma,self.theta,self.tlist,self.f,self.f)
            X.append(Probe1.get_measures())
        for _ in range(self.dataset_size//2):
            Probe2 = SpinProbeResolution(self.g,self.sigma,self.theta,self.tlist,self.f - (self.hyp_delta/2),self.f + (self.hyp_delta/2))
            X.append(Probe2.get_measures())
        y = [0 for _ in range(self.dataset_size//2)] + [1 for _ in range(self.dataset_size//2)]
        return X , y


    def train_and_get_results(self,X,y):
        X_train, X_test, y_train, y_test = train_test_split(X,y,test_size = 0.2)
        self.model.fit(X_train,y_train)
        y_results = self.model.predict(X_test)
        correct = 0
        for idx,result in enumerate(y_results):
            if result < 0.5:
                value = 0
            else:
                value = 1
            if value == y_test[idx]:
                correct += 1
        error = round(1 - (correct/len(y_results)),2)
        return error