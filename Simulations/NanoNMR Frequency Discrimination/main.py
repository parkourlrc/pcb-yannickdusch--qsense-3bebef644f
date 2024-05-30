import os
import numpy as np
import matplotlib.pyplot as plt
import random
import time
import seaborn as sbn
import pandas as pd
from tensorflow import keras
import timeit
import sys
import argparse

from sklearn.model_selection import train_test_split
from obj.discri_struct import *
from obj.resolution_struct import *




delta_w_list = np.linspace(0.8e-3,2.5e-3,10)
tlist = np.linspace(0.5,500,1000)
delta_w_no_noise = [0.2e-3,0.3e-3,0.4e-3,0.5e-3,0.75e-3,1e-3,1.25e-3,1.75e-3,2.25e-3]
delta_w_noise = [0.2e-3,0.4e-3,0.6e-3,0.8e-3,1e-3,1.2e-3,1.4e-3,1.6e-3]
delta_w_all_noise = np.linspace(0.3e-3,3e-3,10)
NB_ITER = 100
g = 10/(2*np.pi)
w1 = 10/(2*np.pi)
PHI_SPACE_SIZE = 12
DATASET_SIZE = 5000
NOISE = 'none'


O_SPACE_SIZE = 800
SIGMA = (np.pi/10) * np.sqrt(4/(np.pi*256))
THETA = 1/256
tlist_reso = np.linspace(1,256,256)
delta_w_list_reso = [0.3e-2,0.5e-2,0.7e-2,0.9e-2,1.1e-2,1.3e-2]
RESO_DATASET_SIZE = 5000

delta_w_dict = {
'none':delta_w_no_noise,
'phase':delta_w_noise,
'magnetic':delta_w_noise,
'amplitude':delta_w_noise,
'all':delta_w_all_noise
}

title_dict = {
'none':'Discrimination Error Probability - No Noise',
'phase':'Discrimination Error Probability - Phase Noise',
'magnetic':'Discrimination Error Probability - Magnetic Noise',
'amplitude':'Discrimination Error Probability - Amplitude Noise',
'all':'Discrimination Error Probability - All Noises'
}

def bayesian_error_rate(delta_w):
    global PHI_SPACE_SIZE
    global NOISE
    success = 0
    w2 = w1 + delta_w
    for i in range(NB_ITER):
        w = random.choice([w1,w2])
        phi = random.uniform(0,2*np.pi)
        NewProbe = SpinProbe(g,w,phi)
        measure_list = NewProbe.get_measures(tlist,NOISE)
        Experiment = FullBayesianMethod(w1,delta_w,w,measure_list,tlist,PHI_SPACE_SIZE)
        if Experiment.bayesian_discrimination():
            success += 1
    return (1 - (success/NB_ITER))

def bayesian_discri_graph():
    global NOISE
    delta_w_list = delta_w_dict[NOISE]
    error_proba = []
    print(f"Mode: Discrimination\nAlgo: Bayesian\nNoise: {NOISE}\nNumber of Iteration per point: {NB_ITER}\nPhase set size: {PHI_SPACE_SIZE}")
    for idx, delta_w in enumerate(delta_w_list):
        err = round(bayesian_error_rate(delta_w),2)
        print(f"Probability error for a frequency of {round(delta_w*1000,2)} mrad/s (Point {idx+1}/{len(delta_w_list)}): {err}" )
        error_proba.append(err)
    new_delta_w_list = [delta_w*1000 for delta_w in delta_w_list]
    plt.plot(new_delta_w_list,error_proba)
    plt.ylim(ymin=0)
    plt.ylabel('Error Rate')
    plt.xlabel('Δω (mrad/s)')
    plt.title("Bayesian Method -" +title_dict[NOISE])
    plt.show()

def correlation_error_rate(delta_w):
    global NOISE
    success = 0
    w2 = w1 + delta_w
    for i in range(NB_ITER):
        w = random.choice([w1,w2])
        phi = random.uniform(0,2*np.pi)
        NewProbe_w = SpinProbe(g,w,phi)
        measure_list_w = NewProbe_w.get_measures(tlist,NOISE)
        Experiment = CorrelationMethod(w1,delta_w,w,measure_list_w,tlist,PHI_SPACE_SIZE,NOISE)
        if Experiment.correlation_discrimination():
            success += 1
    return (1 - (success/NB_ITER))

def correlation_discri_graph():
    global NOISE
    delta_w_list = delta_w_dict[NOISE]
    error_proba = []
    print(f"Mode: Discrimination\nAlgo: Correlation\nNoise: {NOISE}\nNumber of Iteration per point: {NB_ITER}\nPhase set size: {PHI_SPACE_SIZE}")
    for delta_w in delta_w_list:
        error_proba.append(correlation_error_rate(delta_w))
    print(error_proba)
    new_delta_w_list = [delta_w*1000 for delta_w in delta_w_list]
    plt.plot(new_delta_w_list,error_proba)
    plt.ylim(ymin=0)
    plt.ylabel('Error Rate')
    plt.xlabel('Δω (mrad/s)')
    plt.title("Correlation Method -" +title_dict[NOISE])
    plt.show()

def DL_error_rate(delta_w):
    global NOISE
    Experiment = DeepLearningMethod(w1,delta_w,DATASET_SIZE,tlist)
    X,y = Experiment.create_data_set(NOISE,tlist)
    return Experiment.train_and_get_results(X,y)

def DL_discri_graph():
    global NOISE
    delta_w_list = delta_w_dict[NOISE]
    error_proba = []
    print(f"Mode: Discrimination\nAlgo: Deep Learning\nNoise: {NOISE}\nNumber of Iteration per point: {NB_ITER}\nDataset Size: {DATASET_SIZE}\n")
    for delta_w in delta_w_list:
        error_proba.append(DL_error_rate(delta_w))
    print(error_proba)
    new_delta_w_list = [delta_w*1000 for delta_w in delta_w_list]
    plt.plot(new_delta_w_list,error_proba)
    plt.ylim(ymin=0)
    plt.ylabel('Error Rate')
    plt.xlabel('Δω (mrad/s)')
    plt.title("Deep Learning Method -" +title_dict[NOISE])
    plt.show()

def discri_graph_all():
    global NOISE
    print(f"Mode: Discrimination\nAlgo: All 3\nNoise: {NOISE}\nNumber of Iteration per point: {NB_ITER}\nDeep Learning Dataset Size: {DATASET_SIZE}\nPhase set size: {PHI_SPACE_SIZE}")
    delta_w_list = delta_w_dict[NOISE]
    title = title_dict[NOISE]
    error_proba_bayes = []
    error_proba_corr = []
    error_proba_dl = []
    for delta_w in delta_w_list:
        error_proba_bayes.append(bayesian_error_rate(delta_w))
        error_proba_corr.append(correlation_error_rate(delta_w))
        error_proba_dl.append(DL_error_rate(delta_w))
    new_delta_w_list = [delta_w * 1000 for delta_w in delta_w_list]
    df = pd.DataFrame({'Δω (mrad/s)' : new_delta_w_list,
    'Full Bayesian':error_proba_bayes,
    'Correlation':error_proba_corr,
    'Deep Learning':error_proba_dl})
    sbn.lineplot(x='Δω (mrad/s)', y='Full Bayesian', label = 'Full Bayesian', data=df,marker = 'o',color='g')
    sbn.lineplot(x='Δω (mrad/s)', y='Correlation', label = 'Correlation', data=df,marker = 's',color='b')
    sbn.lineplot(x='Δω (mrad/s)', y='Deep Learning', label = 'Deep Learning', data=df,marker = 'h',color='r')
    plt.title(title)
    plt.ylabel('Error Rate')
    plt.xlabel('Δω (mrad/s)')
    plt.legend()
    plt.show()


def bayesian_reso_error_rate(delta):
    success = 0
    for i in range(NB_ITER):
        real_delta = random.choice([0,delta])
        Experiment = FullBayesianResolution(w1,delta,real_delta,SIGMA,THETA,tlist_reso,O_SPACE_SIZE)
        if Experiment.bayesian_discrimination():
            success += 1
    return (1 - (success/NB_ITER))


def bayes_graph_reso():
    error_proba = []
    print(f"Mode: Resolution\nAlgo: Bayesian\nNumber of Iteration per point: {NB_ITER}\nOrnstein-Uhlenbeck processes set size: {O_SPACE_SIZE}\n")
    for delta_w in delta_w_list_reso:
        a = bayesian_reso_error_rate(delta_w)
        print(a)
        error_proba.append(a)
    new_delta_w_list = [delta_w*1000 for delta_w in delta_w_list_reso]
    plt.plot(new_delta_w_list,error_proba)
    plt.ylim(ymin=0)
    plt.ylabel('Error Rate')
    plt.xlabel('Δω (mrad/s)')
    plt.title('Bayesian Method - Resolution Error Probability')
    plt.show()

def correlation_reso_error_rate(delta):
    success = 0
    for i in range(NB_ITER):
        real_delta = random.choice([0,delta])
        Experiment = CorrelationResolution(w1,delta,real_delta,SIGMA,THETA,tlist_reso,O_SPACE_SIZE)
        if Experiment.correlation_discrimination():
            success += 1
    return (1 - (success/NB_ITER))

def correlation_graph_reso():
    error_proba = []
    print(f"Mode: Resolution\nAlgo: Correlation\nNumber of Iteration per point: {NB_ITER}\nOrnstein-Uhlenbeck processes set size: {O_SPACE_SIZE}\n")
    for delta_w in delta_w_list_reso:
        a = correlation_reso_error_rate(delta_w)
        print(a)
        error_proba.append(a)
    new_delta_w_list = [delta_w*1000 for delta_w in delta_w_list_reso]
    plt.plot(new_delta_w_list,error_proba)
    plt.ylim(ymin=0)
    plt.ylabel('Error Rate')
    plt.xlabel('Δω (mrad/s)')
    plt.title('Correlation Method - Resolution Error Probability')
    plt.show()

def DL_reso_error_rate(delta):
    Experiment = DeepLearningResolution(w1,delta,SIGMA,THETA,tlist,RESO_DATASET_SIZE)
    X,y = Experiment.create_data_set()
    return Experiment.train_and_get_results(X,y)

def DL_graph_reso():
    error_proba = []
    print(f"Mode: Resolution\nAlgo: Deep Learning\nNumber of Iteration per point: {NB_ITER}\nDataset size: {RESO_DATASET_SIZE}\n")
    for delta_w in delta_w_list_reso:
        error_proba.append(DL_reso_error_rate(delta_w))
    print(error_proba)
    new_delta_w_list = [delta_w*1000 for delta_w in delta_w_list_reso]
    plt.plot(new_delta_w_list,error_proba)
    plt.ylim(ymin=0)
    plt.ylabel('Error Rate')
    plt.xlabel('Δω (mrad/s)')
    plt.title('Deep Learning Method - Resolution Error Probability')
    plt.show()


def reso_graph_all():
    delta_w_list = delta_w_list_reso
    title = 'Resolution Error Probability'
    print(f"Mode: Resolution\nAlgo: All\nNumber of Iteration per point: {NB_ITER}\nDataset size: {RESO_DATASET_SIZE}\nOrnstein-Uhlenbeck processes set size: {O_SPACE_SIZE}\n")
    error_proba_bayes = []
    error_proba_corr = []
    error_proba_dl = []
    for delta_w in delta_w_list:
        error_proba_bayes.append(bayesian_reso_error_rate(delta_w))
        error_proba_corr.append(correlation_reso_error_rate(delta_w))
        error_proba_dl.append(DL_reso_error_rate(delta_w))
    new_delta_w_list = [delta_w * 1000 for delta_w in delta_w_list]
    df = pd.DataFrame({'Δω (mrad/s)' : new_delta_w_list,
    'Full Bayesian':error_proba_bayes,
    'Correlation':error_proba_corr,
    'Deep Learning':error_proba_dl})
    sbn.lineplot(x='Δω (mrad/s)', y='Full Bayesian', label = 'Full Bayesian', data=df,marker = 'o',color='g')
    sbn.lineplot(x='Δω (mrad/s)', y='Correlation', label = 'Correlation', data=df,marker = 's',color='b')
    sbn.lineplot(x='Δω (mrad/s)', y='Deep Learning', label = 'Deep Learning', data=df,marker = 'h',color='r')
    plt.title(title)
    plt.ylabel('Error Rate')
    plt.xlabel('Δω (mrad/s)')
    plt.legend()
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Frequency discrimination in nano-NMR graphs generation')
    parser.add_argument('mode',help='"disc" for discrimination or "reso" for resolution')
    parser.add_argument('algo',help='The discrimination method. Possible values: "bayes", "corr", "dl", "all"')
    parser.add_argument('-n',dest = 'NB_ITER',type = int,help='Number of iteration. Default: 100')
    parser.add_argument('-noise',help='The noise, for disc mode. Possible values: "none", "phase", "magnetic", "amplitude", "all"')
    parser.add_argument('-pss',dest = 'PHI_SPACE_SIZE',type = int,help='Number of phi generated for bayes and corr methods. Default: 12')
    parser.add_argument('-ds',dest = 'DATASET_SIZE',type = int,help='Number of elements used to train the neural network for the DL method. Default: 5000')
    parser.add_argument('-oss',dest = 'O_SPACE_SIZE',type = int,help='Number of O-U processes generated for resolution. Default: 800')
    args = parser.parse_args()
    if args.NB_ITER != None:
        NB_ITER = args.NB_ITER
    if args.noise != None:
        NOISE = args.noise
    if args.PHI_SPACE_SIZE != None:
        PHI_SPACE_SIZE = args.PHI_SPACE_SIZE
    if args.DATASET_SIZE != None:
        DATASET_SIZE = RESO_DATASET_SIZE = args.DATASET_SIZE
    if args.O_SPACE_SIZE != None:
        O_SPACE_SIZE = args.O_SPACE_SIZE
    if args.mode == 'disc':
        if args.algo == 'bayes':
            bayesian_discri_graph()
        elif args.algo == 'corr':
            correlation_discri_graph()
        elif args.algo == 'dl':
            DL_discri_graph()
        elif args.algo == 'all':
            discri_graph_all()
        else:
            print('Unknown algo. Must be either "bayes", "corr", "dl" or "all".')
    elif args.mode == 'reso':
        if args.algo == 'bayes':
            bayes_graph_reso()
        elif args.algo == 'corr':
            correlation_graph_reso()
        elif args.algo == 'dl':
            DL_graph_reso()
        elif args.algo == 'all':
            reso_graph_all()
        else:
            print('Unknown algo. Must be either "bayes", "corr", "dl" or "all".')
    else:
        print('Unknown mode. Must be "disc" or "reso".')


