import cv2
import pandas as pd
import Confusion_matrix
from other.root import *
from sklearn.model_selection import train_test_split
from Ghostnet import ghostnet_
from tensorflow.keras.utils import to_categorical


def prop(X_train, X_test, Y_train, Y_test):
    pred = ghostnet_(X_train, X_test, Y_train, Y_test)
    return pred

def ab_comp():
    feat = np.load('FEAT.npy',allow_pickle=True)
    label = np.load('Label.npy',allow_pickle=True)
    np.save('pre_evaluated/tp', 0.8)
    X_train, X_test, Y_train, Y_test = train_test_split(feat, label, train_size=0.8, random_state=0)
    np.save('pre_evaluated/Y_test', Y_test)
    pred = arraY_(prop(X_train, X_test, Y_train, Y_test), axis=0)

    c1 = Confusion_matrix.confu_matrix(Y_test.reshape(-1, 1), pred)

    clmn = ['Conv Shufflenet']
    indx = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'F_measure', 'MCC', 'NPV', 'FPR', 'FNR']
    val = np.array(c1)
    d = pd.DataFrame(val.transpose(), columns=clmn, index=indx)
    d.to_csv(f'pre_evaluated/ablation' + '.csv')
    return d

# ab_comp()
