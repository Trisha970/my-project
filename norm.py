import numpy as geek
import numpy as np


def var_ar(feat,label):
    feat=feat+label.reshape(-1,1)
    return feat
def var_ar_arg(feat):
    c=geek.delete(feat, slice(645,860), axis=0)
    label=np.zeros((1075))
    label[0:215]=0;label[215:430]=1;label[430:645]=2;label[645:860]=3;label[860:1075]=4
    return c,label