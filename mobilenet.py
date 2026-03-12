import tensorflow as tf
from tensorflow.keras.utils import to_categorical
# from keras.applications import vgg16, densenet, xception, mobilenet
from tensorflow.keras.applications import mobilenet
# from other.norm_ import *
# import support_fn
import Confusion_matrix
from other.root import *


####res(LDP):
from tensorflow.keras.optimizers import Adam
import os
an =0
import pandas as pd
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import logging
logging.getLogger('tensorflow').disabled = True
import warnings
warnings.filterwarnings("ignore")
sq1x1 = "squeeze1x1"
exp1x1 = "expand1x1"
exp3x3 = "expand3x3"
relu = "relu_"
import numpy as np
from pytictoc import TicToc


def mobilenet_(x_train, x_test, y_train, y_test):
    t = TicToc()
    t.tic()
    x_train,x_test=np.array(x_train),np.array(x_test)
    y_train,y_test=np.array(y_train),np.array(y_test)
    parameters = []
    batch_size = 32
    epochs = 1
    data_augmentation = True
    num_classes = len(np.unique(y_train))+1
    loss = 'categorical_crossentropy'
    learning = 0.0001
    eps = 1e-08
    beta = 0.966
    betaa = 0.999
    optimizer = 'adam'
    subtract_pixel_mean = True
    n = 3
    version = 1
    if version == 1:
        depth = n * 6 + 2
    elif version == 2:
        depth = n * 9 + 2
    predict = []
    for i in range(len(y_train)): predict.append(y_train[i])
    model_type = 'ResNet % dv % d' % (depth, version)
    input_shape = x_train.shape[1:]
    y_train = y_train.astype('int')
    x_train = x_train.astype('float32') / 255
    x_test = x_test.astype('float32') / 255
    y_test = y_test.astype('int')
    y_train = to_categorical(y_train, num_classes)
    # y_test = to_categorical(y_test, num_classes)
    def lr_schedule(epoch):
        lr = 0.25
        if epoch > 180:
            lr *= 0.5e-3
        elif epoch > 160:
            lr *= 1e-3
        elif epoch > 120:
            lr *= 1e-2
        elif epoch > 80:
            lr *= 1e-1
        return lr

####################### Mobile Net ############################
    print('Mobilenet')
    model = mobilenet.MobileNet(weights=None, include_top=False, classes=num_classes)
    # model.summary()
    # optimizer = Adam(lr=0.0001, beta_1=0.9, beta_2=0.997, epsilon=betaa)
    # model.compile(optimizer=optimizer, loss=loss, metrics=
    model.compile(optimizer='adam', loss=loss, metrics=['accuracy'])
    aa = y_train.shape
    # y_train_n = np.resize(y_train, (aa[0], 7, 7, 1024))
    bb = x_train.shape
    x_train_n = np.resize(x_train, (x_train.shape[0], 32, 32, 3))
    x_test_n = np.resize(x_test, (x_test.shape[0], 32, 32, 3))
    if an == 1:y_train_n = np.resize(y_train, (y_train.shape[0], 7, 7, y_train.shape[0])); model.fit(x_train_n, y_train_n, batch_size=batch_size, epochs=epochs, verbose=False)
    y_train = tf.keras.utils.to_categorical(y_train, num_classes)
    y_predict = arraY_(np.argmax(model.predict(x_test_n), axis=-1), axis=3)
    return Confusion_matrix.confu_matrix(y_test, y_predict), y_predict











