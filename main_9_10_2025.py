import cv2
import numpy as np
import pandas as pd
import popup, result
import Confusion_matrix
import tensorflow as tf
from other.root import *
from other.ab import *
from pytictoc import TicToc
from comparision import ab_comp
from colorama import Fore, init
from Ghostnet import ghostnet_
import matplotlib.pyplot as plt
from mobilenet import mobilenet_
from shufflenet import shufflenet_
from PCNN import conv_parallel_Cnn
from Squeezenet import csqueezenet_
from map_reducer import simulate_mapreduce
from tensorflow.keras.models import Sequential
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from numpy import mean, median, std, min, max, array as ar
from tensorflow.keras.layers import Dense, Dropout, Input, Conv2D, MaxPooling2D, Flatten, GlobalAveragePooling2D, concatenate,\
    LSTM, Bidirectional, GRU, Conv1D, MaxPooling1D
import warnings
warnings.filterwarnings(action='ignore')
an =0
pre_process = True


def full_analysis():
    if pre_process:
        def minmax_normalization(data):
            normalization = (data - min(data)) / (max(data) - min(data))
            return normalization

        def data_create():
            df = pd.read_csv(f'Dataset/UNSW_NB15_training-set.csv')
            col = ['proto', 'service', 'state']
            for i in range(len(col)):
                le = LabelEncoder()
                df[col[i]] = le.fit_transform(df[col[i]])
            data = np.array(df)
            lab = data[:, -1].astype('float')
            Data = data[:, 0:-2].astype('float')
            c0 = np.where(lab == 0)[0]
            c1 = np.where(lab == 1)[0]
            d1_ = Data[c0]
            d2_ = Data[c1]
            l1 = lab[c0]
            l2 = lab[c1]
            data_ = np.concatenate((d1_, d2_[:37000]), axis=0)
            t = TicToc()
            t.tic()
            ###~~~~~~~Map Reduce Framework~~~~~~~###
            mapper_reducer = simulate_mapreduce(data_)
            T = (t.tocvalue())
            d1 = mapper_reducer[0]
            d2 = mapper_reducer[1]
            d3 = mapper_reducer[2]
            ###----MinMax Normalization--------
            minmax1, minmax2, minmax3 = [], [], []
            for dat1, dat2 in zip(d1, d2):
                minmax1.append(minmax_normalization(dat1))
                minmax2.append(minmax_normalization(dat2))
            for dat3 in d3:
                minmax3.append(minmax_normalization(dat3))
            minmax_norm = np.concatenate((np.array(minmax1), np.array(minmax2), np.array(minmax3)), axis=0)
            pre_data = minmax_norm
            label = np.concatenate((l1, l2[:37000]), axis=0)
            np.save('Data', data_)
            np.save('Label', label)
            np.save('pre_data', pre_data)
            time_ = [T, T, T]
            clmn = ['24667', '24667', '24666']
            indx1 = ['Computation Time(sec)']
            globals()['df_' + lpstr] = pd.DataFrame(time_, columns=indx1, index=clmn)
            frames = [df_]
            df_1 = pd.concat(frames, axis=0)
            df_1.to_csv(f'pre_evaluated/computation time.csv')

        # data_create()
        Data = np.load('Data.npy', allow_pickle=True)
        pre_data = np.load('pre_data.npy', allow_pickle=True)

        ## Final Feature
        FEAT = pre_data
        Feat1 = Data
        np.save('FEAT', FEAT)
        np.save('Feat1', Feat1)

    def stat_analysis(xx):
        mn = mean(xx, axis=0).reshape(-1, 1)
        mdn = median(xx, axis=0).reshape(-1, 1)
        std_dev = std(xx, axis=0).reshape(-1, 1)
        mi = min(xx, axis=0).reshape(-1, 1)
        mx = max(xx, axis=0).reshape(-1, 1)
        return np.concatenate((mn, mdn, std_dev, mi, mx), axis=1)


    def Bilstm():
        print('Bilstm')
        np.random.seed(7)
        train_X = X_train.reshape(-1, X_train.shape[1], 1)
        test_X = X_test.reshape(-1, X_train.shape[1], 1)
        model = Sequential()
        model.add(LSTM(128, input_shape=(train_X.shape[1], train_X.shape[2]), return_sequences=True))
        model.add(Bidirectional(LSTM(128)))
        model.add(Dropout(0.2))
        # number of features on the output
        model.add(Dropout(0.2))
        model.add(Dense(ln, activation='softmax'))
        model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
        model.summary()
        if an == 1: model.fit(train_X, Y_train, epochs=25, batch_size=10, verbose=0)
        pred = arraY_(model.predict(test_X), axis=2)
        return Confusion_matrix.confu_matrix(Y_test, pred), pred

    def CNN_():
        print('CNN')
        train_data = X_train.astype('float32')
        test_data = X_test.astype('float32')
        train_data = train_data / np.max(train_data)
        test_data = test_data / np.max(test_data)
        train_x = train_data[:, :, np.newaxis]
        train_y = tf.keras.utils.to_categorical(Y_train)
        test_x = test_data[:, :, np.newaxis]
        test_y = tf.keras.utils.to_categorical(Y_test)
        verbose, epochs, batch_size = 0, 2, 32
        n_timesteps, n_features, n_outputs = train_x.shape[1], train_x.shape[2], train_y.shape[1]
        model = Sequential()
        model.add(Conv1D(32, kernel_size=3, activation='relu', input_shape=(n_timesteps, n_features)))
        model.add(MaxPooling1D(pool_size=1))
        model.add(Conv1D(32, kernel_size=1, activation='relu'))
        model.add(Conv1D(64, kernel_size=1, activation='relu'))
        model.add(MaxPooling1D(pool_size=1))
        model.add(Conv1D(32, kernel_size=1, activation='relu'))
        model.add(Conv1D(64, kernel_size=1, activation='relu'))
        model.add(MaxPooling1D(pool_size=1))
        model.add(Flatten())
        model.add(Dense(100, activation='relu'))
        model.add(Dense(ln, activation='softmax'))
        model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
        print(model.summary())
        model.fit(train_x, train_y, epochs=2, batch_size=batch_size, verbose=0)
        y_predict = np.argmax(model.predict(test_x), axis=-1)
        pred = arraY_(y_predict, axis=6)
        return Confusion_matrix.confu_matrix(Y_test, pred), pred

    def prop():
        from mod_ghostnet import ghostnet_
        pred = ghostnet_(X_train, X_test, Y_train, Y_test)
        return Confusion_matrix.confu_matrix(Y_test, pred), pred

    run = False
    if run:
        learn_percent, learning_percentage = [0.6, 0.7, 0.8, 0.9], ['60', '70', '80', '90']
        feat = np.load('FEAT.npy', allow_pickle=True)
        label = np.load('Label.npy', allow_pickle=True).flatten()
        ln = len(set(label))
        for lp, lpstr in zip(learn_percent, learning_percentage):
            np.save('pre_evaluated/tp', lp)
            feat = np.nan_to_num(feat)
            featt = feat / np.max(feat)
            X_train, X_test, Y_train, Y_test = train_test_split(featt, label.reshape(-1, 1), train_size=lp,
                                                                random_state=0)
            np.save('pre_evaluated/Y_test', Y_test)
            classifier = (ar([prop(), CNN_(), mobilenet_(X_train, X_test, Y_train, Y_test), csqueezenet_(X_train, X_test, Y_train, Y_test),
                              Bilstm(), shufflenet_(X_train, X_test, Y_train, Y_test), conv_parallel_Cnn(X_train, X_test, Y_train, Y_test)]))
            result_ = ar([classifier[i][0] for i in range(len(classifier))])
            pred = np.array([classifier[i][1] for i in range(len(classifier))])
            metric = abs__(result_)
            np.save(f'pre_evaluated/pred_label{lpstr}', pred)
            np.save(f'pre_evaluated/act_label{lpstr}', Y_test)
            clmn = ['Proposed', 'CNN', 'Mobilenet', 'Squeezenet', 'Bi-LSTM', 'Shufflenet', 'PCNN']
            indx = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'F_measure', 'MCC', 'NPV', 'FPR', 'FNR']
            globals()['df' + lpstr] = pd.DataFrame(metric.transpose(), columns=clmn, index=indx)

        key = ['60', '70', '80', '90']
        frames = [df60, df70, df80, df90]
        df1 = pd.concat(frames, keys=key, axis=0)
        df1.to_csv(f'pre_evaluated/Classifier.csv')

        # ablation = ab_comp()
        # X = pd.read_csv(f'pre_evaluated/saved/Classifier.csv', header=0, index_col=1, error_bad_lines=False).iloc.obj[
        #         'Prop'][-9:]
        # X = X.values
        # com = np.concatenate((X.reshape(-1, 1), ablation.values), axis=1)
        # df = pd.DataFrame(com, columns=['Prop', 'Conv Ghostnet'],
        #                   index=['Sensitivity', 'Accuracy', 'Specificity', 'Precision', 'F_measure', 'MCC', 'NPV', 'FPR', 'FNR', 'FDR', 'FOR'])
        # df.to_csv(f'pre_evaluated/ablation' + '.csv')

    def line_graph(X, clr=None, index=None, xlabel=None, ylabel=None, case=None):
        plt.style.use('grayscale')
        plt.figure(figsize=(8.5, 6))
        plt.rc('font', weight='bold')
        markers = ['p', '^', 'o', 'd', '>', 'h', 's']
        clrs = ['blue', 'r', 'springgreen', 'tab:orange', 'gray', 'tab:brown', 'yellow', 'deeppink']
        for i in range(X.shape[1]):
            plt.plot(X[:, i], color=clrs[i], linestyle='solid', linewidth=3,
                     marker=markers[i], markerfacecolor=clr[i], markersize=15, label=index[i])
        plt.xlabel(xlabel, fontname='Times New Roman', weight='bold', size=20)
        plt.ylabel(ylabel, fontname='Times New Roman', weight='bold', size=20)
        plt.xticks([r for r in range(4)],
                   ['60', '70', '80', '90'])
        plt.grid(color='r', linestyle=':', linewidth=0.5)
        plt.subplots_adjust(bottom=0.25)
        plt.legend(loc='lower center', bbox_to_anchor=(0.5, -0.4), fontsize=11, ncol=4,
                   frameon=True, framealpha=1, edgecolor='k', fancybox=True)
        plt.xticks(size=14, weight='bold')
        plt.yticks(size=14, weight='bold')
        plt.grid(True, which='major', axis='both', linestyle='-', linewidth=0.75, zorder=0)
        plt.grid(True, which='minor', axis='both', linestyle=':', linewidth=0.5, zorder=0)
        for spine in plt.gca().spines.values():
            spine.set_linewidth(3)
        # Enable minor ticks
        plt.minorticks_on()
        plt.savefig(f'Result/{ylabel}.png')


    print('\t\t\t\t\t', Fore.LIGHTYELLOW_EX + 'Results')
    print('\t\t\t\t\t', Fore.LIGHTYELLOW_EX + '*******')

    column = ['TL-GhostNet', 'RNN', 'Lenet', 'Googlenet', 'Bi-GRU', 'LSTM', 'Alexnet']
    plot_result = pd.read_csv(f'pre_evaluated/saved/Classifier.csv', index_col=[0, 1])
    plot_result.columns = column

    key = [60, 70, 80, 90]
    df1 = pd.read_csv(f'pre_evaluated/saved/Classifier.csv', index_col=[0, 1])
    stat = df1.loc[(key, ['Accuracy']), :].values
    stat = stat_analysis(stat).transpose()
    df_ = pd.DataFrame(stat, ['Mean', 'Median', 'Std-Dev', 'Min', 'Max'],
                       ['TL-GhostNet', 'RNN', 'Lenet', 'Googlenet', 'Bi-GRU', 'LSTM', 'Alexnet'])
    df_.to_csv(f'pre_evaluated/saved/statistical analysis.csv')

    print('\n\t\t\t\t\t', Fore.LIGHTRED_EX + 'Statistical Feature-Accuracy ')
    print('\t\t\t\t\t', Fore.LIGHTRED_EX + '*************************** ')
    df_.to_csv(f'Result/statistical analysis-Accuracy.csv')
    print(df_.to_markdown())

    print('\n\t\t\t\t\t', Fore.LIGHTGREEN_EX + 'Ablation Analysis-80% ')
    print('\t\t\t\t\t', Fore.LIGHTGREEN_EX + '***************** ')
    ab = pd.read_csv(f'pre_evaluated/saved/ablation.csv', index_col=[0])
    ab.to_csv(f'Result/Ablation_80%.csv')
    print(ab.to_markdown())

    print('\n\t\t\t\t\t', Fore.LIGHTGREEN_EX + 'Computation Time')
    print('\t\t\t\t\t', Fore.LIGHTGREEN_EX + '***************** ')
    ct = pd.read_csv(f'pre_evaluated/saved/computation time.csv', index_col=[0])
    ct.to_csv(f'Result/computation time.csv')
    print(ct.to_markdown())

    indx = ['Sensitivity', 'Specificity', 'Accuracy', 'Precision', 'F_measure', 'MCC', 'NPV', 'FPR', 'FNR']

    for i in range(60, 91, 10):
        avg = plot_result.loc[i, :]
        avg.reset_index(drop=True, level=0)
        avg.to_csv(f'Result/' + str(i) + '.csv')
        print('\n\t', Fore.MAGENTA + str(i))
        print(avg.to_markdown())

    # Analysis plot
    for idx, jj in enumerate(indx):
        colors = ['deeppink', 'c', 'crimson', 'tab:olive', 'navy', 'tab:pink', 'olivedrab',
                  'goldenrod']  # colors = ['deeppink', 'goldenrod', 'tab:brown', 'mediumpurple', 'c', 'r', 'springgreen', 'tab:orange']
        new_ = plot_result.loc[([60, 70, 80, 90], [jj]), :]
        new_.reset_index(drop=True, level=1, inplace=True)
        new = new_.values
        line_graph(new, clr=colors, index=column, xlabel='Training Data(%)',
                   ylabel=indx[idx])

    plt.show()


init(autoreset=True)
popup.popup(full_analysis, result.result)