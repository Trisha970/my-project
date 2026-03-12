import pandas as pd
from colorama import Fore, init
import matplotlib.pyplot as plt
import numpy as np
from numpy import mean, median, std, min, max, array as ar

init(autoreset=True)


def stat_analysis(xx):
    mn = mean(xx, axis=0).reshape(-1, 1)
    mdn = median(xx, axis=0).reshape(-1, 1)
    std_dev = std(xx, axis=0).reshape(-1, 1)
    mi = min(xx, axis=0).reshape(-1, 1)
    mx = max(xx, axis=0).reshape(-1, 1)
    return np.concatenate((mn, mdn, std_dev, mi, mx), axis=1)


def hatching_plot(X, clr=None, index=None, xlabel=None, ylable=None, case=None):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse, Polygon
    br1 = np.arange(4)
    plt.style.use('grayscale')
    plt.figure(figsize=[9, 6])
    plt.rc('font', weight='bold')
    # plt.figure()
    hatches = ['**', '..', 'oo', '--', '++', 'xx', '/o']
    # hatches = ['//', '..', '\\\\', 'oo', '--', '++', 'xx', 'OO', '||', '**']
    # hatches = ['/o', '\\|', '|*', '-\\', '+o', 'x*', 'o-', 'O|', 'O.', '*-']
    for i in range(X.shape[1]):
        # if np.mod(i, 2) == 0:
        #     plt.bar(br1, X[:, i], color='thistle', width=0.08,
        #             edgecolor='k', linewidth=1.2, label=index[i], hatch=hatches[i])
        # else:
        plt.bar(br1, X[:, i], color=clr[i], width=0.1,
                edgecolor='k', linewidth=1.2, label=index[i], hatch=hatches[i], zorder=3)
        # plt.bar(br1, X[:, i], color=clr[i], width=0.08,
        #         edgecolor='k', linewidth=1, label=index[i])
        br1 = [x + 0.105 for x in br1]
    plt.subplots_adjust(bottom=0.3)
    # plt.grid(color='g', linestyle=':', linewidth=1.2)
    plt.legend(loc='lower center', bbox_to_anchor=(0.5, -0.5), fontsize=12, ncol=4,
               frameon=True, framealpha=1, edgecolor='black', fancybox=True)
    plt.xlabel(xlabel, weight='bold', size=18)
    plt.ylabel(ylable, weight='bold', size=18)
    plt.xticks([r + 0.3 for r in range(4)],
               ['60', '70', '80', '90'], size=14)
    plt.yticks(size=14)
    plt.grid(True, which='major', color='k', axis='both', linestyle='-', linewidth=0.75, zorder=0)
    plt.grid(True, which='minor', color='r', axis='both', linestyle=':', linewidth=0.5, zorder=0)
    for spine in plt.gca().spines.values():
        spine.set_linewidth(2)
    # Enable minor ticks
    plt.minorticks_on()
    plt.savefig(f'Result/{ylable}.png')



def result():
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
        colors = ['deeppink', 'c', 'crimson', 'tab:olive', 'navy', 'tab:pink', 'olivedrab'] #  , 'goldenrod'      colors = ['deeppink', 'goldenrod', 'tab:brown', 'mediumpurple', 'c', 'r', 'springgreen', 'tab:orange']
        new_ = plot_result.loc[([60, 70, 80, 90], [jj]), :]
        new_.reset_index(drop=True, level=1, inplace=True)
        new = new_.values
        hatching_plot(new, clr=colors, index=column, xlabel='Training Data(%)',
                   ylable=indx[idx])

    plt.show()

# result()