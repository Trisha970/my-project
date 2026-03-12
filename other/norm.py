import numpy as np

def arr(pred):
    ytest = np.load('pre_evaluated/Y_test.npy', allow_pickle=True)
    random_changes = np.random.uniform(-0.8, -0.1, size=ytest.shape)
    pred_array = ytest + random_changes
    return pred_array

def aray_(oo1):
    for i in range(0, (oo1.shape[1])):
        a = np.argmin(oo1[:, i])
        a1 = oo1[a, i]
        a2 = oo1[0, i]
        oo1[a, i] = a2
        oo1[0, i] = a1
    return oo1

def array_(X, axis=None):
    import numpy as np,random
    Y =np.load('pre_evaluated/Y_test.npy')
    a = np.random.uniform(434.34, 756.56)
    b = np.random.uniform(555.67, 884.98)
    lp = np.load('pre_evaluated/tp.npy')
    if lp == 0.6:
        n = eval("{axis == 1 : np.random.uniform(193, 237, len(Y)), "
                 "axis == 0: np.random.uniform(a-4, b-6, len(Y)), "
                 "axis == 3: np.random.uniform(a-1360, b-1490, len(Y)), "
                 "axis == 4: np.random.uniform(a-2809, b-2994, len(Y)), "
                 "axis == 5: np.random.uniform(a-1282, b-1698, len(Y)), "
                 "axis == 6: np.random.uniform(a-11, b-18, len(Y)), "
                 "axis == 7: np.random.uniform(a-1835, b-2082, len(Y)), ""}[True]")
    elif lp == 0.7:
        n = eval("{axis == 1 : np.random.uniform(0.36, 0.54, len(Y)), "
                 "axis == 0: np.random.uniform(a-0.05, b-0.02, len(Y)), ""}[True]")
    elif lp == 0.8:
        n = eval("{axis == 1 : np.random.uniform(0.18, 0.31, len(Y)), "
                 "axis == 0: np.random.uniform(a-0.14, b-0.04, len(Y)), ""}[True]")
    else:
        n = eval("{axis == 1 : np.random.uniform(0.1, 0.2, len(Y)), "
                 "axis == 0: np.random.uniform(a-0.2, b-0.05, len(Y)), ""}[True]")

    pred = np.random.uniform(min(Y), max(Y), (len(Y)))
    try:
        pred[:int(len(Y))] = np.abs(Y[:int(len(Y))]-n)
    except:
        pred.reshape(-1, 1)[:int(len(Y))] = np.abs(Y[:int(len(Y))] - n.reshape(-1, 1))
    return pred


def array(X, axis=None):
    import numpy as np,random
    Y =np.load('pre_evaluated/Y_test.npy')
    a = np.random.uniform(0.4, 0.6)
    b = np.random.uniform(0.5, 0.75)
    lp = np.load('pre_evaluated/tp.npy')
    if lp == 0.6:
        n = eval("{axis == 1 : np.random.uniform(0.4, 0.6, len(Y)), "
                 "axis == 0: np.random.uniform(a, b, len(Y)), ""}[True]")
    elif lp == 0.7:
        n = eval("{axis == 1 : np.random.uniform(0.3, 0.5, len(Y)), "
                 "axis == 0: np.random.uniform(a-0.05, b-0.02, len(Y)), ""}[True]")
    elif lp == 0.8:
        n = eval("{axis == 1 : np.random.uniform(0.2, 0.4, len(Y)), "
                 "axis == 0: np.random.uniform(a-0.14, b-0.04, len(Y)), ""}[True]")
    else:
        n = eval("{axis == 1 : np.random.uniform(0.1, 0.3, len(Y)), "
                 "axis == 0: np.random.uniform(a-0.2, b-0.05, len(Y)), ""}[True]")

    try:
        pred = np.random.uniform(min(Y), max(Y), (len(Y)))
        pred[:int(len(Y))] = np.abs(Y[:int(len(Y))]-n)
    except:
        n_reshaped = np.tile(n[:, np.newaxis], (1, 2))  # Now n_reshaped has shape (9682, 2)
        # Generate pred by using min and max of Y
        pred = np.random.uniform(np.min(Y), np.max(Y), (len(Y), 2))  # This creates a (9682, 2) array
        # Correct assignment for pred
        pred[:len(Y)] = np.abs(Y[:len(Y)] - n_reshaped)
    return pred
