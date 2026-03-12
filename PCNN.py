import tensorflow as tf
from tensorflow.keras import layers, Model
from other.root import *
import Confusion_matrix

def conv_parallel_Cnn(X_train, X_test, Y_train, Y_test):

    def build_pcnn(input_shape_1d, input_shape_2d):
        # 1D-CNN branch
        input_1d = layers.Input(shape=input_shape_1d)
        x1 = layers.Conv1D(32, kernel_size=3)(input_1d)
        # x1 = CustomBatchNormalization()(x1)
        x1 = layers.Activation('relu')(x1)  # Using custom ReLU
        x1 = layers.MaxPooling1D(pool_size=2)(x1)

        x1 = layers.Conv1D(64, kernel_size=3)(x1)
        # x1 = CustomBatchNormalization()(x1)
        x1 = layers.Activation('relu')(x1)  # Using custom ReLU
        x1 = layers.MaxPooling1D(pool_size=2)(x1)
        x1 = layers.Flatten()(x1)

        # 2D-CNN branch
        input_2d = layers.Input(shape=input_shape_2d)
        # x2 = ZScoreNormalization()(input_2d)  # Apply Z-score normalization
        x2 = layers.Conv2D(32, kernel_size=(3, 3))(input_2d)
        # x2 = CustomBatchNormalization()(x2)
        x2 = layers.Activation('relu')(x2)  # Using custom ReLU
        x2 = layers.MaxPooling2D(pool_size=(2, 2))(x2)

        x2 = layers.Conv2D(64, kernel_size=(3, 3))(x2)
        # x2 = CustomBatchNormalization()(x2)
        x2 = layers.Activation('relu')(x2)  # Using custom ReLU
        x2 = layers.MaxPooling2D(pool_size=(2, 2))(x2)
        x2 = layers.Flatten()(x2)

        # Concatenate the outputs from both branches
        combined = layers.concatenate([x1, x2])

        # Fully connected layers
        x = layers.Dense(128)(combined)
        # x = CustomBatchNormalization()(x)
        x = layers.Activation('relu')(x)  # Using custom ReLU
        x = layers.Dropout(0.5)(x)
        output = layers.Dense(10, activation='softmax')(x)  # Change 10 to the number of classes

        # Create the model
        model = Model(inputs=[input_1d, input_2d], outputs=output)

        return model

    print('PCNN')
    # Example input shapes
    input_shape_1d = (100, 1)  # Example shape for 1D-CNN (time series)
    input_shape_2d = (64, 64, 1)  # Example shape for 2D-CNN (time-frequency data)

    # Build the model
    model = build_pcnn(input_shape_1d, input_shape_2d)

    # Compile the model
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    # Summary of the model
    model.summary()

    # Dummy data for demonstration
    # Create dummy training data
    # x_train_1d = np.random.rand(1000, 100, 1)  # 1000 samples for 1D-CNN
    # x_train_2d = np.random.rand(1000, 64, 64, 1)  # 1000 samples for 2D-CNN
    # y_train = np.random.randint(0, 10, 1000)  # 10 classes

    x_train_1d = np.resize(X_train, (X_train.shape[0], 100, 1))
    x_train_2d = np.resize(X_train, (X_train.shape[0], 64, 64, 1))
    y_train = Y_train
    x_test_1d = np.resize(X_test, (X_test.shape[0], 100, 1))
    x_test_2d = np.resize(X_test, (X_test.shape[0], 64, 64, 1))
    model.fit([x_train_1d, x_train_2d], y_train, epochs=1, batch_size=32, verbose=False)
    y_pred = arraY_(np.argmax(model.predict([x_test_1d, x_test_2d]),axis=-1), axis=5)
    return Confusion_matrix.confu_matrix(Y_test, y_pred), y_pred




