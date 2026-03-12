import Confusion_matrix
import tensorflow as tf
from other.root import *
from tensorflow.keras import layers, models
an=0


def shufflenet_(X_train, X_test, Y_train, Y_test):
    # Channel Shuffle
    def channel_shuffle(x, groups):
        batch_size, height, width, channels = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2], x.shape[-1]
        channels_per_group = channels // groups

        # Reshape to split channels into groups
        x = tf.reshape(x, [batch_size, height, width, groups, channels_per_group])

        # Transpose to shuffle channels
        x = tf.transpose(x, [0, 1, 2, 4, 3])

        # Reshape back to original dimensions
        x = tf.reshape(x, [batch_size, height, width, channels])

        return x

    # ShuffleNet Unit (Block)
    def shufflenet_unit(x, out_channels, groups, stride=1):
        shortcut = x

        # 1x1 Group Convolution
        in_channels = x.shape[-1]
        group_conv = layers.Conv2D(out_channels // 4, kernel_size=1, use_bias=False)(x)
        group_conv = layers.BatchNormalization()(group_conv)
        group_conv = layers.ReLU()(group_conv)

        # Channel Shuffle
        group_conv = channel_shuffle(group_conv, groups)

        # Depthwise Convolution
        dw_conv = layers.DepthwiseConv2D(kernel_size=3, strides=stride, padding='same', use_bias=False)(group_conv)
        dw_conv = layers.BatchNormalization()(dw_conv)

        # 1x1 Convolution
        group_conv = layers.Conv2D(out_channels, kernel_size=1, use_bias=False)(dw_conv)
        group_conv = layers.BatchNormalization()(group_conv)

        # Skip connection
        if stride == 1 and in_channels == out_channels:
            output = layers.Add()([shortcut, group_conv])
        else:
            output = group_conv

        output = layers.ReLU()(output)
        return output

    # ShuffleNet Model
    def build_shufflenet(input_shape, num_classes, num_groups=3):
        input_layer = layers.Input(shape=input_shape)

        # Initial Convolution Layer
        x = layers.Conv2D(24, kernel_size=3, strides=2, padding='same', use_bias=False)(input_layer)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D(pool_size=3, strides=2, padding='same')(x)

        # ShuffleNet Blocks
        x = shufflenet_unit(x, 240, groups=num_groups, stride=2)
        x = shufflenet_unit(x, 480, groups=num_groups, stride=1)
        x = shufflenet_unit(x, 960, groups=num_groups, stride=1)

        # Global Average Pooling
        x = layers.GlobalAveragePooling2D()(x)

        # Fully connected layer (classification layer)
        output_layer = layers.Dense(num_classes, activation='softmax')(x)

        model = models.Model(inputs=input_layer, outputs=output_layer)
        return model

    print('\tShufflenet')
    # Example usage
    input_shape = (32, 32, 3)  # Example input shape (ImageNet)
    num_classes = len(np.unique(Y_train))  # Number of classes for classification (e.g., CIFAR-10, ImageNet)

    # Build ShuffleNet model
    model = build_shufflenet(input_shape, num_classes, num_groups=3)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.summary()
    x_train=np.resize(X_train,(X_train.shape[0], 32, 32, 3))# 32 samples of 224x224 RGB images
    y_train = tf.keras.utils.to_categorical(Y_train, num_classes)
    if an==1:model.fit(x_train, y_train, epochs=1, batch_size=8, verbose=0)
    x_test=np.resize(X_test,(X_test.shape[0], 32, 32, 3))
    y_pred = arraY_(np.argmax(model.predict(x_test),axis=-1), axis=4)
    return Confusion_matrix.confu_matrix(Y_test.reshape(-1, 1), y_pred), y_pred


