import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
batch = 50
an=0
from other.root import *
import Confusion_matrix
from tensorflow.keras.layers import Flatten, Dense, Conv2D, LeakyReLU


def get_moving_stats(channels=64):
    moving_mean = tf.Variable(tf.zeros((channels,)), trainable=False, name='moving_mean')
    moving_var = tf.Variable(tf.ones((channels,)), trainable=False, name='moving_var')
    return moving_mean, moving_var

# def A_BNM(x, epsilon=1e-5, momentum=0.9, training=True):
#     # Initialize variables
#     gamma = tf.ones((64,))
#     beta = tf.zeros((64,))
#     a = tf.Variable(tf.zeros((64,)), trainable=True)
#     w = tf.Variable(tf.zeros((3,)), trainable=True)
#     theta_conv = layers.Conv2D(64, (3, 3), padding='same', activation='sigmoid')
#
#     # Batch statistics for BN
#     mean_batch, var_batch = tf.nn.moments(x, axes=[0, 1, 2], keepdims=False)
#
#     moving_mean, moving_var = get_moving_stats(channels=64)
#
#     # Update running stats if training
#     if training:
#         moving_mean = momentum * moving_mean + (1 - momentum) * mean_batch
#         moving_var = momentum * moving_var + (1 - momentum) * var_batch
#     mean_running, var_running = moving_mean, moving_var
#
#     # Renorm corrections
#     r = tf.sqrt(var_running + epsilon) / tf.sqrt(var_batch + epsilon)
#     d = (mean_batch - mean_running) / tf.sqrt(var_running + epsilon)
#     r = tf.clip_by_value(r, 0.1, 10.0)
#     d = tf.clip_by_value(d, -5.0, 5.0)
#
#     # Apply BatchNorm with renormalization
#     bn = r * (x - mean_batch[None, None, None, :]) / tf.sqrt(var_batch[None, None, None, :] + epsilon) + d
#
#     # --- InstanceNorm ---
#     mu_i = tf.reduce_mean(x, axis=[1, 2], keepdims=True)  # Mean across height and width
#     var_i = tf.reduce_mean(tf.square(x - mu_i), axis=[1, 2], keepdims=True)  # Variance
#     inorm = (x - mu_i) / tf.sqrt(var_i + epsilon)
#
#     # --- Alpha Mixing (from layer weights, clipped to [0,1]) ---
#     alpha = tf.minimum(tf.nn.relu(a), 1.0)  # Alpha is the learned weight, clamped between 0 and 1
#     alpha = tf.reshape(alpha, (1, 1, 1, -1))  # Reshape for broadcasting
#
#     # Mix BatchNorm and InstanceNorm
#     norm_mix = alpha * bn + (1 - alpha) * inorm
#     norm_mix = norm_mix * gamma + beta  # Apply scaling and shifting
#
#     # --- Pooling Modulation ---
#     fmax = tf.reduce_max(x, axis=[1, 2], keepdims=True)  # Global max pooling
#     favg = tf.reduce_mean(x, axis=[1, 2], keepdims=True)  # Global average pooling
#     fmin = tf.reduce_min(x, axis=[1, 2], keepdims=True)  # Global min pooling
#
#     # Lambdas from 'w' (softmax to ensure the sum is 1)
#     lam = tf.nn.softmax(w)
#     pooled = lam[0] * fmax + lam[1] * favg + lam[2] * fmin
#
#     # --- Theta (Conv + Sigmoid) ---
#     theta = theta_conv(x)  # Apply the convolution layer with sigmoid activation
#     S = pooled * theta  # Modulate the pooled features by theta
#
#     # --- Final output ---
#     out = norm_mix * S  # Final output as the result of mixing the normalized features and modulated pooled features
#     return out

class A_BNM(tf.keras.layers.Layer):
    def __init__(self, channels, epsilon=1e-5, momentum=0.9, kernel_size=3):
        super(A_BNM, self).__init__()
        self.epsilon = epsilon
        self.momentum = momentum
        self.channels = channels
        self.kernel_size = kernel_size

    def build(self, input_shape):
        # Non-trainable BN running stats
        self.moving_mean = self.add_weight(
            shape=(self.channels,), initializer='zeros', trainable=False, name="moving_mean")
        self.moving_var = self.add_weight(
            shape=(self.channels,), initializer='ones', trainable=False, name="moving_var")
        # Affine params and mixing weights
        self.gamma = self.add_weight(name='gamma', shape=(self.channels,), initializer='ones', trainable=True)
        self.beta = self.add_weight(name='beta', shape=(self.channels,), initializer='zeros', trainable=True)
        self.a = self.add_weight(name='a', shape=(self.channels,), initializer='zeros', trainable=True)
        self.w = self.add_weight(name='w', shape=(3,), initializer='zeros', trainable=True)
        # Conv for θ(x) computation
        self.conv_theta = layers.Conv2D(self.channels, (self.kernel_size, self.kernel_size), padding='same', activation='sigmoid')

    def call(self, x, training=None):
        # Compute batch mean/var
        mean_batch, var_batch = tf.nn.moments(x, axes=[0,1,2], keepdims=False)
        # Update moving stats if training (uses eager execution)
        if training:
            self.moving_mean.assign(self.momentum*self.moving_mean + (1-self.momentum)*mean_batch)
            self.moving_var.assign(self.momentum*self.moving_var + (1-self.momentum)*var_batch)
        mean_running, var_running = self.moving_mean, self.moving_var

        # Renorm
        r = tf.sqrt(var_running + self.epsilon) / tf.sqrt(var_batch + self.epsilon)
        d = (mean_batch - mean_running) / tf.sqrt(var_running + self.epsilon)
        r = tf.clip_by_value(r, 0.1, 10.0)
        d = tf.clip_by_value(d, -5.0, 5.0)

        # BatchNorm with renorm
        bn = r * (x - mean_batch[None, None, None, :]) / tf.sqrt(var_batch[None, None, None, :] + self.epsilon) + d

        # InstanceNorm
        mu_i = tf.reduce_mean(x, axis=[1,2], keepdims=True)
        var_i = tf.reduce_mean(tf.square(x - mu_i), axis=[1,2], keepdims=True)
        inorm = (x - mu_i) / tf.sqrt(var_i + self.epsilon)

        alpha = tf.minimum(tf.nn.relu(self.a), 1.0)
        alpha = tf.reshape(alpha, (1, 1, 1, -1))
        norm_mix = alpha * bn + (1 - alpha) * inorm
        norm_mix = self.gamma * norm_mix + self.beta

        # Pooling Modulation
        fmax = tf.reduce_max(x, axis=[1,2], keepdims=True)
        favg = tf.reduce_mean(x, axis=[1,2], keepdims=True)
        fmin = tf.reduce_min(x, axis=[1,2], keepdims=True)
        lam = tf.nn.softmax(self.w)
        pooled = lam[0] * fmax + lam[1] * favg + lam[2] * fmin

        # Theta mask
        theta = self.conv_theta(x)
        S = pooled * theta

        return norm_mix * S

def ghost_module(x, filters):
    # Adjust filters to be divisible by 3
    filters_adjusted = filters + (3 - filters % 3)  # Ensure filters is divisible by 3

    # 1x1 conv + three-way split + concat
    y = layers.Conv2D(filters_adjusted, (1, 1), padding='same')(x)
    splits = tf.split(y, 3, axis=-1)
    concat = layers.Concatenate()([splits[0], splits[1], splits[2]])
    return concat

def efficient_coordinate_attention(x, filters):
    # y avgpool (C,H,1), x avgpool (C,1,W)
    ypool = tf.reduce_mean(x, axis=2, keepdims=True)  # (batch, H, 1, C)
    xpool = tf.reduce_mean(x, axis=1, keepdims=True)  # (batch, 1, W, C)
    xpool_perm = tf.transpose(xpool, [0, 2, 1, 3])  # permute for concat
    merged = tf.concat([ypool, xpool_perm], axis=2)  # concatenate
    conv = layers.Conv2D(filters, (1, 1), padding='same')(merged)
    attn = tf.nn.sigmoid(conv)
    attn = tf.image.resize(attn, (x.shape[1], x.shape[2]))
    return x * attn

def Modified_GBneck(x, filters):
    # Path 1: Chase module branch
    chase1 = ghost_module(x, filters)
    chase1 = layers.BatchNormalization()(chase1)
    chase1 = layers.ReLU()(chase1)
    chase1 = layers.Conv2D(filters, (3, 3), padding='same')(chase1)

    # Path 2: ECA branch
    eca = efficient_coordinate_attention(x, filters)
    eca = layers.BatchNormalization()(eca)
    eca = layers.ReLU()(eca)
    eca = layers.Conv2D(filters, (3, 3), padding='same')(eca)

    mul = layers.Multiply()([chase1, eca] )
    # Path 3: Depthwise + chase
    mid = layers.DepthwiseConv2D((3, 3), padding='same')(mul)
    mid = layers.BatchNormalization()(mid)
    chase2 = ghost_module(mid, filters)
    chase2 = layers.BatchNormalization()(chase2)
    chase2_resized = Conv2D(filters=chase1.shape[2], kernel_size=(1, 1), padding='same')(chase2)

    # Add all paths
    out = layers.Add()([chase1, chase2_resized])
    return out

def Mod_GhostNetClassification(num_classes, input_shape=(32, 32, 3)):
    inputs = layers.Input(shape=input_shape)
    # Pre-trained backbone (e.g. VGG16, exclude top)
    base = tf.keras.applications.VGG16(include_top=False, weights='imagenet', input_tensor=inputs)
    x = base.output  # (B,H,W,C)
    # Initial Conv
    x = Conv2D(16, kernel_size=3, strides=1, padding='same')(x)
    # x = A_BNM(x)
    abnm_layer = A_BNM(channels=16)
    x = abnm_layer(x)
    x = LeakyReLU()(x)
    # Encoder 1
    encoder1 = Modified_GBneck(x, 16)
    x = Conv2D(32, 3, padding='same')(encoder1)
    abnm_layer1 = A_BNM(channels=32)
    x = abnm_layer1(x)
    x = LeakyReLU()(x)
    # Encoder 2
    encoder2 = Modified_GBneck(x, 32)
    x = Conv2D(64, 3, padding='same')(encoder2)
    abnm_layer2 = A_BNM(channels=64)
    x = abnm_layer2(x)
    x = LeakyReLU()(x)
    # Encoder 3
    encoder2 = Modified_GBneck(x, 64)
    x = Conv2D(64, 3, padding='same')(encoder2)
    x = Conv2D(16, kernel_size=3, strides=1, padding='same')(x)
    # Global Features
    x = layers.GlobalAveragePooling2D()(x)
    x = Dense(128)(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    return tf.keras.Model(inputs, outputs, name='Mod_GhostNetClassification')


def reshape_(data):
    # Convert the data to the appropriate data type (e.g., uint8)
    data_uint8 = (data * 255).astype(np.uint8)
    # Reshape and resize the data
    resized_data = np.zeros((len(data), 32, 32, 3), dtype=np.uint8)
    for i in range(len(data_uint8)):
        # print('Reshape:', i)
        img = data_uint8[i].reshape(1, data_uint8.shape[1])  # Reshape each feature for processing
        img_resized = cv2.resize(img, (32, 32))  # Resize the feature to the desired shape
        img_resized_3d = np.repeat(img_resized[:, :, np.newaxis], 3, axis=2)  # Convert to 3 channels
        resized_data[i] = img_resized_3d  # Assign the resized image to the corresponding index in the new array
    return resized_data

def ghostnet_(X_train, X_test, Y_train, Y_test):
    print("PROPOSED")
    x_train = reshape_(X_train)
    x_test = reshape_(X_test)
    # Instantiate the LinkNet-like classification model
    ln = len(np.unique(Y_train))
    num_classes = ln  # Define the number of classes for your classification task
    input_shape = (32, 32, 3)
    model = Mod_GhostNetClassification(num_classes, input_shape)
    # Compile the model with appropriate loss and metrics
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()
    y_train = tf.keras.utils.to_categorical(Y_train, num_classes)
    # Train the model
    if an == 1:model.fit(reshape_(x_train), reshape_(y_train), batch_size=batch, epochs=2, verbose=1)
    # model = load_model(f'pre_evaluated/LinkNet.h5')
    y_predict = arraY_(np.argmax(model.predict(x_test), axis=-1), axis=1)
    return y_predict