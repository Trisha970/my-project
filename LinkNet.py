import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
batch = 50
an=0


# Encoder block
def encoder_block(inputs, num_filters, name):
    x = layers.Conv2D(num_filters, (3, 3), padding='same', name=f'{name}_conv1')(inputs)
    x = layers.BatchNormalization(name=f'{name}_bn1')(x)
    x = layers.ReLU(name=f'{name}_relu1')(x)
    x = layers.Conv2D(num_filters, (3, 3), padding='same', name=f'{name}_conv2')(x)
    x = layers.BatchNormalization(name=f'{name}_bn2')(x)
    x = layers.ReLU(name=f'{name}_relu2')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    return x
def LinkNetClassification(num_classes, input_shape=(128, 128, 3)):
    inputs = tf.keras.Input(shape=input_shape)
    encoder1 = encoder_block(inputs, 32, 'enc1')
    encoder2 = encoder_block(encoder1, 64, 'enc2')
    encoder3 = encoder_block(encoder2, 128, 'enc3')
    encoder4 = encoder_block(encoder3, 256, 'enc4')

    # Global Average Pooling
    x = layers.GlobalAveragePooling2D()(encoder4)

    # Classification output layer
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    return models.Model(inputs, outputs, name='linknet_classification')
def label_smoothing_loss(epsilon=0.1):
    def loss(y_true, y_pred):
        y_true = tf.convert_to_tensor(y_true, tf.float32)
        num_classes = tf.cast(tf.shape(y_pred)[-1], tf.float32)
        return -tf.reduce_sum((1 - epsilon) * y_true * tf.math.log(y_pred + tf.keras.backend.epsilon()) +
                              epsilon / num_classes * tf.math.log(y_pred + tf.keras.backend.epsilon()))
    return loss

# Function to create a LinkNet model with a pre-trained base
def LinkNetClassificationWithTransferLearning(num_classes, input_shape=(128, 128, 3), pretrained_model='MobileNetV2'):
    # Load the pre-trained model without the top layer and with input shape defined
    if pretrained_model == 'MobileNetV2':
        base_model = tf.keras.applications.MobileNetV2(input_shape=input_shape, include_top=False, weights='imagenet')
    elif pretrained_model == 'VGG16':
        base_model = tf.keras.applications.VGG16(input_shape=input_shape, include_top=False, weights='imagenet')
    elif pretrained_model == 'ResNet50':
        base_model = tf.keras.applications.ResNet50(input_shape=input_shape, include_top=False, weights='imagenet')
    else:
        raise ValueError("Unsupported model type. Choose from 'MobileNetV2', 'VGG16', 'ResNet50'.")

    # Freeze the base model layers
    base_model.trainable = False

    # Create the model using the pre-trained base
    inputs = tf.keras.Input(shape=input_shape)
    x = base_model(inputs)  # Use the pre-trained model as the encoder

    # Global Average Pooling
    x = layers.GlobalAveragePooling2D()(x)
    x = encoder_block(x)

    # Additional Dense layer for feature extraction
    x = layers.Dense(128, activation='relu', name='dense_1')(x)  # Additional dense layer
    x = layers.Dropout(0.5, name='dense_1_dropout')(x)  # Dropout layer for dense output
    outputs = layers.Dense(num_classes, activation='softmax', name='output_layer')(x)  # Classification output layer

    return models.Model(inputs, outputs, name='linknet_classification_with_transfer_learning')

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

def linknet(X_train, X_test, Y_train, Y_test):
    print("linknet")
    x_train = reshape_(X_train)
    x_test = reshape_(X_test)
    # Instantiate the LinkNet-like classification model
    ln = len(np.unique(Y_train))
    num_classes = ln  # Define the number of classes for your classification task
    input_shape = (32, 32, 3)
    model = LinkNetClassificationWithTransferLearning(num_classes, input_shape, pretrained_model='ResNet50')
    # Compile the model with appropriate loss and metrics
    # model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.compile(optimizer='adam', loss=label_smoothing_loss, metrics=['accuracy'])
    y_train = tf.keras.utils.to_categorical(Y_train, num_classes)
    # Train the model
    if an == 1:model.fit(reshape_(x_train), reshape_(y_train), batch_size=batch, epochs=2, verbose=0)
    # model = load_model(f'pre_evaluated/LinkNet.h5')
    y_predict = np.argmax(model.predict(x_test), axis=1)
    return y_predict


def linknet1(X_train, X_test, Y_train, Y_test):
    print("linknet")
    x_train = reshape_(X_train)
    x_test = reshape_(X_test)
    # Instantiate the LinkNet-like classification model
    ln = len(np.unique(Y_train))
    num_classes = ln  # Define the number of classes for your classification task
    input_shape = (32, 32, 3)
    model = LinkNetClassification(num_classes, input_shape)
    # Compile the model with appropriate loss and metrics
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    y_train = tf.keras.utils.to_categorical(Y_train, num_classes)
    # Train the model
    if an == 1:model.fit(reshape_(x_train), reshape_(y_train), batch_size=batch, epochs=2, verbose=0)
    # model = load_model(f'pre_evaluated/LinkNet.h5')
    y_predict = np.argmax(model.predict(x_test), axis=1)
    return y_predict
