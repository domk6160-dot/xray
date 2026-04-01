import tensorflow as tf
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, Concatenate, BatchNormalization, Dropout
from tensorflow.keras.models import Model

def dice_coefficient(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)

def build_unet(input_shape=(224,224,1)):
    inputs = Input(shape=input_shape)

    c1 = Conv2D(32, (3,3), activation="relu", padding="same")(inputs)
    c1 = BatchNormalization()(c1)
    p1 = MaxPooling2D((2,2))(c1)

    c2 = Conv2D(64, (3,3), activation="relu", padding="same")(p1)
    c2 = BatchNormalization()(c2)
    p2 = MaxPooling2D((2,2))(c2)

    c3 = Conv2D(128, (3,3), activation="relu", padding="same")(p2)
    c3 = BatchNormalization()(c3)
    p3 = MaxPooling2D((2,2))(c3)

    c4 = Conv2D(256, (3,3), activation="relu", padding="same")(p3)
    c4 = BatchNormalization()(c4)
    p4 = MaxPooling2D((2,2))(c4)

    bn = Conv2D(512, (3,3), activation="relu", padding="same")(p4)
    bn = BatchNormalization()(bn)

    u6 = UpSampling2D((2,2))(bn)
    u6 = Concatenate()([u6, c4])
    c6 = Conv2D(256, (3,3), activation="relu", padding="same")(u6)

    u7 = UpSampling2D((2,2))(c6)
    u7 = Concatenate()([u7, c3])
    c7 = Conv2D(128, (3,3), activation="relu", padding="same")(u7)

    u8 = UpSampling2D((2,2))(c7)
    u8 = Concatenate()([u8, c2])
    c8 = Conv2D(64, (3,3), activation="relu", padding="same")(u8)

    u9 = UpSampling2D((2,2))(c8)
    u9 = Concatenate()([u9, c1])
    c9 = Conv2D(32, (3,3), activation="relu", padding="same")(u9)

    outputs = Conv2D(1, (1,1), activation="sigmoid")(c9)

    model = Model(inputs, outputs)
    return model
