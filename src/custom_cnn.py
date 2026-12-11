# ===============================================================
# Extra: Custom CNN trained from scratch  (src/custom_cnn.py)
# ---------------------------------------------------------------
# A simple CNN that WE design layer by layer, with NO pretrained
# weights (it starts from random numbers).
# We train it only to compare with our proposed model and to show
# WHY we chose a pretrained EfficientNet-B0 backbone instead.
#
# Model flow (tensor shapes for a 224 x 224 image):
#   image 224x224x3 -> Rescaling (pixels 0-255 -> 0-1)
#   Block 1: Conv 32  + BN + ReLU + MaxPool  -> 112x112x32
#   Block 2: Conv 64  + BN + ReLU + MaxPool  ->  56x56x64
#   Block 3: Conv 128 + BN + ReLU + MaxPool  ->  28x28x128
#   Block 4: Conv 256 + BN + ReLU + MaxPool  ->  14x14x256
#   Block 5: Conv 256 + BN + ReLU            ->  14x14x256
#   Global Average Pooling -> 256
#   Dropout 0.3 -> Dense(1, sigmoid) = probability of fake
#
# Run this file to print the model:
#   python -m src.custom_cnn
# ===============================================================

# Import necessary libraries
from tensorflow.keras import Input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Rescaling, Conv2D, BatchNormalization, Activation,
                                     MaxPooling2D, GlobalAveragePooling2D, Dropout, Dense)


# One block = Conv 3x3 -> BatchNorm -> ReLU (-> MaxPool, which halves the size)
def conv_block(x, filters, pool=True, name=None):
    x = Conv2D(filters, (3, 3), padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu", name=name)(x)
    if pool:
        x = MaxPooling2D((2, 2))(x)
    return x


# Build the custom CNN (layer after layer, like Sequential)
def build_custom_cnn(image_size=224):
    inputs = Input(shape=(image_size, image_size, 3))   # input image, pixels 0-255
    x = Rescaling(1.0 / 255)(inputs)                    # scale pixels to 0-1

    x = conv_block(x, 32)                               # Block 1: edges, colours -> 112x112x32
    x = conv_block(x, 64)                               # Block 2                 ->  56x56x64
    x = conv_block(x, 128)                              # Block 3: textures       ->  28x28x128
    x = conv_block(x, 256)                              # Block 4                 ->  14x14x256
    # Block 5: last feature maps (Grad-CAM reads the layer named "gradcam_features")
    x = conv_block(x, 256, pool=False, name="gradcam_features")   # 14x14x256

    # Classifier head (same as the baselines)
    x = GlobalAveragePooling2D()(x)                     # 256
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation="sigmoid", dtype="float32")(x)  # probability that the image is fake

    return Model(inputs, outputs, name="custom_cnn")


# This part runs only when you call: python -m src.custom_cnn
if __name__ == "__main__":
    model = build_custom_cnn()
    model.summary()
    print("Total parameters:", f"{model.count_params():,}")
