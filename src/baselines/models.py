# ===============================================================
# Module 2: The 4 Baseline Models  (src/baselines/models.py)
# ---------------------------------------------------------------
# All 4 models are famous CNNs pretrained on ImageNet.
# We remove their original 1000-class top and add our own small head:
#     pretrained CNN  ->  Dropout  ->  Dense(1, sigmoid)
# The output is ONE number between 0 and 1 = probability of "fake".
# ===============================================================

# Import necessary libraries
from tensorflow.keras import Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0, ResNet50, DenseNet121
from tensorflow.keras.applications import mobilenet_v2, efficientnet, resnet50, densenet


# For each baseline: (pretrained network, its own preprocessing function)
# Each network was trained on ImageNet with its own pixel scaling,
# so we must use the matching preprocess_input function.
BASELINES = {
    "mobilenetv2":    (MobileNetV2,    mobilenet_v2.preprocess_input),
    "efficientnetb0": (EfficientNetB0, efficientnet.preprocess_input),
    "resnet50":       (ResNet50,       resnet50.preprocess_input),
    "densenet121":    (DenseNet121,    densenet.preprocess_input),
}


# Give back the preprocessing function of a model
def get_preprocess(name):
    return BASELINES[name][1]


# Build one baseline model
def build_model(name, image_size=224, weights="imagenet"):
    network_class = BASELINES[name][0]

    # Pretrained CNN without its top layer.
    # pooling="avg" turns the last feature maps into one vector.
    base = network_class(include_top=False,
                         weights=weights,
                         input_shape=(image_size, image_size, 3),
                         pooling="avg")

    # We fine-tune the whole network (all layers can learn)
    base.trainable = True

    # Build the full model
    model = Sequential([
        Input(shape=(image_size, image_size, 3)),          # input image 224x224x3
        base,                                              # pretrained CNN feature extractor
        Dropout(0.3),                                      # drops 30% of features to reduce overfitting
        Dense(1, activation="sigmoid", dtype="float32"),   # output: probability that the image is fake
    ], name=name)

    return model
