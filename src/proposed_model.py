# ===============================================================
# Module 4: Our Proposed Model  (src/proposed_model.py)
# ---------------------------------------------------------------
# Name: "EffNet-CBAM-MS" (EfficientNet-B0 + CBAM attention +
#        Multi-Scale skip fusion), trained with robust training.
#
# Why these changes? (Lab 3 Gap Analysis)
#   G5: the baselines use global average pooling on the LAST 7x7 map.
#       This mixes the whole face into one vector and can wash out
#       small local artifacts (eyes, teeth, hair edges, background).
#
#   Enhancement 1 (main)  - CBAM attention block (with a residual path)
#       Channel attention: learns WHICH feature channels matter.
#       Spatial attention: learns WHERE on the face to look.
#       A residual (skip) connection adds the attended features to the
#       original ones, so the pretrained features are never lost.
#
#   Enhancement 2 (second) - Multi-scale skip fusion
#       GAN artifacts are fine textures. They are clearer in the
#       mid-level 14x14 feature maps than in the final 7x7 maps.
#       We take the 14x14 features from the middle of EfficientNet,
#       compress them with a 1x1 convolution and join (concatenate)
#       them with the deep 7x7 features before the classifier.
#
#   Enhancement 3 (training) - label smoothing + strong augmentation
#       (in train_proposed.py and data_pipeline.py) against
#       over-confidence and against compressed outside photos (G1, G3).
#
# Model flow (tensor shapes for a 224 x 224 image):
#   image 224x224x3
#     -> EfficientNet-B0 (ImageNet, fine-tuned)
#          mid features  "block5c_add"     14x14x112 ----------+
#          deep features "top_activation"   7x7x1280           |
#     -> CBAM (channel + spatial attention) + residual 7x7x1280 |
#     -> Global Average Pooling               1280             |
#                     1x1 Conv(128)+BN+Swish 14x14x128 <-------+
#                     Global Average Pooling   128
#     -> Concatenate                          1408
#     -> Dropout 0.3 -> Dense(1, sigmoid)        1  = probability of fake
#
# Run this file to print the model and draw the architecture diagram:
#   python -m src.proposed_model
# ===============================================================

# Import necessary libraries
import os
import tensorflow as tf
from tensorflow.keras import Input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Layer, Dense, Dropout, Conv2D, BatchNormalization,
                                     Activation, GlobalAveragePooling2D, GlobalMaxPooling2D,
                                     Add, Multiply, Concatenate)
from tensorflow.keras.applications import EfficientNetB0


# ---------------------------------------------------------------
# A tiny custom layer used by the spatial attention of CBAM.
# For every pixel it takes the MEAN and the MAX over all channels,
# so a 7x7x1280 map becomes a 7x7x2 map.
# "register_keras_serializable" lets Keras save and load this layer
# (any file that loads the model must import this file first).
# ---------------------------------------------------------------
@tf.keras.utils.register_keras_serializable(package="deepfake")
class ChannelPool(Layer):
    def call(self, x):
        avg_map = tf.reduce_mean(x, axis=-1, keepdims=True)   # average over channels
        max_map = tf.reduce_max(x, axis=-1, keepdims=True)    # maximum over channels
        return tf.concat([avg_map, max_map], axis=-1)

    def compute_output_shape(self, input_shape):
        return input_shape[:-1] + (2,)


# ---------------------------------------------------------------
# Enhancement 1: CBAM block (Convolutional Block Attention Module)
# with a residual connection:  output = x + CBAM(x)
# ---------------------------------------------------------------
def cbam_block(x, reduction=16, name="cbam"):
    channels = x.shape[-1]                                    # 1280 for EfficientNet-B0

    # --- Channel attention: which channels are important? ---
    # One small shared MLP looks at the average- and max-pooled vectors
    mlp_1 = Dense(channels // reduction, activation="relu", name=name + "_mlp_1")
    mlp_2 = Dense(channels, name=name + "_mlp_2")
    avg_vec = GlobalAveragePooling2D(keepdims=True, name=name + "_avg_pool")(x)   # 1x1x1280
    max_vec = GlobalMaxPooling2D(keepdims=True, name=name + "_max_pool")(x)       # 1x1x1280
    channel_att = Add(name=name + "_channel_add")([mlp_2(mlp_1(avg_vec)), mlp_2(mlp_1(max_vec))])
    channel_att = Activation("sigmoid", name=name + "_channel_weights")(channel_att)
    refined = Multiply(name=name + "_channel_out")([x, channel_att])           # 7x7x1280

    # --- Spatial attention: where on the face to look? ---
    spatial = ChannelPool(name=name + "_channel_pool")(refined)                   # 7x7x2
    spatial_att = Conv2D(1, kernel_size=7, padding="same", activation="sigmoid",
                         name=name + "_spatial_weights")(spatial)                 # 7x7x1
    refined = Multiply(name=name + "_spatial_out")([refined, spatial_att])     # 7x7x1280

    # --- Residual path: keep the original pretrained features too ---
    return Add(name=name + "_residual")([x, refined])                          # 7x7x1280


# ---------------------------------------------------------------
# Build the proposed model.
# The switches use_cbam / use_multiscale are used by the ablation
# study to remove one part at a time (everything else stays equal).
# ---------------------------------------------------------------
def build_proposed_model(config, use_cbam=True, use_multiscale=True,
                         weights="imagenet", name="proposed"):
    size = config["image_size"]

    # Input: one RGB image with pixels 0-255
    # (EfficientNet in Keras scales the pixels itself, inside the model)
    inputs = Input(shape=(size, size, 3), name="image")

    # Backbone: EfficientNet-B0 pretrained on ImageNet, fully fine-tuned.
    # Must be built with weights="imagenet" (also when we only re-save),
    # otherwise Keras leaves out one input-scaling layer (Lab 3 lesson G6).
    backbone = EfficientNetB0(include_top=False, weights=weights, input_tensor=inputs)
    backbone.trainable = True

    # Deep features at the end of the backbone: 7x7x1280
    deep = backbone.output

    # Enhancement 1: CBAM attention + residual
    if use_cbam:
        deep = cbam_block(deep, reduction=config["cbam_reduction"], name="cbam")

    # A named "do nothing" layer: Grad-CAM in inference.py reads this layer
    deep = Activation("linear", name="gradcam_features")(deep)
    deep_vector = GlobalAveragePooling2D(name="deep_pool")(deep)                  # 1280

    # Enhancement 2: multi-scale skip fusion with the 14x14 mid-level features
    if use_multiscale:
        mid = backbone.get_layer(config["mid_layer"]).output                       # 14x14x112
        mid = Conv2D(config["mid_channels"], kernel_size=1, use_bias=False, name="mid_conv")(mid)
        mid = BatchNormalization(name="mid_bn")(mid)
        mid = Activation("swish", name="mid_swish")(mid)                           # 14x14x128
        mid_vector = GlobalAveragePooling2D(name="mid_pool")(mid)                  # 128
        features = Concatenate(name="multiscale_concat")([deep_vector, mid_vector])  # 1408
    else:
        features = deep_vector

    # Classifier head (same as the baselines)
    x = Dropout(config["dropout"], name="dropout")(features)
    outputs = Dense(1, activation="sigmoid", dtype="float32", name="prob_fake")(x)

    return Model(inputs, outputs, name=name)


# ---------------------------------------------------------------
# Draw the architecture diagram with the exact tensor shapes
# (the shapes are read from the real model, not typed by hand)
# ---------------------------------------------------------------
def draw_architecture(model, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    # Read a layer's output shape, for example (None, 7, 7, 1280) -> "7 x 7 x 1280"
    def shape_of(layer_name):
        shape = model.get_layer(layer_name).output.shape[1:]
        return " x ".join(str(s) for s in shape)

    # Main column (left) and mid-level branch (right): (text, layer, colour)
    main = [
        ("Input RGB image", "image", "#e8e8e8"),
        ("EfficientNet-B0 stem + blocks 1-5\n(ImageNet pretrained, fine-tuned)", "block5c_add", "#cfe2f3"),
        ("EfficientNet-B0 blocks 6-7 + top conv", "top_activation", "#cfe2f3"),
        ("CBAM: channel attention\n(shared MLP 1280-80-1280, sigmoid)", "cbam_channel_out", "#f9cb9c"),
        ("CBAM: spatial attention\n(mean+max over channels, 7x7 conv)", "cbam_spatial_out", "#f9cb9c"),
        ("Residual add  (x + CBAM(x))", "cbam_residual", "#f9cb9c"),
        ("Global average pooling", "deep_pool", "#d9ead3"),
        ("Concatenate (multi-scale fusion)", "multiscale_concat", "#ead1dc"),
        ("Dropout 0.3", "dropout", "#d9ead3"),
        ("Dense(1) + sigmoid = P(fake)", "prob_fake", "#ffe599"),
    ]
    branch = [
        ("1x1 Conv(128) + BN + Swish", "mid_swish", "#ead1dc"),
        ("Global average pooling", "mid_pool", "#ead1dc"),
    ]

    fig, ax = plt.subplots(figsize=(11, 13))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, len(main) + 1)
    ax.axis("off")

    # Draw one box with text and shape
    def box(x, y, w, text, layer, color):
        ax.add_patch(FancyBboxPatch((x, y - 0.35), w, 0.7, boxstyle="round,pad=0.05",
                                    facecolor=color, edgecolor="black"))
        ax.text(x + w / 2, y + 0.08, text, ha="center", va="center", fontsize=9)
        ax.text(x + w / 2, y - 0.24, "out: " + shape_of(layer), ha="center", va="center",
                fontsize=8.5, color="#990000", weight="bold")

    # Main column, top to bottom
    ys = [len(main) - i for i in range(len(main))]
    for (text, layer, color), y in zip(main, ys):
        box(0.5, y, 5.5, text, layer, color)
    for y in ys[:-1]:
        ax.annotate("", xy=(3.25, y - 1 + 0.4), xytext=(3.25, y - 0.4),
                    arrowprops=dict(arrowstyle="->"))

    # Right branch: starts at the block-5 output, ends at the concatenate box
    b_ys = [ys[1] - 1.5, ys[1] - 3.0]
    for (text, layer, color), y in zip(branch, b_ys):
        box(7.0, y, 3.5, text, layer, color)
    ax.annotate("", xy=(8.75, b_ys[0] + 0.4), xytext=(6.0, ys[1]),
                arrowprops=dict(arrowstyle="->", color="purple"))
    ax.annotate("", xy=(8.75, b_ys[1] + 0.4), xytext=(8.75, b_ys[0] - 0.4),
                arrowprops=dict(arrowstyle="->", color="purple"))
    ax.annotate("", xy=(6.0, ys[7]), xytext=(8.75, b_ys[1] - 0.4),
                arrowprops=dict(arrowstyle="->", color="purple"))
    ax.text(8.75, ys[1] - 0.55, "mid-level skip\n(fine GAN textures)", ha="center",
            fontsize=8.5, color="purple")

    params = model.count_params() / 1e6
    plt.title(f"Proposed model: EffNet-CBAM-MS  ({params:.2f} M parameters)", weight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# This part runs only when you call: python -m src.proposed_model
if __name__ == "__main__":
    from src.data_pipeline import load_config

    config = load_config()
    os.makedirs(config["experiments_dir"], exist_ok=True)

    model = build_proposed_model(config)

    # Print the full layer list and save it to a text file
    summary_path = os.path.join(config["experiments_dir"], "lab4_proposed_model_summary.txt")
    with open(summary_path, "w") as f:
        model.summary(print_fn=lambda line, **kwargs: f.write(line + "\n"))
    print("Total parameters:", f"{model.count_params():,}")

    # Print the shapes of the important layers (copy into the report)
    for layer_name in ["image", "block5c_add", "top_activation", "cbam_residual",
                       "deep_pool", "mid_swish", "mid_pool", "multiscale_concat", "prob_fake"]:
        print(f"{layer_name:<20} {model.get_layer(layer_name).output.shape}")

    # Draw the architecture diagram
    diagram_path = os.path.join(config["experiments_dir"], "lab4_architecture_diagram.png")
    draw_architecture(model, diagram_path)
    print("Saved", summary_path)
    print("Saved", diagram_path)
