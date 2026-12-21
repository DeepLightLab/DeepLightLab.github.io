"""
SpectralUNet: author's revised 1D U-Net, adapted for scalar NIR regression.

Target: Python 3.11, TensorFlow 2.20 (tf.keras).
Source: PyTorch implementation provided by the original authors.
Paper: https://doi.org/10.3390/app13148494

Factory:
    model = build_spectralunet(input_vector_dimension=117)

Input: (batch, L, 1). Output: (batch, 1). Returned model is uncompiled.
Default feature path: UNet1D -> CAM -> ResidualBlock -> global mean.
A final Dense(1, activation="linear") adapts the original four-property output.
See trailing comments for source hyperparameters, training and differences.
"""

from __future__ import annotations

import math
from numbers import Integral

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

__all__ = ["build_spectralunet"]


@keras.utils.register_keras_serializable(package="NIRBench")
class SpectralUNetSoftplus(layers.Layer):
    """Match nn.Softplus(beta=1, threshold=20), including its linear branch."""

    def call(self, inputs):
        return tf.where(inputs > 20.0, inputs, tf.nn.softplus(inputs))

    def get_config(self):
        return super().get_config()


@keras.utils.register_keras_serializable(package="NIRBench")
class SpectralUNetNearestResize1D(layers.Layer):
    """Resize features to a reference length with PyTorch legacy nearest indices.

    Inputs are [features, reference], both channels-last. Source index for output
    position i is floor(i * source_length / target_length). This is deliberately
    not the half-pixel/nearest-exact convention used by many image resize APIs.
    Integer arithmetic avoids rounding the source indices during resizing.
    """

    def call(self, inputs):
        features, reference = inputs
        source_length = tf.shape(features, out_type=tf.int64)[1]
        target_length = tf.shape(reference, out_type=tf.int64)[1]
        indices = tf.math.floordiv(
            tf.range(target_length, dtype=tf.int64) * source_length,
            target_length,
        )
        return tf.gather(features, indices, axis=1)

    def compute_output_shape(self, input_shape):
        feature_shape, reference_shape = input_shape
        return (feature_shape[0], reference_shape[1], feature_shape[2])

    def get_config(self):
        return super().get_config()


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer; got {value!r}.")
    return int(value)


def _residual_block(x, filters, kernel_size, bn_momentum, bn_epsilon, name):
    """Source block: r=Softplus(BN(Conv(x))); Softplus(Conv(BN(Conv(r)))+r)."""
    residual = layers.Conv1D(
        filters, kernel_size, strides=1, padding="same", use_bias=True,
        data_format="channels_last", name=f"{name}_conv",
    )(x)
    residual = layers.BatchNormalization(
        axis=-1, momentum=bn_momentum, epsilon=bn_epsilon,
        name=f"{name}_bn",
    )(residual)
    residual = SpectralUNetSoftplus(name=f"{name}_softplus")(residual)

    x = layers.Conv1D(
        filters, kernel_size, strides=1, padding="same", use_bias=True,
        data_format="channels_last", name=f"{name}_left_conv1",
    )(residual)
    x = layers.BatchNormalization(
        axis=-1, momentum=bn_momentum, epsilon=bn_epsilon,
        name=f"{name}_left_bn",
    )(x)
    # No activation between these two convolutions, and no BN after this one.
    x = layers.Conv1D(
        filters, kernel_size, strides=1, padding="same", use_bias=True,
        data_format="channels_last", name=f"{name}_left_conv2",
    )(x)
    x = layers.Add(name=f"{name}_add")([x, residual])
    return SpectralUNetSoftplus(name=f"{name}_out")(x)


def build_spectralunet(
    input_vector_dimension: int,
    *,
    initial_filters: int = 8,
    depth: int = 6,
    kernel_size: int = 3,
    pool_size: int = 3,
    pool_stride: int = 2,
    output_filters: int = 4,
    cam_filters: tuple[int, int] = (8, 16),
    cam_pool_size: int = 2,
    bn_momentum: float = 0.9,
    bn_epsilon: float = 1e-5,
) -> keras.Model:
    """Build the active author architecture with the benchmark's linear head.

    Parameters
    ----------
    input_vector_dimension:
        Spectral length L. Defaults require L >= 63; spectra are not padded.
    initial_filters:
        First encoder width; subsequent widths double at each level.
    depth:
        Number of encoder levels, including the bottleneck; depth-1 pools and
        decoder stages. The original uses 6 levels (8 through 256 channels).
    kernel_size:
        Positive odd kernel size for residual, transpose and U-Net output
        convolutions. Residual convolutions preserve length using symmetric
        padding; transpose and U-Net output convolutions use valid padding.
    pool_size, pool_stride:
        Encoder valid max-pooling window and stride.
    output_filters:
        Channels at the U-Net output and final residual block, originally 4.
        This is a feature width: the final prediction always has one scalar.
    cam_filters:
        Exactly two residual-block widths after CAM average pooling.
    cam_pool_size:
        CAM valid average-pooling window and stride (both originally 2).
    bn_momentum, bn_epsilon:
        Keras batch-normalization settings. Momentum 0.9 corresponds to the
        source's PyTorch update weight 0.1; see variance caveat below.

    Returns
    -------
    tf.keras.Model
        Uncompiled model with input (None, L, 1) and output (None, 1).
        Import this module before loading a saved .keras model so its custom
        layers are registered. No Lambda layers or custom_objects are needed.

    Notes
    -----
    Non-default architecture settings define variants of the author's model.
    VAM is intentionally omitted: it is inactive in the supplied forward path.
    """
    input_vector_dimension = _positive_integer(
        input_vector_dimension, "input_vector_dimension"
    )
    initial_filters = _positive_integer(initial_filters, "initial_filters")
    depth = _positive_integer(depth, "depth")
    kernel_size = _positive_integer(kernel_size, "kernel_size")
    pool_size = _positive_integer(pool_size, "pool_size")
    pool_stride = _positive_integer(pool_stride, "pool_stride")
    output_filters = _positive_integer(output_filters, "output_filters")
    cam_pool_size = _positive_integer(cam_pool_size, "cam_pool_size")
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size must be odd for symmetric residual padding.")
    if not isinstance(cam_filters, (tuple, list)) or len(cam_filters) != 2:
        raise ValueError("cam_filters must contain exactly two positive integers.")
    cam_filters = tuple(
        _positive_integer(value, f"cam_filters[{i}]")
        for i, value in enumerate(cam_filters)
    )
    if not math.isfinite(bn_momentum) or not 0.0 <= bn_momentum < 1.0:
        raise ValueError("bn_momentum must be finite and in [0, 1).")
    if not math.isfinite(bn_epsilon) or bn_epsilon <= 0.0:
        raise ValueError("bn_epsilon must be positive and finite.")

    # Invert the valid-pooling length recurrence, starting at bottleneck L=1.
    minimum_length = 1
    for _ in range(depth - 1):
        minimum_length = pool_size + pool_stride * (minimum_length - 1)
    # Decoder restores L, then valid Conv shortens it by kernel_size-1.
    minimum_length = max(minimum_length, kernel_size - 1 + cam_pool_size)
    if input_vector_dimension < minimum_length:
        raise ValueError(
            f"input_vector_dimension must be >= {minimum_length} for depth="
            f"{depth}, pool_size={pool_size}, pool_stride={pool_stride}, "
            f"kernel_size={kernel_size}, cam_pool_size={cam_pool_size}; "
            f"got {input_vector_dimension}."
        )

    def residual(x, filters, name):
        return _residual_block(
            x, filters, kernel_size, bn_momentum, bn_epsilon, name
        )

    inputs = keras.Input(shape=(input_vector_dimension, 1), name="spectrum")
    x = inputs
    skips = []
    for level in range(depth):
        x = residual(x, initial_filters * 2**level, f"encoder_{level + 1}")
        if level < depth - 1:
            skips.append(x)
            x = layers.MaxPooling1D(
                pool_size=pool_size, strides=pool_stride, padding="valid",
                data_format="channels_last", name=f"encoder_pool_{level + 1}",
            )(x)

    for stage, level in enumerate(range(depth - 2, -1, -1)):
        filters = initial_filters * 2**level
        x = layers.Conv1DTranspose(
            filters, kernel_size, strides=1, padding="valid", use_bias=True,
            data_format="channels_last", name=f"decoder_transpose_{stage}",
        )(x)
        skip = skips[level]
        x = SpectralUNetNearestResize1D(
            name=f"decoder_resize_{stage}"
        )([x, skip])
        # Preserve source order: resized decoder features, then encoder skip.
        x = layers.Concatenate(axis=-1, name=f"decoder_concat_{stage}")([x, skip])
        x = residual(x, filters, f"decoder_{stage}")

    x = layers.Conv1D(
        output_filters, kernel_size, strides=1, padding="valid", use_bias=True,
        data_format="channels_last", name="unet_out",
    )(x)
    x = layers.AveragePooling1D(
        pool_size=cam_pool_size, strides=cam_pool_size, padding="valid",
        data_format="channels_last", name="cam_pool",
    )(x)
    x = residual(x, cam_filters[0], "cam_1")
    x = residual(x, cam_filters[1], "cam_2")
    x = residual(x, output_filters, "final_residual")
    x = layers.GlobalAveragePooling1D(
        data_format="channels_last", name="global_mean"
    )(x)
    outputs = layers.Dense(1, activation="linear", name="regression")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="SpectralUNet")


# -----------------------------------------------------------------------------
# SOURCE, ORIGINAL SETTINGS, AND REPRODUCIBILITY NOTES
# -----------------------------------------------------------------------------
# This TensorFlow/Keras implementation is based on the original PyTorch
# code kindly provided by the authors via personal communication.
# The architecture follows the operations defined in Net.forward.
# Paper: Huang et al., "Two Revised Deep Neural Networks and Their Applications
# in Quantitative Analysis Based on Near-Infrared Spectroscopy",
# Applied Sciences 13(14), 8494 (2023), doi:10.3390/app13148494.
#
# Original architecture:
# - Input is PyTorch (batch, 1, L); this port uses Keras (batch, L, 1).
# - Six encoder blocks: 1->8->16->32->64->128->256 channels, separated by five
#   MaxPool1d(kernel_size=3, stride=2, padding=0, ceil_mode=False) operations.
# - Each residual block first computes r=Softplus(BN(Conv(x))), then
#   Softplus(Conv(BN(Conv(r))) + r). The shortcut is r, not the block input.
#   All three convolutions have kernel=3, stride=1, padding=1 and biases.
#   There are exactly two BN layers and two Softplus activations per block.
# - Softplus beta=1, threshold=20. BN eps=1e-5, PyTorch momentum=0.1,
#   affine=True, track_running_stats=True.
# - Decoder widths: 128,64,32,16,8. Each stage uses ConvTranspose1d(kernel=3,
#   stride=1, padding=0), then F.interpolate(size=skip_length, mode="nearest"),
#   channel concatenation [decoder, skip], then one residual block.
#   Interpolation can SHRINK a transposed output at the deepest stage.
# - U-Net output: Conv1d(8,4,kernel=3,stride=1,padding=0), with no activation.
# - CAM: valid AvgPool1d(2,stride=2), residual blocks 4->8 and 8->16.
# - Final residual block: 16->4; global mean over the spectral axis.
# - No dropout, dense layers, or explicit regularization in the source.
# - Four original predictions are positive because the final residual block
#   ends in Softplus. The added linear Dense permits signed scalar predictions.
# - Source model summary uses L=117; actual training L comes from the MAT file.
#   Script variables FILTERS=32 and KERNEL_SIZE=3 do not configure its classes.
#
# Original loss and training script (documented, deliberately NOT implemented):
# - loss = sum_j mean_i(abs(pred[i,j]-real[i,j]) / real[i,j]).
#   The denominator is signed real, with neither abs(real) nor an epsilon.
#   Zero targets cause division by zero; negative/standardized targets make
#   this objective inappropriate. Use the benchmark's shared training loss.
# - Adam lr=0.001 (other optimizer parameters left at PyTorch defaults).
# - Batch size 12; up to 400,000 single-mini-batch gradient updates, despite
#   the script naming the loop limit EPOCHS. These are not full-data epochs.
# - Each update independently samples 12 training examples without replacement
#   within that batch. Separate random validation/test batches also have 12.
# - LambdaLR: lr(i)=0.001 * 0.5**(i/40000), updated after optimizer.step().
# - Stop when BOTH minimum training R2 and minimum validation R2 across the
#   four properties are strictly >0.999 on the current sampled batches.
#   Training metrics use a second forward pass before the parameter update;
#   validation/test predictions follow the update.
# - The script never calls model.eval() for validation/testing: no_grad()
#   alone does not disable BN updates. Thus those data affect BN statistics.
# - Its reported "RMSE" is sqrt(mean_squared_error / batch_sample_count),
#   erroneously dividing by sample count twice overall.
# - No source training loop, test monitoring, stopping rule, metric error,
#   data loading or automatic checkpoint writing is carried into this factory.
#
# Differences from the paper (Sections 2.2, 2.4 and 3.1):
# - Paper describes parallel APR/MPR branches fused along channels. The supplied
#   active code uses CAM only. Its unused VAM adds average and max pools before
#   two residual blocks; it is not simply the paper's max-pooling-only branch.
# - The commented code feeds CAM's 16 channels to VAM, which expects 4, then
#   concatenates along spectral dim=2, not channels. It cannot be enabled
#   unchanged. No speculative VAM variant or unused VAM weights are included.
# - Paper Eq. (1) uses a 10,000-update LR half-life; the script uses 40,000.
# - Paper's CGL criterion is >=0.999; the script uses strictly >0.999.
# - Paper Eq. (3) uses conventional RMSE; the script adds an extra division.
# - The paper avoids dense layers; Dense(1, linear) is our explicit benchmark
#   adaptation, after retaining the original four-channel feature aggregation.
#
# Port assumptions and numerical differences:
# - Non-default odd kernels use symmetric same padding inside residual blocks.
#   Encoder pools, CAM pool and U-Net output keep valid padding for all variants.
# - Keras default Glorot-uniform kernels and zero biases are used, rather than
#   PyTorch's default uniform initialization. Random weights are not matched.
# - Native Keras BN uses momentum=0.9 (old-statistic weight), matching PyTorch's
#   momentum=0.1 convention for means. PyTorch updates running variance with an
#   unbiased estimate; native Keras uses its batch variance estimate. This port
#   does not promise identical running-variance trajectories during training.
#   Keras training/inference modes are honored normally.
# - Nearest resize explicitly uses floor(i*source_length/target_length), not
#   half-pixel image resizing or fixed-factor UpSampling1D. Other cross-framework
#   floating-point convolution/reduction differences may remain.
# - Custom layers are registered for .keras serialization; import this module
#   before keras.models.load_model(path). The source file must remain available.
#
# Length and benchmark compatibility:
# - Valid pooling maps L -> floor((L-3)/2)+1. Five pools require L>=63:
#   63 -> 31 -> 15 -> 7 -> 3 -> 1. L=62 fails the fifth pool.
# - Original example: 117 -> 58 -> 28 -> 13 -> 6 -> 2. Decoder restores 117;
#   U-Net valid output convolution yields 115 and CAM yields 57.
# - The general bound is computed above, also accounting for output Conv/CAM.
#   Shorter spectra require an explicitly shallower architecture or a different
#   pooling configuration; there is no silent padding or automatic depth change.
# - This implementation follows the NIRBENCH-DL convention of channels-last
#   input tensors and standardized scalar regression targets.
#   Feed arrays shaped (N,L,1); final output is (N,1), with external compilation.
# - Run via benchmark.py --model spectralunet. The runner uses MSE on
#   standardized targets, Adam (learning rate 0.001), and batch size 16.
