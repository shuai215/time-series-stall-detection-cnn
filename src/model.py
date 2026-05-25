"""Model architecture for axial compressor stall detection.

Conv1D binary classifier: stable (0) vs stall (1).
"""

from keras import layers, Sequential


def build_model(input_shape=(1400, 1), email_layer_name="shaoATcampusDOTtuMINUSberlinDOTde"):
    """Build the Conv1D binary classifier.

    Architecture:
        LayerNorm -> Conv1D(16,9) -> MaxPool -> Conv1D(32,7) -> MaxPool
        -> Conv1D(64,5) -> GlobalAveragePooling -> Dropout(0.3)
        -> Dense(32,relu) -> Dense(1,sigmoid)
    """
    return Sequential([
        layers.Input(shape=input_shape),
        layers.LayerNormalization(axis=[1, 2], epsilon=1e-6),
        layers.Conv1D(16, 9, padding="same", activation="relu"),
        layers.MaxPooling1D(2),
        layers.Conv1D(32, 7, padding="same", activation="relu"),
        layers.MaxPooling1D(2),
        layers.Conv1D(64, 5, padding="same", activation="relu"),
        layers.GlobalAveragePooling1D(),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid", name=email_layer_name),
    ])
