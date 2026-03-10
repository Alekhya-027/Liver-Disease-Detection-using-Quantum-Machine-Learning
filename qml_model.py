
import tensorflow as tf
import pennylane as qml
from pennylane.qnn import KerasLayer

# Quantum settings
n_qubits = 2
n_layers = 4

dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev)
def qnode(inputs, weights):

    qml.AngleEmbedding(inputs, wires=range(n_qubits))
    qml.BasicEntanglerLayers(weights, wires=range(n_qubits))

    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

weight_shapes = {"weights": (n_layers, n_qubits)}

def build_model():

    qlayer = KerasLayer(qnode, weight_shapes, output_dim=n_qubits)

    model = tf.keras.Sequential([

        # IMPORTANT: input_shape must be 10
        tf.keras.layers.Dense(256, activation="relu", input_shape=(10,)),
        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Dense(2),

        qlayer,

        tf.keras.layers.Dense(1, activation="sigmoid")

    ])

    return model

