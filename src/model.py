import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F

class HybridQCNN(nn.Module):
    """
    Hybrid Quantum-Classical Neural Network for image classification.
    
    Architecture:
    - Classical: 2 Conv2D layers with MaxPool and ReLU.
    - Bottleneck: Flatten to 4 classical features.
    - Quantum: 4 qubits using AngleEmbedding and StrongEntanglingLayers.
    - Output: A linear layer for binary classification.
    """
    def __init__(self, n_qubits=4, n_layers=2, q_delta=0.01):
        super(HybridQCNN, self).__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        
        # Classical CNN Backbone
        # Input: 1 x 28 x 28
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5) 
        # 28x28 -> 24x24 -> MaxPool(2) -> 12x12
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        # 12x12 -> 8x8 -> MaxPool(2) -> 4x4
        self.dropout = nn.Dropout2d()
        
        # Fully connected layer to reduce to n_qubits features
        self.fc_to_quantum = nn.Linear(16 * 4 * 4, n_qubits)

        # Quantum Layer
        self.dev = qml.device("default.qubit", wires=n_qubits)
        self.qnode = qml.QNode(self._circuit, self.dev, interface="torch")
        
        # Weight shape for StronglyEntanglingLayers: (n_layers, n_qubits, 3)
        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        self.q_layer = qml.qnn.TorchLayer(self.qnode, weight_shapes)
        
        # Final prediction layer
        # The quantum layer outputs n_qubits expectation values
        self.fc_out = nn.Linear(n_qubits, 1) # Binary classification

    def _circuit(self, inputs, weights):
        """
        PennyLane Quantum Circuit.
        
        Args:
            inputs (torch.Tensor): Input features (angles).
            weights (torch.Tensor): Trainable weights for entangling layers.
        """
        qml.AngleEmbedding(inputs, wires=range(self.n_qubits))
        qml.StronglyEntanglingLayers(weights, wires=range(self.n_qubits))
        # Measurement: Expectation value of PauliZ for each qubit
        return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

    def forward(self, x):
        # Classical path
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2(x), 2))
        x = x.view(-1, 16 * 4 * 4)
        
        # Map to quantum features (angles)
        # We use tanh to bound values to [-1, 1], then scale by pi to [-pi, pi]
        x = self.fc_to_quantum(x)
        x = torch.tanh(x) * torch.pi 
        
        # Quantum path
        x = self.q_layer(x)
        
        # Final classification
        x = self.fc_out(x)
        return x # Returns logits (apply sigmoid/BCEWithLogitsLoss externally)

if __name__ == "__main__":
    # Smoke test
    model = HybridQCNN()
    dummy_input = torch.randn(2, 1, 28, 28)
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")
    print("Model initialized successfully.")
