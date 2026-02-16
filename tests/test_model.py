import torch
import pytest
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.model import HybridQCNN

def test_model_initialization():
    model = HybridQCNN(n_qubits=4)
    assert model.n_qubits == 4
    assert isinstance(model, torch.nn.Module)

def test_forward_pass_shape():
    model = HybridQCNN(n_qubits=4)
    batch_size = 5
    # MNIST input shape: (Batch, Channel, Height, Width)
    dummy_input = torch.randn(batch_size, 1, 28, 28)
    
    output = model(dummy_input)
    
    # Expected output shape: (batch_size, 1) for binary classification
    assert output.shape == (batch_size, 1)

def test_quantum_layer_integration():
    """Verify that gradients can flow through the quantum layer."""
    model = HybridQCNN(n_qubits=4)
    dummy_input = torch.randn(2, 1, 28, 28)
    output = model(dummy_input)
    loss = output.mean()
    loss.backward()
    
    # Check if gradients are populated for quantum weights
    # Note: PennyLane TorchLayer weights are parameters
    has_grad = False
    for name, param in model.named_parameters():
        if "q_layer" in name and param.grad is not None:
            has_grad = True
            break
            
    assert has_grad, "Gradients should flow through the quantum layer"
