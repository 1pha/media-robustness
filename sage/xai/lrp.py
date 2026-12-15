import torch
import torch.nn as nn
import torch.nn.functional as F

class LRP:
    def __init__(self, model: nn.Module, epsilon: float = 1e-6):
        self.model = model.eval()
        self.epsilon = epsilon
        self.activations = []
        self.layers = []

    def attribute(self, input_tensor: torch.Tensor, target: int = None):
        self.activations = []
        self.layers = []

        # Track layers manually (we don't want containers like Sequential etc.)
        for module in self.model.modules():
            if isinstance(module, (nn.Conv3d, nn.Linear, nn.ReLU, nn.BatchNorm3d)):
                self.layers.append(module)

        # Forward pass with activation capture
        x = input_tensor.requires_grad_(True)
        A = x
        for layer in self.layers:
            A = layer(A)
            self.activations.append(A)

        output = A
        if target is None:
            target = torch.argmax(output, dim=1)

        # Init relevance
        relevance = torch.zeros_like(output)
        for i, t in enumerate(target):
            relevance[i, t] = output[i, t]

        # Backward pass (manual LRP propagation)
        for i in reversed(range(len(self.layers))):
            layer = self.layers[i]
            A = self.activations[i - 1] if i > 0 else x
            relevance = relprop(layer, relevance, A, epsilon=self.epsilon)

        return relevance


def relprop(module, R, A, epsilon=1e-6):
    if isinstance(module, nn.Conv3d):
        return conv3d_relprop(module, A, R, epsilon)
    elif isinstance(module, nn.Linear):
        return linear_relprop(module, A, R, epsilon)
    elif isinstance(module, nn.ReLU):
        return R * (A > 0).float()
    elif isinstance(module, nn.BatchNorm3d):
        return R  # approximation
    else:
        raise NotImplementedError(f"No LRP rule for {type(module)}")


def conv3d_relprop(conv, A, R, epsilon=1e-6):
    with torch.enable_grad():
        A = A.requires_grad_(True)
        Z = conv(A)
        Z += epsilon * torch.sign(Z)
        S = R / Z
        Z.backward(S, retain_graph=True)
        return A * A.grad


def linear_relprop(fc, A, R, epsilon=1e-6):
    with torch.enable_grad():
        A = A.requires_grad_(True)
        Z = fc(A)
        Z += epsilon * torch.sign(Z)
        S = R / Z
        Z.backward(S, retain_graph=True)
        return A * A.grad