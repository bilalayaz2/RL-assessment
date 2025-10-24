
import torch
import torch.nn as nn
import numpy as np

def focal_loss_reference(inputs, targets, alpha=0.25, gamma=2.0):
    """
    Reference implementation of Focal Loss for multi-class classification.
    
    This is provided as a reference - you should implement your own version
    in main_task_script.py following the exact same logic.
    
    Args:
    - inputs: Raw model outputs/logits (batch_size, num_classes)
    - targets: Ground truth labels (batch_size,)
    - alpha: Class balance parameter (scalar)
    - gamma: Focusing parameter
    
    Returns:
    - Mean focal loss
    """
    # Compute softmax probabilities
    probs = torch.nn.functional.softmax(inputs, dim=1)
    
    # Get probability of true class for each sample
    pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    
    # Compute log probability of true class
    log_pt = torch.nn.functional.log_softmax(inputs, dim=1)
    log_pt = log_pt.gather(1, targets.unsqueeze(1)).squeeze(1)
    
    # Compute focal weight: (1 - pt)^gamma
    focal_weight = (1 - pt) ** gamma
    
    # Compute cross-entropy loss: -log_pt
    ce_loss = -log_pt
    
    # Apply focal weight
    focal_loss = focal_weight * ce_loss
    
    # Apply alpha weighting
    # For binary classification: alpha for class 1, (1-alpha) for class 0
    if inputs.size(1) == 2:  # Binary classification
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    else:  # Multi-class: use alpha for all classes
        alpha_t = alpha
    
    # Apply alpha weighting
    focal_loss = alpha_t * focal_loss
    
    return torch.mean(focal_loss)

def get_imbalanced_data():
    """
    Generate synthetic imbalanced dataset
    """
    # Create imbalanced dataset
    np.random.seed(42)
    
    # More samples for class 0, fewer for class 1
    n_samples_class0 = 1000
    n_samples_class1 = 100
    
    # Feature dimension
    feature_dim = 10
    
    # Generate data
    X_class0 = np.random.randn(n_samples_class0, feature_dim)
    X_class1 = np.random.randn(n_samples_class1, feature_dim)
    
    X_train = np.vstack([X_class0[:800], X_class1[:20]])
    y_train = np.hstack([np.zeros(800), np.ones(20)])
    
    X_test = np.vstack([X_class0[800:], X_class1[20:]])
    y_test = np.hstack([np.zeros(200), np.ones(80)])
    
    return X_train, y_train, X_test, y_test

class SimpleNet(nn.Module):
    def __init__(self):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(10, 20)  # input dimension matches feature dimension
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(20, 2)   # 2 classes
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x
