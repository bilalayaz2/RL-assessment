import torch
import torch.nn as nn
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

def get_imbalanced_data(n_samples=1000, weights=[0.95, 0.05], random_state=42):
    """
    Generates an imbalanced binary classification dataset using sklearn.

    Args:
        n_samples (int): Total number of samples.
        weights (list): Proportion of samples per class (should sum to 1).
        random_state (int): Random seed for reproducibility.

    Returns:
        tuple: Contains (X_train, y_train), (X_test, y_test) as PyTorch tensors.
    """
    X, y = make_classification(
        n_samples=n_samples,
        n_features=20,       
        n_informative=10,    
        n_redundant=5,      
        n_clusters_per_class=2,
        weights=weights,     
        flip_y=0.05,        
        random_state=random_state
    )

  
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)
    X_train, X_test, y_train, y_test = train_test_split(
        X_tensor, y_tensor, test_size=0.2, random_state=random_state, stratify=y )

    return (X_train, y_train), (X_test, y_test)

class SimpleNet(nn.Module):
    """
    A simple Multi-Layer Perceptron (MLP) for binary classification.
    """
    def __init__(self, input_features=20, hidden_dim=50, output_dim=2):
        super(SimpleNet, self).__init__()
        self.layer_1 = nn.Linear(input_features, hidden_dim)
        self.relu = nn.ReLU()
        self.layer_2 = nn.Linear(hidden_dim, output_dim) 

    def forward(self, x):
        x = self.layer_1(x)
        x = self.relu(x)
        x = self.layer_2(x)
        return x

