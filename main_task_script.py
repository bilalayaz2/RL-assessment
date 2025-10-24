
import torch
import torch.nn as nn
import torch.optim as optim
import random
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler

# Import from helpers
from helpers import get_imbalanced_data, SimpleNet

def focal_loss(inputs, targets, alpha=0.25, gamma=2.0):
    # Compute softmax probabilities
    probs = torch.nn.functional.softmax(inputs, dim=1)
    
    # Get probability of true class for each sample
    pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    
    # Compute log probability of true class
    log_pt = torch.nn.functional.log_softmax(inputs, dim=1)
    log_pt = log_pt.gather(1, targets.unsqueeze(1)).squeeze(1)
    
    # Class-balanced alpha: higher weight for minority class (assume label 1 is minority)
    alpha_t = torch.where(targets == 1, 1 - alpha, alpha)
    
    # Apply focal loss formula: -alpha_t * (1 - pt)^gamma * log_pt
    focal_loss = -alpha_t * ((1 - pt.clamp(min=1e-8)) ** gamma) * log_pt  # Added clamp for stability
    
    return torch.mean(focal_loss)

def run_training():
    # Set random seed for reproducibility
    random.seed(42)
    torch.manual_seed(random.randint(0, 10000))
    
    # Get imbalanced data
    X_train, y_train, X_test, y_test = get_imbalanced_data()
    
    # Convert to tensors
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)
    
    # Initialize model
    model = SimpleNet()
    
    # Initialize weights
    def init_weights(m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            m.bias.data.fill_(0.01)
    model.apply(init_weights)
    
    # Setup optimizer with random learning rate
    optimizer = optim.Adam(model.parameters(), lr=random.uniform(0.0005, 0.002))
    
    # Create weighted sampler to handle imbalance
    count0 = (y_train == 0).sum().item()
    count1 = (y_train == 1).sum().item()
    weights = torch.zeros(len(y_train))
    weights[y_train == 0] = 1.0 / count0
    weights[y_train == 1] = 1.0 / count1
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
    
    # Create DataLoader
    dataset = TensorDataset(X_train, y_train)
    loader = DataLoader(dataset, batch_size=32, sampler=sampler)
    
    # Training loop
    num_epochs = random.randint(80, 120)
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        num_batches = 0
        for data, target in loader:
            optimizer.zero_grad()
            outputs = model(data)
            loss = focal_loss(outputs, target, alpha=0.25, gamma=2.0)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            num_batches += 1
        
        # Print loss every 5 epochs
        if (epoch + 1) % 5 == 0:
            avg_loss = epoch_loss / num_batches
            print(f"Epoch [{epoch + 1}/{num_epochs}], Avg Loss: {avg_loss:.4f}")
    
    # Save trained model
    torch.save(model.state_dict(), "trained_model.pth")

if __name__ == "__main__":
    run_training()
