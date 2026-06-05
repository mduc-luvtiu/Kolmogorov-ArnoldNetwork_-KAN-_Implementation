import torch
import torch.optim as optim
from kan import KAN

# Synthetic dataset function from the paper: f(x, y) = exp(sin(pi*x) + y^2)
def target_function(x, y):
    return torch.exp(torch.sin(torch.pi * x) + y**2)

def main():
    # Set seed for reproducibility
    torch.manual_seed(42)
    
    # Generate data in range [-1, 1]
    num_samples = 1000
    X = torch.rand(num_samples, 2) * 2 - 1
    y = target_function(X[:, 0], X[:, 1]).unsqueeze(1)
    
    # Create a KAN model with shape [2, 5, 1]
    # (2 inputs, 5 hidden nodes, 1 output)
    model = KAN(layers_hidden=[2, 5, 1], grid_size=5, spline_order=3)
    
    # Define optimizer and loss
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.MSELoss()
    
    print("Starting training...")
    epochs = 500
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # Periodically update grid bounds based on activation distributions
        update_grid = (epoch < 50) and (epoch % 10 == 0)
        
        predictions = model(X, update_grid=update_grid)
        loss = criterion(predictions, y)
        
        loss.backward()
        optimizer.step()
        
        if epoch % 50 == 0:
            print(f"Epoch {epoch:>3} | MSE Loss: {loss.item():.4f}")
            
    print(f"Final Epoch {epochs} | MSE Loss: {loss.item():.4f}")
    print("Training finished.")

if __name__ == "__main__":
    main()
