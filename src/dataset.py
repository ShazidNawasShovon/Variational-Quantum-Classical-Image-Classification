import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

def get_dataloaders(batch_size=32, data_dir='./data'):
    """
    Creates DataLoaders for the MNIST dataset, filtered for digits 0 and 1.

    Args:
        batch_size (int): Batch size for training and testing.
        data_dir (str): Directory to store the dataset.

    Returns:
        train_loader (DataLoader): DataLoader for the training set.
        test_loader (DataLoader): DataLoader for the test set.
    """
    
    # Define transformations: Convert to Tensor and Normalize
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # Download and load training and test datasets
    train_dataset = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)

    # Filter for digits 0 and 1
    def filter_01(dataset):
        indices = [i for i, (img, label) in enumerate(dataset) if label in [0, 1]]
        return Subset(dataset, indices)

    train_subset = filter_01(train_dataset)
    test_subset = filter_01(test_dataset)

    # Create DataLoaders
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_subset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader

if __name__ == "__main__":
    # Quick test to verify shapes and classes
    train_loader, _ = get_dataloaders(batch_size=4)
    images, labels = next(iter(train_loader))
    print(f"Batch shape: {images.shape}")
    print(f"Labels: {labels}")
