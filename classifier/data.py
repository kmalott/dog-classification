import torch
import torchvision
import torchvision.transforms as transforms

from pathlib import Path

def load_data(in_path='./data/', batch_size=32, max_classes=10):
    # load images from data into torch dataset
    # return dataloaders
    train_path = Path(f'{in_path}train/')
    eval_path = Path(f'{in_path}eval/')

    transform = transforms.Compose([transforms.ToTensor()])
    train_data = torchvision.datasets.ImageFolder(train_path, transform=transform)
    eval_data = torchvision.datasets.ImageFolder(eval_path, transform=transform)

    train_filtered_samples = [sample for sample in train_data.samples if sample[1] <= max_classes]
    train_data.samples = train_filtered_samples
    train_data.targets = [s[1] for s in train_filtered_samples]

    eval_filtered_samples = [sample for sample in eval_data.samples if sample[1] <= max_classes]
    eval_data.samples = eval_filtered_samples
    eval_data.targets = [s[1] for s in eval_filtered_samples]

    # generator = torch.Generator().manual_seed(seed)
    # split = torch.utils.data.random_split(data, [train_split, (1-train_split)], generator=generator)
    # train_data = split[0]
    # val_data = split[1]

    train_loader = torch.utils.data.DataLoader(train_data, shuffle=True, batch_size=batch_size)
    eval_loader = torch.utils.data.DataLoader(eval_data, shuffle=True, batch_size=batch_size)

    return (train_loader, eval_loader)