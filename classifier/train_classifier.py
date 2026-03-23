import argparse
from datetime import datetime
from pathlib import Path
import onnx
import yaml
import os
import numpy as np
import torch
from torchvision.models import convnext_small, ConvNeXt_Small_Weights, convnext_tiny, ConvNeXt_Tiny_Weights, efficientnet_v2_s, EfficientNet_V2_S_Weights
import torch.utils.tensorboard as tb
from tqdm import tqdm

from .convnext import ConvNext
from .data import load_data

NUM_CLASSES = 9

def load_params(config_path):
    with open(config_path) as f:
        return yaml.safe_load(f)

def train(num_epoch: int,
    lr: float,
    batch_size: int,
    model_dir: str,
    config: str = "params.yaml",
    exp_dir: str = "logs",
    model_name: str = "model",
    seed: int = 2024, 
    **kwargs,
):
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # set random seed so each run is deterministic
    torch.manual_seed(seed)
    np.random.seed(seed)

    # load yaml args
    params = load_params(config)["train"]

    # Override with yaml params if CLI not provided
    num_epoch = num_epoch if num_epoch is not None else params["num_epoch"]
    lr = lr if lr is not None else params["lr"]
    batch_size = batch_size if batch_size is not None else params["batch_size"]
    model_dir = Path(model_dir) / f"{model_name}_{datetime.now().strftime('%m%d_%H%M%S')}" if model_dir is not None else params["model_dir"]

    # directory with timestamp to save tensorboard logs and model checkpoints
    log_dir = Path(exp_dir) / f"{model_name}_{datetime.now().strftime('%m%d_%H%M%S')}"
    logger = tb.SummaryWriter(log_dir)

    # load custom ConvNext classifeir
    # classifier = ConvNext(blocks_section_1=s1, blocks_section_2=s2, blocks_section_3=s3, blocks_section_4=s4)
    # classifier = classifier.to(device)

    # load pretrained classifier
    # weights = ConvNeXt_Small_Weights.DEFAULT
    # model = convnext_small(weights=weights)

    weights = ConvNeXt_Tiny_Weights.DEFAULT
    model = convnext_tiny(weights=weights)

    # weights = EfficientNet_V2_S_Weights.DEFAULT
    # model = efficientnet_v2_s(weights=weights)

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = torch.nn.Linear(in_features, NUM_CLASSES)
    classifier = model.to(device)

    # load data loaders
    train_data, val_data = load_data('./data/', batch_size=batch_size)

    # create loss functions and optimizer
    cse_loss = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(params=classifier.parameters(), lr=lr)

    # training loop
    global_step = 0
    for epoch in range(num_epoch):
        classifier.train()

        # reset losses
        train_loss = torch.tensor([0.0])
        val_loss = torch.tensor([0.0])
        train_acc = torch.tensor([0.0])
        val_acc = torch.tensor([0.0])

        # reset accuracy counters
        acc = 0
        total = 0

        for img, label in tqdm(train_data):
            img, label = img.to(device), label.to(device)
            out = classifier(img)
            loss = cse_loss(out, label)
            acc += torch.sum(torch.nn.functional.softmax(out, dim=-1).argmax(dim=-1).cpu() == label.cpu())
            total += label.cpu().shape[0]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            global_step += 1
        acc = acc.float() / total
        train_acc = acc

        # reset accuracy counters
        acc = 0
        total = 0

        # disable gradient computation and switch to evaluation mode
        with torch.inference_mode():
            classifier.eval()
            for img, label in tqdm(val_data):
                img, label = img.to(device), label.to(device)
                out = classifier(img)
                loss = cse_loss(out, label)
                acc += torch.sum(torch.nn.functional.softmax(out, dim=-1).argmax(dim=-1).cpu() == label.cpu())
                total += label.cpu().shape[0]
                val_loss += loss.item()
            acc = acc.float() / total
            val_acc = acc
        
        # log train and validation loss
        logger.add_scalar('train_loss', train_loss, global_step)
        logger.add_scalar('val_loss', val_loss, global_step)
        logger.add_scalar('train_acc', train_acc, global_step)
        logger.add_scalar('val_acc', val_acc, global_step)

        # print losses
        print(
            f"Epoch {epoch + 1:2d} / {num_epoch:2d}: \n"
            f"train_loss={train_loss} \n"
            f"val_loss={val_loss} \n"
            f"train_acc={train_acc} \n"
            f"val_acc={val_acc} \n"
        )

    # save a copy of model weights in the log directory
    os.makedirs(Path(model_dir), exist_ok=True)
    torch.save(classifier, Path(model_dir) / f"{model_name}.pt")
    print(f"Model saved to {Path(model_dir) / f'{model_name}.pt'}")

    # export to onnx and save
    onnx_classifier = torch.onnx.export(classifier, torch.randn((1, 3, 128, 128)))
    onnx_path = Path(model_dir) / f"{model_name}.onnx"
    onnx_classifier.save(onnx_path)
    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="params.yaml")
    parser.add_argument("--exp_dir", type=str, default="logs/training")
    parser.add_argument("--model_name", type=str, default="model")
    parser.add_argument("--model_dir", type=str)
    parser.add_argument("--num_epoch", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--batch_size", type=int)

    # pass all arguments to train
    train(**vars(parser.parse_args()))