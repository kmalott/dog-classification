import argparse
import onnxruntime
import numpy as np
import pandas as pd
import torch
import yaml
import torch.utils.tensorboard as tb
from tqdm import tqdm
from sklearn.metrics import classification_report

from .data import load_data

NUM_CLASSES = 9

def load_params(config_path):
    with open(config_path) as f:
        return yaml.safe_load(f)

def eval(model_dir: str,
    output_dir: str,
    batch_size: int,
    config: str = "params.yaml",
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
    params = load_params(config)["eval"]

    # Override with yaml params if CLI not provided
    batch_size = batch_size if batch_size is not None else params["batch_size"]
    model_dir = model_dir if model_dir is not None else params["model_dir"]
    output_dir = output_dir if output_dir is not None else params["output_dir"]

    # load trained classifier
    session = onnxruntime.InferenceSession(
        model_dir, providers=["CPUExecutionProvider"]
    )

    # load data loader
    train_data, val_data = load_data('./data/', batch_size=batch_size)

    # create loss functions and optimizer
    cse_loss = torch.nn.CrossEntropyLoss()
    val_loss = 0

    # reset accuracy counters
    acc = 0
    total = 0

    # store predictions labels
    all_preds = []
    all_labels = []

    # evaluation loop
    for img, label in tqdm(val_data):
        img, label = img.to(device), label.to(device)
        # out = classifier(img)
        out = torch.Tensor(session.run(None, {"x": np.array(img)})[0][0])
        loss = cse_loss(out, label)
        preds = torch.nn.functional.softmax(out, dim=-1).argmax(dim=-1)
        acc += torch.sum(preds.cpu() == label.cpu())
        all_preds.append(preds.cpu())
        all_labels.append(label.cpu())
        total += label.cpu().shape[0]
        val_loss += loss.item()
    acc = acc.float() / total

    # compute F1 metrics
    metrics = classification_report(all_labels, all_preds, output_dict=True)
        
    # save to csv    
    metrics_df = pd.DataFrame(metrics).transpose()
    metrics_df.to_csv(output_dir, index=True)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str)
    parser.add_argument("--output_dir", type=str)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--batch_size", type=int)

    # pass all arguments to train
    eval(**vars(parser.parse_args()))