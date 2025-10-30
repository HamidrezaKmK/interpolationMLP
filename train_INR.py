from read_data import read_gravimetry_data, generate_mask
import numpy as np
import argparse
from INR import get_model
import torch
from tqdm import tqdm
from utils import set_seed, print_dict
import wandb
import os

def main(args):

    if not os.path.exists("weights"):
        os.makedirs("weights")

    set_seed(args.seed)
    name = f"{args.model_type}_e_{args.epochs}_lr_{args.lr}_s_{args.seed}_mt_{args.model_type}_hl_{args.hidden_layers}_hf_{args.hidden_features}_fo_{args.first_omega}_ho_{args.hidden_omega}_sc_{args.scale}_nf_{args.N_freqs}_fbs_{args.first_bias_scale}_srg_{args.scale_req_grad}_{args.data_load}_sr_{args.sample_rate}_p_{args.phi}"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = get_model(args).to(device)

    if args.data_load == "volcan":
        east, north, anomaly = read_gravimetry_data(normalize=True)
    elif args.data_load == "synthetic":
        img = np.load("data/data_grav.npy")
        # mask = np.load("data/mask.npy")
        mask = generate_mask(img.shape[0], sample_rate=args.sample_rate)

        H, W = img.shape

        gt = torch.from_numpy(img).float().to(device).view(-1)
        coords = torch.stack(torch.meshgrid([torch.linspace(-1, 1, H), torch.linspace(-1, 1, W)], indexing="ij"), dim=-1).view(-1, 2).to(device)

        valid = torch.from_numpy(mask).bool().view(-1).to(device)

        coords_valid = coords[valid]
        east, north = coords_valid[:, 0].cpu().numpy(), coords_valid[:, 1].cpu().numpy()
        anomaly = gt[valid].cpu().numpy()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = torch.nn.MSELoss()

    current_loss = float("inf")

    pbar = tqdm(list(range(args.epochs)))

    wandb.init(project=args.wandb_project, name=name, config=vars(args))

    for epoch in pbar:
        model.train()

        inputs = torch.from_numpy(np.stack([east, north], axis=-1)).float().to(device)
        targets = torch.from_numpy(anomaly).float().unsqueeze(-1).to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        wandb.log({"train_loss": loss.item()})
        pbar.set_description(f"Epoch {epoch+1}/{args.epochs}, Loss: {loss.item():.15f}")

        if loss.item() < current_loss:
            torch.save(model.state_dict(), f"weights/{name}.pth")

    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train INR model on gravimetry data")
    parser.add_argument("--in_features", type=int, default=2, help="Number of input features")
    parser.add_argument("--out_features", type=int, default=1, help="Number of output features")
    parser.add_argument("--epochs", type=int, default=100_000, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")

    parser.add_argument("--model_type", type=str, default="pemlp", choices=["siren", "finer", "wire", "gauss", "pemlp", "rank1mlp"], help="Type of INR model to use")
    parser.add_argument("--hidden_layers", type=int, default=3, help="hidden_layers")  # 18
    parser.add_argument("--hidden_features", type=int, default=256, help="hidden_features")

    #
    parser.add_argument("--first_omega", type=float, default=30, help="(siren, wire, finer)")
    parser.add_argument("--hidden_omega", type=float, default=30, help="(siren, wire, finer)")
    parser.add_argument("--scale", type=float, default=30, help="simga (wire, guass)")
    parser.add_argument("--N_freqs", type=int, default=10, help="(PEMLP)")  # 31

    # finer
    parser.add_argument("--first_bias_scale", type=float, default=None, help="bias_scale of the first layer")
    parser.add_argument("--scale_req_grad", type=bool, default=False)

    # wandb
    parser.add_argument("--wandb_project", type=str, default="INR_gravimetry")

    # Red Ana
    parser.add_argument("--phi", type=float, default=np.pi/2, help="phase shift for PEMLP")  # shifting of the positional encoding: 0.0, np.pi/2 , np.pi/4

    # data
    parser.add_argument("--data_load", type=str, default="synthetic", choices=["volcan", "synthetic"], help="Type of data to use")
    parser.add_argument("--sample_rate", type=float, default=0.2, help="Sample rate for synthetic data")

    args = parser.parse_args()

    print_dict(vars(args))
    main(args)
