from read_data import read_gravimetry_data, generate_mask
import numpy as np
import argparse
from INR import get_model, FusionRank1MLP
import torch
from tqdm import tqdm
from utils import set_seed, print_dict
import wandb
import os
import matplotlib.pyplot as plt


def main(args):

    if not os.path.exists("weights"):
        os.makedirs("weights")

    set_seed(args.seed)
    name = f"{args.model_type}_e_{args.epochs}_lr_{args.lr}_s_{args.seed}_mt_{args.model_type}_hl_{args.hidden_layers}_hf_{args.hidden_features}_fo_{args.first_omega}_ho_{args.hidden_omega}_sc_{args.scale}_nf_{args.N_freqs}_fbs_{args.first_bias_scale}_srg_{args.scale_req_grad}_{args.data_load}_sr_{args.sample_rate}"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    args.phi = args.phi_1
    model_1 = get_model(args).to(device)
    model_1.load_state_dict(torch.load(f"weights/{name}_p_{args.phi_1}.pth"))
    model_1.eval()

    args.phi = args.phi_2
    model_2 = get_model(args).to(device)
    model_2.load_state_dict(torch.load(f"weights/{name}_p_{args.phi_2}.pth"))
    model_2.eval()

    args.phi = args.phi_3
    model_3 = get_model(args).to(device)
    model_3.load_state_dict(torch.load(f"weights/{name}_p_{args.phi_3}.pth"))
    model_3.eval()

    fusion_model = FusionRank1MLP(hidden_features=args.hidden_features, hidden_layers=args.hidden_layers, in_features=3, out_features=1).to(device)

    name = f"FUSION_{name}_p1_{args.phi_1}_p2_{args.phi_2}_p3_{args.phi_3}"

    fusion_model.load_state_dict(torch.load(f"weights/{name}.pth"))
    fusion_model.eval()

    if args.data_load == "volcan":
        east, north, anomaly = read_gravimetry_data(normalize=True)

        #####################################

        min_east, max_east = east.min(), east.max()
        min_north, max_north = north.min(), north.max()

        grid_size = args.grid_size
        grid_east = np.linspace(min_east, max_east, grid_size)
        grid_north = np.linspace(min_north, max_north, grid_size)
        grid_east, grid_north = np.meshgrid(grid_east, grid_north)
        grid_points = np.stack([grid_east.ravel(), grid_north.ravel()], axis=-1)

    elif args.data_load == "synthetic":
        img = np.load("data/data_grav.npy")
        # mask = np.load("data/mask.npy")
        mask = generate_mask(img.shape[0], sample_rate=args.sample_rate)
        sampled_img = img * mask

        H, W = img.shape

        coords = torch.stack(torch.meshgrid([torch.linspace(-1, 1, H), torch.linspace(-1, 1, W)], indexing="ij"), dim=-1).view(-1, 2).to(device)
        grid_points = coords.cpu().numpy()

    with torch.no_grad():
        f1 = model_1(coords)
        f2 = model_2(coords)
        f3 = model_3(coords)

    inputs_cat = torch.cat([f1, f2, f3], dim=-1)
    with torch.no_grad():
        predictions = fusion_model(inputs_cat).squeeze().cpu().detach().numpy()

    if args.data_load == "volcan":
        plt.figure(figsize=(12, 8))
        scatter = plt.scatter(grid_east, grid_north, c=predictions, cmap="RdBu_r", s=10, alpha=0.7)
        plt.colorbar(scatter, label="Predicted Anomalia Residual (mGal)")
        plt.xlabel("Este (m)")
        plt.ylabel("Norte (m)")
        plt.title("INR Model Predictions for Gravimetric Residual Anomaly")
        plt.ticklabel_format(style="scientific", axis="both", scilimits=(0, 0))
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    elif args.data_load == "synthetic":
        plt.figure(figsize=(12, 8))
        plt.subplot(1, 3, 1)
        plt.title("Original Image")
        plt.imshow(img, cmap="RdBu_r")
        plt.colorbar()
        plt.subplot(1, 3, 2)
        plt.title("Sampled Image with Mask")
        plt.imshow(sampled_img, cmap="RdBu_r")
        plt.colorbar()
        plt.subplot(1, 3, 3)
        plt.title("INR Model Predictions")
        plt.imshow(predictions.reshape(H, W), cmap="RdBu_r")
        plt.colorbar()
        plt.tight_layout()
        plt.show()

        error = np.mean((predictions - img.ravel()) ** 2)
        print(f"MSE Error: {error}")
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train INR model on gravimetry data")
    parser.add_argument("--in_features", type=int, default=2, help="Number of input features")
    parser.add_argument("--out_features", type=int, default=1, help="Number of output features")
    parser.add_argument("--epochs", type=int, default=10000, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")

    parser.add_argument("--model_type", type=str, default="pemlp", choices=["siren", "finer", "wire", "gauss", "pemlp", "rank1mlp"], help="Type of INR model to use")
    parser.add_argument("--hidden_layers", type=int, default=3, help="hidden_layers")
    parser.add_argument("--hidden_features", type=int, default=256, help="hidden_features")

    #
    parser.add_argument("--first_omega", type=float, default=30, help="(siren, wire, finer)")
    parser.add_argument("--hidden_omega", type=float, default=30, help="(siren, wire, finer)")
    parser.add_argument("--scale", type=float, default=30, help="simga (wire, guass)")
    parser.add_argument("--N_freqs", type=int, default=10, help="(PEMLP)")

    # finer
    parser.add_argument("--first_bias_scale", type=float, default=None, help="bias_scale of the first layer")
    parser.add_argument("--scale_req_grad", type=bool, default=False)

    # wandb
    parser.add_argument("--wandb_project", type=str, default="INR_gravimetry")

    # Red Ana
    parser.add_argument("--phi_1", type=float, default=0.0, help="phase shift for PEMLP")
    parser.add_argument("--phi_2", type=float, default=np.pi / 2, help="phase shift for PEMLP")
    parser.add_argument("--phi_3", type=float, default=np.pi / 4, help="phase shift for PEMLP")

    # data
    parser.add_argument("--data_load", type=str, default="synthetic", choices=["volcan", "synthetic"], help="Type of data to use")
    parser.add_argument("--sample_rate", type=float, default=0.2, help="Sample rate for synthetic data") #change this according to the subsampling used in training

    args = parser.parse_args()

    print_dict(vars(args))
    main(args)
