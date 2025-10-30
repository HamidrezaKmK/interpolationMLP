import pandas as pd
import numpy as np


def read_txt_data(normalize: bool = False):
    data_path = "data/data_grav_more_dense.txt"
    data = pd.read_csv(data_path, sep=r"\s+", engine="python")
    x = data["x"].values
    y = data["y"].values
    value = data["value"].values

    if normalize:
        value = 2 * (value - value.min()) / (value.max() - value.min()) - 1
        x = 2 * (x - x.min()) / (x.max() - x.min()) - 1
        y = 2 * (y - y.min()) / (y.max() - y.min()) - 1

    return x, y, value


def save_as_img():
    x, y, value = read_txt_data(normalize=True)
    h = int(np.sqrt(len(value)))

    img = value.reshape(h, h)
    np.save("data/data_grav.npy", img)


def generate_mask(size: int, sample_rate: float = 0.1):
    mask = np.random.rand(size, size) < sample_rate
    print(f"Sampling rate: {mask.mean():.4f}")
    return mask.astype(np.float32)


def read_gravimetry_data(normalize: bool = False):
    df = pd.read_excel("data/Datos_Gravimetria_Anomalia_Residual/Puntos_Grilla_Anomalia_Residual_SGC.xlsx")
    east = df["Este"].values
    north = df["Norte"].values
    anomaly = df["Anomalia_Residual"].values

    if normalize:
        anomaly = 2 * (anomaly - anomaly.min()) / (anomaly.max() - anomaly.min()) - 1
        east = 2 * (east - east.min()) / (east.max() - east.min()) - 1
        north = 2 * (north - north.min()) / (north.max() - north.min()) - 1

    return east, north, anomaly


if __name__ == "__main__":
    volcan = False

    if volcan:
        east, north, anomaly = read_gravimetry_data(normalize=True)

        print("Data loaded successfully.")
        print(f"East shape: {east.shape}, North shape: {north.shape}, Anomaly shape: {anomaly.shape}")

        import matplotlib.pyplot as plt

        plt.figure(figsize=(12, 8))
        scatter = plt.scatter(east, north, c=anomaly, cmap="RdBu_r", s=10, alpha=0.7)

        plt.colorbar(scatter, label="Anomalia Residual (mGal)")

        plt.xlabel("Este (m)")
        plt.ylabel("Norte (m)")
        plt.title("Gravimetric Residual Anomaly")

        plt.ticklabel_format(style="scientific", axis="both", scilimits=(0, 0))

        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    else:
        x, y, value = read_txt_data(normalize=True)

        print("Data loaded successfully.")
        print(f"x shape: {x.shape}, y shape: {y.shape}, value shape: {value.shape}")

        import matplotlib.pyplot as plt

        plt.figure(figsize=(12, 8))
        scatter = plt.scatter(x, y, c=value, cmap="RdBu_r", s=10, alpha=0.7)

        plt.colorbar(scatter, label="Value")

        plt.xlabel("X")
        plt.ylabel("Y")
        plt.title("Data from data_grav.txt")

        plt.ticklabel_format(style="scientific", axis="both", scilimits=(0, 0))

        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

        save_as_img()

        data = np.load("data/data_grav.npy")

        plt.imshow(data, cmap="RdBu_r")
        plt.colorbar()
        plt.show()

        mask = generate_mask(data.shape[0])
        np.save("data/mask.npy", mask)
        plt.imshow(mask, cmap="gray")
        plt.colorbar()
        plt.show()
