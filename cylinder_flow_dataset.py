import os
import urllib.request
import scipy.io
import numpy as np
import torch

# extract cylinder_ test dataset from 
def load_and_prep_data(filename="cylinder_nektar_wake.mat"):
    url = "https://raw.githubusercontent.com/lululxvi/deepxde/master/examples/dataset/cylinder_nektar_wake.mat"

    if not os.path.exists(filename):
        print(f"Downloading dataset from {url}...")
        urllib.request.urlretrieve(url, filename)
        print("Download complete.")

    data = scipy.io.loadmat(filename)
    X_star = data['X_star']
    t_star = data['t']
    U_star = data['U_star']
    P_star = data['p_star']

    N, T = X_star.shape[0], t_star.shape[0]

    XX = np.tile(X_star[:, 0:1], (1, T))
    YY = np.tile(X_star[:, 1:2], (1, T))
    TT = np.tile(t_star.T, (N, 1))

    uu = U_star[:, 0, :]
    vv = U_star[:, 1, :]
    pp = P_star

    # Capture downscaled 2D data for low fidelity network
    lf_idx = np.arange(0, N, 8)
    xyt_lf = np.hstack([XX[lf_idx, :].flatten()[:, None], 
                        YY[lf_idx, :].flatten()[:, None], 
                        TT[lf_idx, :].flatten()[:, None]])
    uvp_lf = np.hstack([uu[lf_idx, :].flatten()[:, None], 
                        vv[lf_idx, :].flatten()[:, None], 
                        pp[lf_idx, :].flatten()[:, None]])

    # Capture 0D data at 4 points in the environment denoted by the indeces below
    sensor_idx = [500, 1200, 2500, 3800]
    xyt_hf = np.hstack([XX[sensor_idx, :].flatten()[:, None], 
                        YY[sensor_idx, :].flatten()[:, None], 
                        TT[sensor_idx, :].flatten()[:, None]])
    uvp_hf = np.hstack([uu[sensor_idx, :].flatten()[:, None], 
                        vv[sensor_idx, :].flatten()[:, None], 
                        pp[sensor_idx, :].flatten()[:, None]])

    # extract collocated data
    pde_indices = np.random.choice(N * T, size=10000, replace=False)
    xyt_full = np.hstack([XX.flatten()[:, None], YY.flatten()[:, None], TT.flatten()[:, None]])
    xyt_collocation = xyt_full[pde_indices, :]

    return (
        torch.tensor(xyt_lf, dtype=torch.float32),
        torch.tensor(uvp_lf, dtype=torch.float32),
        torch.tensor(xyt_hf, dtype=torch.float32),
        torch.tensor(uvp_hf, dtype=torch.float32),
        torch.tensor(xyt_collocation, dtype=torch.float32)
    )