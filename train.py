import torch
import torch.nn as nn
import torch.optim as optim

import onnxscript
import onnxruntime
import onnx

from PINN_model import MF_PINN
from cylinder_flow_dataset import load_and_prep_data


def train_mfpinn(
    model,
    xyt_lf, uvp_lf,        # Low-fidelity coarse dataset
    xyt_hf, uvp_hf,        # High-fidelity sparse sensor readings
    xyt_collocation,       # Domain grid points
    epochs=3000,
    lr=1e-3,
    weights={'lf': 1.0, 'hf': 10.0, 'pde': 1.0}
):
    # test to run on GPU if possible
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # Push data to device
    xyt_lf, uvp_lf = xyt_lf.to(device), uvp_lf.to(device)
    xyt_hf, uvp_hf = xyt_hf.to(device), uvp_hf.to(device)
    xyt_collocation = xyt_collocation.to(device)
    
    mse_loss = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()

        # low fidelity data loss
        lf_pred = model.lf_net(xyt_lf)
        loss_lf = mse_loss(lf_pred, uvp_lf)

        # high fidelity data loss
        hf_pred = model(xyt_hf)
        loss_hf = mse_loss(hf_pred, uvp_hf)

        # PDE loss
        loss_pde = model.navier_stokes_residual(xyt_collocation)

        # total loss
        total_loss = (
            weights['lf'] * loss_lf +
            weights['hf'] * loss_hf +
            weights['pde'] * loss_pde
        )
        
        total_loss.backward()
        optimizer.step()
        
        if epoch % 500 == 0 or epoch == 1:
            print(
                f"Epoch [{epoch:4d}/{epochs}] | "
                f"Total: {total_loss.item():.6f} | "
                f"LF: {loss_lf.item():.6f} | "
                f"HF (Sensor): {loss_hf.item():.6f} | "
                f"PDE: {loss_pde.item():.6f}"
            )

    return model


if __name__ == "__main__":
    xyt_lf, uvp_lf, xyt_hf, uvp_hf, xyt_collocation = load_and_prep_data()

    model = MF_PINN(hidden_dim=64)
    trained_model = train_mfpinn(
        model,
        xyt_lf, uvp_lf,
        xyt_hf, uvp_hf,
        xyt_collocation,
        epochs=2000,
        lr=5e-3
    )

    trained_model.eval()

    # Move model and dummy input to CPU for ONNX export
    export_device = torch.device('cpu')
    trained_model = trained_model.to(export_device)
    dummy_inputs = (torch.randn(1, 3, device=export_device),)

    onnx_program = torch.onnx.export(
        model=trained_model,
        args=dummy_inputs,
        f="MF_PINN_model.onnx",
        dynamo=True
    )