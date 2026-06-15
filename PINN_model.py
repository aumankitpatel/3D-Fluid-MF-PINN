import torch
import torch.nn as nn

class MF_PINN(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()

        # Low fidelity network
        self.lf_net = nn.Sequential(
            nn.Linear(3, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, 3)
        )

        # High fidelity network
        self.hf_net = nn.Sequential(
            nn.Linear(3 + 3, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, 3)
        )

    def forward(self, xyt):
        lf_out = self.lf_net(xyt)
        hf_in = torch.cat([xyt, lf_out], dim=1)
        hf_out = self.hf_net(hf_in)
        return hf_out

    def navier_stokes_residual(model, xyt, nu=0.01, rho=1.0):
        xyt.requires_grad_(True)
        out = model(xyt)
        u, v, p = out[:, 0:1], out[:, 1:2], out[:, 2:3]

        # First-order gradients of axial velocities and pressure
        u_g = torch.autograd.grad(u, xyt, grad_outputs=torch.ones_like(u), create_graph=True)[0]
        v_g = torch.autograd.grad(v, xyt, grad_outputs=torch.ones_like(v), create_graph=True)[0]
        p_g = torch.autograd.grad(p, xyt, grad_outputs=torch.ones_like(p), create_graph=True)[0]

        u_x, u_y, u_t = u_g[:, 0:1], u_g[:, 1:2], u_g[:, 2:3]
        v_x, v_y, v_t = v_g[:, 0:1], v_g[:, 1:2], v_g[:, 2:3]
        p_x, p_y = p_g[:, 0:1], p_g[:, 1:2]

        # Second-order gradients of axial velocities and pressure
        u_xx = torch.autograd.grad(u_x, xyt, grad_outputs=torch.ones_like(u_x), create_graph=True)[0][:, 0:1]
        u_yy = torch.autograd.grad(u_y, xyt, grad_outputs=torch.ones_like(u_y), create_graph=True)[0][:, 1:2]
        v_xx = torch.autograd.grad(v_x, xyt, grad_outputs=torch.ones_like(v_x), create_graph=True)[0][:, 0:1]
        v_yy = torch.autograd.grad(v_y, xyt, grad_outputs=torch.ones_like(v_y), create_graph=True)[0][:, 1:2]

        # Residual calculations
        res_u = u_t + (u * u_x + v * u_y) + (1.0 / rho) * p_x - nu * (u_xx + u_yy)
        res_v = v_t + (u * u_x + v * u_y) + (1.0 / rho) * p_y - nu * (v_xx + v_yy)
        res_cont = u_x + v_y

        # mean squared error
        return torch.mean(res_u**2 + res_v**2 + res_cont**2)