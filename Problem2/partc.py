import math as m
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


def sample_gibbs(N, ds=0.002, burn_in=100.0):
    x = np.zeros(N)
    n_steps = int(burn_in / ds)

    for _ in tqdm(range(n_steps)):
        noise = np.random.randn(N)
        x += -4 * x * (x**2 - 1) * ds + np.sqrt(2 * ds) * noise

    return x


def Z_integrand(x):
    return m.e ** (-((x**2 - 1) ** 2))


def gaussian_pdf(x):
    return 1 / (m.sqrt(2 * m.pi)) * m.e ** (-(x**2) / 2)


def composite_trapezoidal_rule(integrand_function, grid):

    f_grid = integrand_function(grid)

    f_grid[..., 1:-1] *= 2
    width = grid[-1] - grid[0]
    n = len(grid)

    return width / (2 * (n - 1)) * np.sum(f_grid, axis=-1)


Z_approx = composite_trapezoidal_rule(Z_integrand, np.linspace(-10, 10, 100_000))


def approx_pdf(x, t):

    x = np.asarray(x)

    if t == 0:
        return Z_integrand(x) / Z_approx

    x = x[..., None]

    first_term = m.e**t / (Z_approx * m.sqrt(2 * m.pi * (1 - m.e ** (-2 * t))))

    def integrand(y):
        return m.e ** (-((m.e ** (2 * t) * y**2 - 1) ** 2)) * m.e ** (
            -((x - y) ** 2) / (2 * (1 - m.e ** (-2 * t)))
        )

    integral_term = composite_trapezoidal_rule(integrand, np.linspace(-10, 10, 100_000))

    return first_term * integral_term


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_hidden_layers):
        super().__init__()

        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(input_dim, hidden_dim))
        self.layers.append(nn.Tanh())

        for _ in range(num_hidden_layers):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
            self.layers.append(nn.Tanh())

        self.layers.append(nn.Linear(hidden_dim, output_dim))

    def get_score(self, t,x):
        x = self.forward(t,x)
        var = 1-torch.exp(-2*t)
        return -x / var

    def forward(self, t,x):
        x = torch.stack((t,x),dim=1)

        for layer in self.layers:
            x = layer(x)

        return x.squeeze(-1)


def get_score_target(x, t, h=1e-4):
    return (np.log(approx_pdf(x + h, t)) - np.log(approx_pdf(x - h, t))) / (2 * h)


training_x_interval = [-5, 5]
training_t_interval = [0, 1]
training_iters = 100_000
batch_size = 256
lr = 1e-3

mlp = MLP(input_dim=2, hidden_dim=64, output_dim=1, num_hidden_layers=3)

# generate training data

T = 2.0

X0 = torch.from_numpy(sample_gibbs(10_000)).float()

device = torch.device("mps")

mlp = mlp.to(device)
X0 = X0.to(device)

optim = torch.optim.Adam(params=mlp.parameters(), lr=lr)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optim, T_max=training_iters, eta_min=1e-5
)

losses = []
iters = []

for iter in range(training_iters):

    optim.zero_grad()

    # sample training points
    indices = torch.randint(len(X0), (batch_size,))
    X0_batch = X0[indices]

    # sample training times uniformly
    t_batch = torch.rand((batch_size,),device=device) * 2

    #sample noise
    xi = torch.randn((batch_size,),device=device)
    noise = xi * torch.sqrt(1 - torch.exp(-2 * t_batch))

    Xt = torch.exp(-t_batch) * X0_batch + noise


    noise_pred = mlp(t_batch, Xt)

    loss = ((noise_pred - noise) ** 2).mean()

    loss.backward()
    optim.step()
    scheduler.step()

    losses.append(loss.item())
    iters.append(iter)

    if iter % 100 == 0:
        print(f"iter: {iter}, loss: {loss}")

torch.save(mlp.state_dict(), "model_weights.pt")

# smooth losses
window = 100
smoothed_losses = np.convolve(losses, np.ones(window) / window, mode="valid")

plt.figure()
plt.plot(iters[window - 1 :], np.log(smoothed_losses))
plt.title("Training loss over time")
plt.xlabel("Iteration")
plt.ylabel("Loss (log scale)")
plt.savefig("losses.pdf")


mlp.eval()

x_grid = np.linspace(-5,5,100)

for t in [0.001, 0.1, 0.5, 1, T]:

    true_score = get_score_target(x_grid, t)

    inputs = torch.tensor(
        np.stack([np.full_like(x_grid,t), x_grid], axis=1), dtype=torch.float32, device=device
    )

    with torch.no_grad():
        pred_score = mlp.get_score(inputs[:,0], inputs[:,1]).cpu().numpy().flatten()

    plt.figure()
    plt.plot(x_grid, true_score, label="True score")
    plt.plot(x_grid, pred_score, "--", label="MLP score")
    plt.title(f"Score function at t = {t}")
    plt.xlabel("x")
    plt.ylabel("Score")
    plt.legend()
    plt.savefig(f"./partc/nn_score_vs_true_score_t_{t}.pdf")

    error = pred_score - true_score

    rmse = np.sqrt(np.mean(error**2))

    weighted_rmse = np.sqrt(np.trapezoid(error**2 * approx_pdf(x_grid, t), x_grid))

    max_error = np.max(np.abs(error))

    print(f"t = {t}")
    print(f"RMSE: {rmse:.6f}")
    print(f"Weighted RMSE: {weighted_rmse:.6f}")
    print(f"Max error: {max_error:.6f}")
