import math as m

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from numpy.ma.testutils import approx
from scipy.integrate import trapezoid
from tqdm import tqdm

device = torch.device("mps")
N = 5000
T = 2.0
dt = 0.005
times = np.linspace(0, T, int(T / dt) + 1)

Nt = len(times)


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


def sample_gibbs(N, ds=0.002, burn_in=100.0):
    x = np.zeros(N)
    n_steps = int(burn_in / ds)

    for _ in tqdm(range(n_steps)):
        noise = np.random.randn(N)
        x += -4 * x * (x**2 - 1) * ds + np.sqrt(2 * ds) * noise

    return x


X0 = sample_gibbs(N)

mlp = MLP(input_dim=2, hidden_dim=64, output_dim=1, num_hidden_layers=3).to(device)
mlp.load_state_dict(
    torch.load("./model_weights.pt", weights_only=True, map_location=device)
)
mlp.eval()



@torch.no_grad()
def score(x, t):
    t = max(t, 0.005)
    x_tensor = torch.tensor(x, dtype=torch.float32, device=device).reshape(-1)
    t_tensor = torch.full_like(x_tensor, t)
    score = mlp.get_score(t_tensor,x_tensor)
    return score.cpu().numpy().reshape(-1)


def velocity(x, t):
    return -x - score(x, t)


def rk4_step(x, t, dt):

    k1 = velocity(x, t)

    k2 = velocity(x + dt / 2 * k1, t + dt / 2)

    k3 = velocity(x + dt / 2 * k2, t + dt / 2)

    k4 = velocity(x + dt * k3, t + dt)

    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


X_ode = np.zeros((Nt, N))
X_sde = np.zeros((Nt, N))

X_ode[0] = X0.copy()
X_sde[0] = X0.copy()

a = np.exp(-dt)
sigma = np.sqrt(1 - np.exp(-2 * dt))

for k in range(Nt - 1):

    t = times[k]

    X_ode[k + 1] = rk4_step(X_ode[k], t, dt)

    X_sde[k + 1] = X_sde[k] - dt * X_sde[k] + np.sqrt(2 * dt) * np.random.randn(N)

N_plot = 30

# let's do matching ones
indices = np.random.choice(N, size=N_plot, replace=False)

x_grid = np.linspace(-5, 5, 200)
bins = np.linspace(-5,5,80)

fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
axes[0].plot(x_grid, approx_pdf(x_grid, 0), label=f"Density at time t={0}")
axes[0].hist(
    X0,
    bins=bins,
    density=True,
    alpha=0.4,
    color="gray",
    label="Initial samples"
)
axes[2].plot(x_grid, approx_pdf(x_grid, T), label=f"Density at time t={T}")
axes[2].hist(
    X_ode[-1],
    bins=bins,
    density=True,
    alpha=0.4,
    color="blue",
    label="ODE samples"
)
axes[2].hist(
    X_sde[-1],
    bins=bins,
    density=True,
    alpha=0.4,
    color="orange",
    label="SDE samples"
)

for i in indices:
    axes[1].plot(times, X_ode[:, i], alpha=0.6, linewidth=0.8, color="blue")
    axes[1].plot(times, X_sde[:, i], alpha=0.6, linewidth=0.8, color="orange")

fig.tight_layout()

fig.savefig("forward_ode_sde.pdf", bbox_inches="tight")
fig.show()
