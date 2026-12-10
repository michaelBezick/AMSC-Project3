import math as m
import matplotlib.pyplot as plt

import numpy as np


def Z_integrand(x):
    return m.e ** (-((x**2 - 1) ** 2))

def gaussian_pdf(x):
    return 1 / (m.sqrt(2 * m.pi)) * m.e ** (- x ** 2 / 2)


def composite_trapezoidal_rule(integrand_function, grid):

    f_grid = integrand_function(grid)

    f_grid[..., 1:-1] *= 2
    width = grid[-1] - grid[0]
    n = len(grid)

    return width / (2 * (n-1)) * np.sum(f_grid, axis=-1)


Z_approx = composite_trapezoidal_rule(Z_integrand, np.linspace(-10, 10, 100_000))


def approx_pdf(x, t):

    x = np.asarray(x)
    
    if t == 0:
        return Z_integrand(x) / Z_approx

    x = x[..., None]

    first_term = m.e**t / (Z_approx * m.sqrt(2 * m.pi * (1 - m.e ** (-2 * t))))

    def integrand(y):
        return m.e ** (-(m.e ** (2 * t) * y ** 2 - 1) ** 2) * m.e ** (- (x-y) ** 2 / (2 * (1-m.e ** (-2 * t))))

    integral_term = composite_trapezoidal_rule(integrand, np.linspace(-10, 10, 100_000))

    return first_term * integral_term


plotting_grid = np.linspace(-3,3,100)
t_vals_coarse = [0, 0.1, 0.2,0.3]
t_vals_fine = [0.4, 0.8, 1, 2]

plt.figure()
plt.plot(plotting_grid, gaussian_pdf(plotting_grid), label=r"$N(0,1)$")
for t in t_vals_coarse:
    plt.plot(plotting_grid, approx_pdf(plotting_grid, t), label=f"t: {t}")

plt.legend()
plt.tight_layout()
plt.savefig("approx_vs_gaussian_coarse.pdf")

plt.figure()
plt.plot(plotting_grid, gaussian_pdf(plotting_grid), label=r"$N(0,1)$")
for t in t_vals_fine:
    plt.plot(plotting_grid, approx_pdf(plotting_grid, t), label=f"t: {t}")

plt.legend()
plt.tight_layout()
plt.savefig("approx_vs_gaussian_fine.pdf")
