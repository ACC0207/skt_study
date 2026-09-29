import numpy as np 
import matplotlib.pyplot as plt


def eval_cos_series(coefs, x):
    """v(x) = c_0 + 2 * sum_{k>=1} c_k cos(k pi x), convention de mul_operator"""
    v = coefs[0] * np.ones_like(x)
    for k in range(1, len(coefs)):
        v += 2 * coefs[k] * np.cos(k * np.pi * x)
    return v

def plot_solution(X_init, X_sol=None, ax=None):
    """Trace la fonction initiale (coeffs de initialize) et la solution si elle existe"""
    x = np.linspace(0, 1, 500)
    show = ax is None
    if show:
        fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, eval_cos_series(X_init[:-1], x), "--", color="tab:gray", lw=2,
            label=rf"initialisation ($\tau$ = {X_init[-1]:.3f})")
    if X_sol is not None and np.all(np.isfinite(X_sol)):
        ax.plot(x, eval_cos_series(X_sol[:-1], x), color="tab:blue", lw=2.5,
                label=rf"solution Newton ($\tau$ = {X_sol[-1]:.3f})")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$v(x)$")
    ax.set_title("Profil $v$ sur $(0,1)$")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if show:
        fig.tight_layout()
        plt.show()


def plot_runs(runs):
    """Trace toutes les runs du multi-start sur une seule figure"""
    n_runs = len(runs)
    n_conv = sum(u is not None for _, u in runs)
    cols = int(np.ceil(np.sqrt(n_runs)))
    rows = int(np.ceil(n_runs / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)
    for i, ax in enumerate(axes.flat):
        if i < n_runs:
            plot_solution(*runs[i], ax=ax)
            ax.set_title(f"run {i} : " + ("convergé" if runs[i][1] is not None else "échec"))
            ax.legend(frameon=False, fontsize=7)
        else:
            ax.axis("off")
    fig.suptitle(f"Multi-start : {n_conv}/{n_runs} convergences")
    fig.tight_layout()
    plt.show()
