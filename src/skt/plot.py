import numpy as np 
import matplotlib.pyplot as plt


def eval_cos_series(coefs, x):
    """v(x) = c_0 + 2 * sum_{k>=1} c_k cos(k pi x)"""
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
    cols = int(np.ceil(np.sqrt(n_runs)))
    if cols !=0:
        rows = int(np.ceil(n_runs / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)
        for i, ax in enumerate(axes.flat):
            if i < n_runs:
                plot_solution(*runs[i], ax=ax)
                ax.set_title(f"run {i} : " + ("convergé" if runs[i][1] is not None else "échec"))
                ax.legend(frameon=False, fontsize=7)
            else:
                ax.axis("off")
        fig.tight_layout()
        plt.show()
    else: print("Pas de convergence")

def plot_coefficients(runs_conv):
    n = len(runs_conv)
    n_cols = int(np.ceil(np.sqrt(n)))
    n_rows = int(np.ceil(n / n_cols))
    if n == 0:
        print("Aucune solution convergée à afficher.")
        return
    eps=1e-14 # sécurité pour pas prendre log de 0

    fig, axes = plt.subplots(
      n_rows,
      n_cols,
      figsize=(3.5 * n_cols, 2.5 * n_rows),
      sharex=True,
      sharey=True,
      squeeze=False,
  )
    axes_flat = axes.flatten()
    for i in range(n):
        X_init, u = runs_conv[i]
        coeffs = u[:-1]
        N=len(coeffs)
        k=np.arange(N)
        abs_coeffs=np.abs(coeffs)
        abs_coeffs=np.maximum(abs_coeffs, eps)
        ax = axes_flat[i]
        ax.semilogy(k, abs_coeffs, marker='o', markersize=3, linewidth=1.2, alpha=0.7,label=f'Sol {i + 1}' if n <= 10 else None,)
        ax.set_title(rf'Sol {i + 1} ($\tau={u[-1]:.3f}$, $\hat{{v}}_1={coeffs[1]:+.2e}$)',
        fontsize=9,)
        ax.grid(True, which='both', linestyle='--', alpha=0.4)

    
    for j in range(n, len(axes_flat)):
        fig.delaxes(axes_flat[j])

    for r in range(n_rows):
        axes[r, 0].set_ylabel(r'$|\hat{v}_k|$', fontsize=10)
    for c in range(n_cols):
        axes[-1, c].set_xlabel(r'Mode $k$', fontsize=10)

    fig.suptitle(r'Décroissance spectrale des solutions ($v \in \ell^1_\nu$)', y=1.0)

    plt.tight_layout()
    plt.show()


def plot_bifurcation_diagram(sol, valeurs_d_2):
    """Trace le diagramme de bifurcation 
    """
    if len(sol) == 0:
        print("Aucune solution le long de la branche à tracer.")
        return

    sol = np.array(sol)
    d2_vals = np.array(valeurs_d_2)
    amplitudes = np.array([np.linalg.norm(u[1:-1]) for u in sol])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(d2_vals, amplitudes, "o-", color="navy", markersize=3, lw=1.2)
    ax1.set_xlabel(r"Paramètre $d_2$", fontsize=11)
    ax1.set_ylabel(
        r"Amplitude $\|\hat{\mathbf{v}}_{\perp}\|_{2}$", fontsize=11
    )
    ax1.set_title("Diagramme de bifurcation ", fontsize=12)
    ax1.grid(True, linestyle="--", alpha=0.4)
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)

    x_grid = np.linspace(0.0, 1.0, 300)
    idx_samples = np.linspace(0, len(sol) - 1, min(5, len(sol)), dtype=int)
    colors = plt.cm.viridis(np.linspace(0, 1, len(idx_samples)))

    for idx, col in zip(idx_samples, colors):
        v_coeffs = sol[idx][:-1]
        v_x = eval_cos_series(v_coeffs, x_grid)
        ax2.plot(
            x_grid,
            v_x,
            color=col,
            lw=1.5,
            label=rf"$d_2={d2_vals[idx]:.3f}$ ($\tau={sol[idx][-1]:.2f}$)",
        )

    ax2.axhline(0, color="black", lw=0.6, alpha=0.5)
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("$x$", fontsize=11)
    ax2.set_ylabel("$v(x)$", fontsize=11)
    ax2.set_title("Courbe v(x)", fontsize=12)
    ax2.legend(frameon=False, fontsize=8, loc="best")
    ax2.grid(True, linestyle="--", alpha=0.4)
    for side in ("top", "right"):
        ax2.spines[side].set_visible(False)

    fig.tight_layout()
    plt.show()

    fig.tight_layout()
    plt.show()
