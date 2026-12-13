import numpy as np 
import matplotlib.pyplot as plt
from skt import utils 

def plot_solution(X_init, X_sol=None, ax=None):
    """Trace la fonction initiale (coeffs de initialize) et la solution si elle existe"""
    x = np.linspace(0, 1, 500)
    show = ax is None
    if show:
        fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, utils.eval_cos_series(X_init[:-1], x), "--", color="tab:gray", lw=2,
            label=rf"initialisation ($\tau$ = {X_init[-1]:.3f})")
    if X_sol is not None and np.all(np.isfinite(X_sol)):
        ax.plot(x, utils.eval_cos_series(X_sol[:-1], x), color="tab:blue", lw=2.5,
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

def plot_runs_slide(runs, path=None):
    """Trace quelques runs côte à côte en grand : v initial, v et u = tau/v, avec une seule légende pour toute la figure"""
    x = np.linspace(0, 1, 500)
    with plt.rc_context({"font.size": 17}):
        fig, axes = plt.subplots(1, len(runs), figsize=(12, 6), sharey=True, squeeze=False)
        for ax, (X_init, X_sol) in zip(axes[0], runs):
            plot_solution(X_init, X_sol, ax=ax)
            ax.plot(x, X_sol[-1] / utils.eval_cos_series(X_sol[:-1], x), color="tab:red", lw=2.5)
            ax.set_title("")
            ax.set_ylabel("")
            ax.get_legend().remove()
            ax.set_xticks([0, 0.5, 1])
        v_init, v, _, u = axes[0, 0].lines  # la 3e ligne est l'axe y = 0
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        fig.legend([v_init, v, u], [r"$v_{\mathrm{init}}$", "$v$", r"$u = \tau/v$"], loc="lower center", ncol=3, frameon=False)
        if path is not None:
            fig.savefig(path)
        plt.show()

def plot_coefficients(runs_conv):
    n = len(runs_conv)
    if n == 0:
        print("Aucune solution convergée à afficher.")
        return
    n_cols = int(np.ceil(np.sqrt(n)))
    n_rows = int(np.ceil(n / n_cols))
    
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

def variation_des_paramètres(sol, params):
    sol = np.array(sol)
    valeurs = np.array(params)
    fig, ax1 = plt.subplots(1,1 , figsize=(12, 4.5))

    noms = ["a_1", "b_1", "c_1", "a_2", "b_2", "c_2", "d_2"]
    pas = np.arange(len(sol))
    for k, nom in enumerate(noms):
        ax1.plot(pas, valeurs[:, k] - valeurs[0, k], lw=1.5, label=rf"${nom}$")
    ax1.axhline(0, color="black", lw=0.6, alpha=0.5)
    ax1.set_xlabel("Pas de continuation", fontsize=11)
    ax1.set_ylabel("Variation du paramètre depuis le départ", fontsize=11)
    ax1.set_title("Évolution des paramètres", fontsize=12)
    ax1.legend(frameon=False, fontsize=8, ncol=2, loc="best")
    
    fig.tight_layout()
    plt.show()

def d2_de(p):
    """d2 à partir soit de la valeur de d2 (continuation_d2), soit des 7 paramètres (continuation_all_params)"""
    return p[-1] if np.ndim(p) > 0 else p

def viz_solutions(sol, val_d2, n_max=5):
    """Trace quelques profils v(x) (au plus n_max) le long d'une branche. val_d2 : liste de d2 ou liste des 7 paramètres"""
    x_grid = np.linspace(0.0, 1.0, 300)
    idx_samples = np.linspace(0, len(sol) - 1, min(n_max, len(sol)), dtype=int)
    colors = plt.cm.viridis(np.linspace(0, 1, len(idx_samples)))
    fig, ax = plt.subplots(1,1 , figsize=(12, 4.5))
    d2_vals= np.array([d2_de(p) for p in val_d2])
    for idx, col in zip(idx_samples, colors):
        v_coeffs = sol[idx][:-1]
        v_x = utils.eval_cos_series(v_coeffs, x_grid)
        ax.plot(x_grid, v_x, color=col, lw=1.5, label=rf"$d_2={d2_vals[idx]:.3f}$ ($\tau={sol[idx][-1]:.2f}$)")

    ax.axhline(0, color="black", lw=0.6, alpha=0.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("$x$", fontsize=11)
    ax.set_ylabel("$v(x)$", fontsize=11)
    ax.set_title("Courbe v(x)", fontsize=12)
    ax.legend(frameon=False, fontsize=8, loc="best")
    ax.grid(True, linestyle="--", alpha=0.4)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    fig.tight_layout()
    plt.show()


def plot_bifurcation_diagram(sol_branchs, params_branchs, bifurcations=None):
    """Trace le diagramme de bifurcation : v(0) + tau en fonction de d2.
    Accepte une liste de branches (continuation_all_params) ou une seule branche (continuation_d2),
    avec pour chaque point soit la valeur de d2, soit les 7 paramètres.
    bifurcations : liste de (X_bif, d2_bif), tracés en points noirs.
    """
    if np.ndim(sol_branchs[0]) == 1: ## une seule branche : liste de solutions X
        sol_branchs, params_branchs = [sol_branchs], [params_branchs]
    fig, ax = plt.subplots(1, 1, figsize=(14, 9))

    for sol, valeurs_params in zip(sol_branchs, params_branchs):
        if len(sol) == 0:
            continue
        d2_vals = np.array([d2_de(p) for p in valeurs_params])
        normes = np.array([X[0] + 2.0 * np.sum(X[1:-1]) + X[-1] for X in sol])  ## v(0) + tau, avec v(0) = v_0 + 2 sum_{k>=1} v_k
        ax.plot(d2_vals, normes, "o-", markersize=2, lw=1.2)
    if bifurcations:
        ax.plot([d2 for _, d2 in bifurcations], [X[0] + 2.0 * np.sum(X[1:-1]) + X[-1] for X, _ in bifurcations], "o", color="black", markersize=6, zorder=3, label="bifurcations")
        ax.legend(frameon=False)
    ax.set_xlabel(r"Paramètre $d_2$", fontsize=11)
    ax.set_ylabel(r"$v(0) + \tau$", fontsize=11)
    ax.set_title("Diagramme de bifurcation ", fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.4)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    fig.tight_layout()
    plt.show()


def plot_all_bifurcation_branches(tableau_sol_d2):
  fig, ax = plt.subplots(figsize=(7, 4.5))
  for idx, (sol, d2) in enumerate(tableau_sol_d2, start=1):
    if len(sol) == 0:
      continue
    s = np.asarray(sol)
    v0 = s[:, 0] + 2.0 * np.sum(s[:, 1:-1], axis=1)
    ax.plot(np.atleast_1d(d2), v0, "o-", ms=2, lw=1, label=rf"Branche {idx}")
  ax.set(xlabel=r"$d_2$", ylabel=r"$v(0)$")
  ax.grid(True, alpha=0.3)
  ax.legend(frameon=False, fontsize=8, loc="best")
  plt.tight_layout()
  plt.show()


def plot_sol_cap(X, y, z1, z2, r_star, applicable, r=None):
    """Trace la solution approchée X = (v, tau), les bornes Y, Z1, Z2 et le résultat de la CAP.
    Si le théorème s'applique, la boule de rayon r_star autour de X est représentée :
    comme ||.||_{l1_nu} (nu >= 1) majore la norme infinie, toute fonction de la boule
    reste dans la bande v_barre(x) +- r_star (et tau dans [tau_barre - r_star, tau_barre + r_star])."""
    x = np.linspace(0, 1, 500)
    v_x = utils.eval_cos_series(X[:-1], x)
    tau = X[-1]

    fig, (ax, ax_zoom) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax.plot(x, v_x, color="tab:blue", lw=2.5, label=rf"$\bar v$ ($\bar\tau$ = {tau:.4f})")
    if applicable:
        ax.fill_between(x, v_x - r_star, v_x + r_star, color="tab:green", alpha=0.3,
                        label=rf"boule de rayon $r_*$ = {r_star:.1e}")
    ax.set_xlim(0, 1)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$v(x)$")
    ax.set_title("Solution approchée")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)

    ## zoom sur l'écart v - v_barre, la bande serait invisible à l'échelle de v
    if applicable:
        ax_zoom.fill_between(x, -r_star, r_star, color="tab:green", alpha=0.3, label=r"$\pm r_*$")
        if r is not None and np.isfinite(r):
            ax_zoom.fill_between(x, -r, r, color="tab:orange", alpha=0.6,
                                 label=rf"$\pm r_{{min}}$ = {r:.1e}")
        ax_zoom.axhline(0, color="tab:blue", lw=2, label=r"$\bar v$")
        ax_zoom.set_ylim(-1.5 * r_star, 1.5 * r_star)
        ax_zoom.set_ylabel(r"$v(x) - \bar v(x)$")
        ax_zoom.set_title("Zoom : où se trouve la vraie solution")
        ax_zoom.legend(frameon=False, loc="upper right")
    else:
        ax_zoom.text(0.5, 0.5, "Théorème non applicable", ha="center", va="center",
                     fontsize=14, color="tab:red", transform=ax_zoom.transAxes)
        ax_zoom.set_yticks([])
    ax_zoom.set_xlim(0, 1)
    ax_zoom.set_xlabel("$x$")
    ax_zoom.grid(alpha=0.3)

    verdict = "s'applique" if applicable else "ne s'applique pas"
    texte = f"Y  = {y:.3e}\nZ1 = {z1:.3e}\nZ2 = {z2:.3e}\nthéorème : {verdict}"
    ax.text(0.02, 0.02, texte, transform=ax.transAxes, family="monospace", fontsize=9,
            va="bottom", bbox=dict(facecolor="white", alpha=0.8, edgecolor="gray"))
    for a in (ax, ax_zoom):
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.tight_layout()
    plt.show()

def plot_complete_bifurcation_analysis(tableau_sol_d2, params=None):
    """Dashboard 4 panneaux avec classification des régimes Lou-Ni-Yotsutani et légende dégagée."""
    x_grid = np.linspace(0.0, 1.0, 400)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax_v0, ax_tau, ax_vmin, ax_prof = axes.flat

    ## branches triées par mode, puis v(0) minimal avant v(0) maximal, la solution constante à la fin
    branches = [(sol, d2) for sol, d2 in tableau_sol_d2 if len(sol) > 0]
    branches.sort(key=lambda b: branch_sort_key(b[0]))

    for sol, d2 in branches:
        s = np.asarray(sol)
        d2_arr = np.asarray(d2)
        branch_label = classify_branch_mode(s)
        k_mode, v0_minimal = mode_and_sens(s)
        constante = k_mode == 0

        v0_vals = s[:, 0] + 2.0 * np.sum(s[:, 1:-1], axis=1)
        tau_vals = s[:, -1]
        k = np.arange(1, s.shape[1] - 1)
        cos_matrix = np.cos(np.outer(k * np.pi, x_grid))
        v_x_all = s[:, [0]] + 2.0 * (s[:, 1:-1] @ cos_matrix)
        vmin_vals = np.min(v_x_all, axis=1)

        (line,) = ax_v0.plot(d2_arr, v0_vals, "-", lw=1.6, label=branch_label)
        color = line.get_color()
        ax_tau.plot(d2_arr, tau_vals, "-", lw=1.6, color=color)
        ax_vmin.plot(d2_arr, vmin_vals, "-", lw=1.6, color=color)

        # Sélection des points physiquement admissibles (v > 0 et tau > 0)
        pos_idx = np.where((vmin_vals > 0.0) & (tau_vals > 0.0))[0]

        if len(pos_idx) > 0 and v0_minimal and not constante:
            # Point à d2 minimal (régime de couche limite / spike)
            # Échantillonnage à 40% de l'intervalle d'existence positif de chaque mode
            d2_mid = 0.4 * np.max(d2_arr[pos_idx])
            targets = [pos_idx[np.argmin(np.abs(d2_arr[pos_idx] - d2_mid))]]
            # Pour le Mode 1, on ajoute aussi la couche limite d2 -> 0
            if "Mode 1" in branch_label:
                targets.append(pos_idx[np.argmin(d2_arr[pos_idx])])

            for k_t, t_idx in enumerate(targets):
                ls = "-" if k_t == 0 else "--"
                for ax_curr, y_arr in [
                    (ax_v0, v0_vals),
                    (ax_tau, tau_vals),
                    (ax_vmin, vmin_vals),
                ]:
                    ax_curr.plot(d2_arr[t_idx], y_arr[t_idx], "ko", ms=5)
                ax_prof.plot(
                    x_grid,
                    v_x_all[t_idx],
                    ls=ls,
                    color=color,
                    lw=1.8,
                    label=(
                        rf"{branch_label.split(',')[0]} ($d_2={format_d2(d2_arr[t_idx])}$,"
                        rf" $\tau={tau_vals[t_idx]:.3f}$)"
                    ),
                )

    if params is not None:
        fig.suptitle(
            get_lou_ni_regime_label(params), fontsize=11, fontweight="bold", y=0.99
        )

    ax_v0.axhline(0, color="black", ls=":", lw=0.8)
    ax_v0.set(
        xlabel=r"$d_2$", ylabel=r"$v(0)$", title=r"Diagramme de continuation : $v(0)$ en fonction de $d_2$"
    )
    ax_v0.legend(frameon=False, fontsize=8, loc="upper right")

    ax_tau.axhline(0, color="black", ls=":", lw=0.8)
    ax_tau.set(
        xlabel=r"$d_2$",
        ylabel=r"$\tau$",
        title=r"Évolution du couplage $\tau$ vs $d_2$",
    )

    ax_vmin.axhline(0, color="crimson", ls="--", lw=1.0, label=r"Seuil $v_{\min}=0$")
    ax_vmin.set(
        xlabel=r"$d_2$",
        ylabel=r"$\min_{x \in [0,1]} v(x)$",
        title=r"Positivité globale de $v(x)$",
    )
    ax_vmin.legend(frameon=False, fontsize=8, loc="center right")

    ax_prof.axhline(0, color="crimson", ls="--", lw=0.8)
    ax_prof.set(
        xlabel=r"$x$",
        ylabel=r"$v(x)$",
        xlim=(0, 1),
        title=r"Profils $v(x)$ : couches limites ($d_2 \to 0$) et régime intermédiaire",
    )
    ax_prof.legend(
        bbox_to_anchor=(0.5, -0.14), loc="upper center", ncol=2, frameon=False, fontsize=8
    )

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    fig.tight_layout()
    plt.show()

def get_lou_ni_regime_label(params):
    A, B, C = (
        params.a1 / params.a2,
        params.b1 / params.b2,
        params.c1 / params.c2,
    )
    d2_crit = params.a2 / (np.pi**2)

    if B < C:
        regime = f"Strong competition (B={B:.2f} < C={C:.2f})"
        if A <= B:
            cas = "A <= B"
        elif A < (B + C) / 2:
            cas = "B < A < (B+C)/2"
        elif A < (B + 3 * C) / 4:
            cas = "(B+C)/2 <= A < (B+3C)/4"
        else:
            cas = "A >= (B+3C)/4"
    elif B > C:
        regime = f"Weak competition (B={B:.2f} > C={C:.2f})"
        if A <= (B + 3 * C) / 4:
            cas = "A <= (B+3C)/4"
        elif A <= (B + C) / 2:
            cas = "(B+3C)/4 < A <= (B+C)/2"
        elif A < B:
            cas = "(B+C)/2 < A < B"
        else:
            cas = "A >= B"
    else:
        regime = f"Degenerate case (B=C={B:.2f})"
        cas = ""

    return f"{regime} | A={A:.2f} ({cas}) | a2/pi^2 = {d2_crit:.4f}"


def mode_and_sens(sol_branch, tol_const=1e-8):
    """Renvoie (k, v0_minimal) pour une branche, avec k = 0 pour la solution constante."""
    s = np.asarray(sol_branch)
    # On se place à 75% de la branche (régime lisse loin de la couche limite d2 -> 0)
    u_ref = s[int(0.75 * len(s)), :-1]
    if np.max(np.abs(u_ref[1:])) < tol_const:
        return 0, True
    x = np.linspace(0.0, 1.0, 500)
    v_x = utils.eval_cos_series(u_ref, x)
    # Nombre de fois où v(x) traverse sa moyenne v_0 = u_ref[0]
    mode_k = int(np.sum(np.diff(np.sign(v_x - u_ref[0])) != 0))
    return max(1, mode_k), bool(v_x[10] > v_x[0])

def classify_branch_mode(sol_branch):
    """Étiquette d'une branche : mode k et position du minimum (v(0) minimal ou maximal)."""
    k, v0_minimal = mode_and_sens(sol_branch)
    if k == 0:
        return "Solution constante"
    if k == 1:
        return "Mode 1, croissante" if v0_minimal else "Mode 1, décroissante"
    return f"Mode {k}, $v(0)$ minimal" if v0_minimal else f"Mode {k}, $v(0)$ maximal"

def branch_sort_key(sol_branch):
    """Ordre d'affichage : par mode, v(0) minimal avant maximal, la solution constante en dernier."""
    k, v0_minimal = mode_and_sens(sol_branch)
    return (k == 0, k, not v0_minimal)

def format_d2(d2):
    """Écrit d2 en notation scientifique quand il est petit (pour les légendes)."""
    if d2 >= 1e-3:
        return f"{d2:.4f}"
    mantisse, exposant = f"{d2:.1e}".split("e")
    return rf"{mantisse} \cdot 10^{{{int(exposant)}}}"

## plot notebook

def plot_decroissance(sols, valeurs_d2, eps=1e-15):
    """Trace |v_k| (coefficients non nuls seulement) pour quelques solutions"""
    fig, ax = plt.subplots(figsize=(7, 4))
    for X, d2 in zip(sols, valeurs_d2):
        v = np.abs(X[:-1])
        k = np.arange(len(v))
        masque = v > eps                      # on enlève les coefficients nuls (modes impairs des solutions symétriques)
        ax.semilogy(k[masque], v[masque], "o-", ms=3, lw=1,
                    label=rf"$d_2 = {d2:.4f}$, $\tau = {X[-1]:.3f}$")
    ax.set_xlabel(r"$k$")
    ax.set_ylabel(r"$|v_k|$")
    ax.set_title("Décroissance des coefficients")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.show()

    
def plot_monotone_branch_validation(tableau_sol_d2, params=None):
  """Validation dédiée à la branche monotone croissante (Mode 1, v'(0) > 0) sur le domaine physique."""
  x_grid = np.linspace(0.0, 1.0, 500)
  x_int = np.linspace(0.05, 0.95, 500)  # grille intérieure pour v'(x) > 0

  # Sélection automatique de la branche Mode 1 avec v'(0) > 0
  target_branch = None
  for sol, d2 in tableau_sol_d2:
    if len(sol) == 0:
      continue
    if classify_branch_mode(sol) == "Mode 1, croissante":
      target_branch = (np.asarray(sol), np.asarray(d2))
      break

  if target_branch is None:
    print("Branche monotone croissante (Mode 1, v'(0)>0) non trouvée.")
    return

  s, d2_arr = target_branch
  N = s.shape[1] - 1
  k = np.arange(1, N)

  # Évaluation spectrale de v(x) et de sa dérivée exacte v'(x)
  v_x_all = s[:, [0]] + 2.0 * (s[:, 1:-1] @ np.cos(np.outer(k * np.pi, x_grid)))
  dv_x_int = -2.0 * np.pi * ((s[:, 1:-1] * k) @ np.sin(np.outer(k * np.pi, x_int)))

  vmin_vals = np.min(v_x_all, axis=1)
  tau_vals = s[:, -1]

  # Restriction au domaine physique (v > 0 et tau > 0)
  mask = (vmin_vals > 0.0) & (tau_vals > 0.0)
  s_phys, d2_phys = s[mask], d2_arr[mask]
  v_x_phys = v_x_all[mask]
  v0_phys = v_x_phys[:, 0]
  v1_phys = v_x_phys[:, -1]
  tau_phys = tau_vals[mask]
  dv_min_phys = np.min(dv_x_int[mask], axis=1)

  d2_crit = (params.a2 / (np.pi**2)) if params is not None else (1.0 / (np.pi**2))

  fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
  ax_v, ax_tau, ax_dv, ax_prof = axes.flat

  # 1. Valeurs aux bords v(0) et v(1) vs d2
  ax_v.plot(d2_phys, v0_phys, "-", color="crimson", lw=1.8, label=r"$v(0)$")
  ax_v.plot(d2_phys, v1_phys, "--", color="darkred", lw=1.8, label=r"$v(1)$")
  ax_v.axvline(d2_crit, color="gray", ls=":", lw=1.0, label=r"$d_2^* = a_2/\pi^2$")
  ax_v.set(xlabel=r"$d_2$", ylabel=r"$v(0),\, v(1)$", title=r"Valeurs aux bords $v(0)$ et $v(1)$")
  ax_v.legend(frameon=False, fontsize=9)

  # 2. Couplage tau vs d2
  ax_tau.plot(d2_phys, tau_phys, "-", color="crimson", lw=1.8)
  ax_tau.axvline(d2_crit, color="gray", ls=":", lw=1.0, label=r"$d_2^* = a_2/\pi^2$")
  ax_tau.set(xlabel=r"$d_2$", ylabel=r"$\tau$", title=r"Évolution du couplage $\tau(d_2)$")
  ax_tau.legend(frameon=False, fontsize=9)

  # 3. Stricte monotonicité : min v'(x) sur ]0, 1[
  ax_dv.plot(d2_phys, dv_min_phys, "-", color="navy", lw=1.8)
  ax_dv.axvline(d2_crit, color="gray", ls=":", lw=1.0)
  ax_dv.set(xlabel=r"$d_2$", ylabel=r"$\min_{x \in ]0,1[} v'(x)$", title=r"Stricte croissance de $v(x)$ sur $]0,1[$")
  ax_dv.set_ylim(-1e-4, None)
  ax_dv.legend(frameon=False, fontsize=9)

  # 4. Évolution des profils spatiaux v(x) pour 4 régimes de d2
  fractions = [0.0, 0.15, 0.50, 0.999]
  d2_targets = [np.min(d2_phys) + f * (np.max(d2_phys) - np.min(d2_phys)) for f in fractions]
  colors = plt.cm.plasma(np.linspace(0.1, 0.85, len(d2_targets)))

  for d2_t, col in zip(d2_targets, colors):
    idx = np.argmin(np.abs(d2_phys - d2_t))
    ax_prof.plot(
        x_grid,
        v_x_phys[idx],
        "-",
        color=col,
        lw=1.8,
        label=rf"$d_2 = {d2_phys[idx]:.4f}$ ($\tau = {tau_phys[idx]:.3f}$)",
    )

  ax_prof.set(xlabel=r"$x$", ylabel=r"$v(x)$", xlim=(0, 1), title=r"Déformation du profil $v(x)$ avec $d_2$")
  ax_prof.legend(frameon=False, fontsize=8.5, loc="best")

  if params is not None:
    fig.suptitle(get_lou_ni_regime_label(params), fontsize=11, fontweight="bold", y=0.99)

  for ax in axes.flat:
    ax.grid(True, alpha=0.3)
    for side in ("top", "right"):
      ax.spines[side].set_visible(False)

  fig.tight_layout(rect=[0.02, 0.0, 1.0, 0.96])
  plt.show()


def plot_mode2_translation(X_1, X_5, p):
  """Figure 4.2 : les deux solutions de mode 2 (X_1 : minimum aux bords, X_5 : maximum aux bords)
  et, pour X_5, le vecteur singulier du bloc impair de DH associé à la plus petite valeur
  singulière, comparé à la dérivée v_barre' (translation presque admissible du creux intérieur)."""
  from skt.cap import H_DH  

  x = np.linspace(0, 1, 500)
  fig, (ax, ax_h) = plt.subplots(1, 2, figsize=(12, 4.5))

  for X, nom, couleur in ((X_1, "Solution 1", "tab:blue"), (X_5, "Solution 5", "tab:orange")):
    ax.plot(x, utils.eval_cos_series(X[:-1], x), color=couleur, lw=2.5,
            label=rf"{nom} ($\bar v(0)$ = {utils.eval_cos_series(X[:-1], np.array([0.0]))[0]:.3f})")
  ax.set_title(rf"Les deux solutions de mode 2 ($\bar\tau$ = {X_1[-1]:.4f})")
  ax.set_ylabel(r"$\bar v(x)$")
  ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)

  ## bloc impair de DH pour la solution 5 et vecteur singulier associé à sigma_min
  v = np.asarray(X_5[:-1]); N = len(v)
  DH = H_DH(np.asarray(X_5), p)[1]
  impairs = np.arange(1, N, 2)
  _, S, Vt = np.linalg.svd(DH[np.ix_(impairs, impairs)])
  h = np.zeros(N); h[impairs] = Vt[-1]
  h_x = utils.eval_cos_series(h, x)
  k = np.arange(N)
  vp_x = -2.0 * np.sin(np.outer(x, k) * np.pi) @ (k * np.pi * v)   ## v_barre'
  h_x *= np.sign(np.dot(h_x, vp_x)) / np.max(np.abs(h_x))
  vp_x /= np.max(np.abs(vp_x))
  ax_h.plot(x, vp_x, color="tab:orange", lw=2.5, label=r"$\bar v'$ (normalisée)")
  ax_h.plot(x, h_x, color="black", lw=1.8, ls="--",
            label=rf"vecteur singulier ($\sigma_{{min}}$ = {S[-1]:.1e})")
  ax_h.set_title("Solution 5 : direction presque dans le noyau de $DH$")
  ax_h.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)

  for a in (ax, ax_h):
    a.set_xlim(0, 1)
    a.set_xlabel("$x$")
    a.grid(alpha=0.3)
    for side in ("top", "right"):
      a.spines[side].set_visible(False)
  fig.tight_layout()
  return fig
