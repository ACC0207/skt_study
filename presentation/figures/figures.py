"""Figures des parties 2 et 3 de la présentation, avec les mêmes réglages que le rapport.
À lancer depuis skt_study : PYTHONPATH=src python3 presentation/figures/figures.py"""
import numpy as np, matplotlib.pyplot as plt
from multiprocessing import Pool
from skt import continuation_d2, continuation_all_params, newton, plot, utils

OUT = "presentation/figures/"
sols, params = utils.load_solutions("data/solutions.json")
## solutions de départ du rapport (d2 = 0,005, N = 80) : (mode, v(0) minimal) -> solution
DEPART = {plot.mode_and_sens([X] * 4): (X, p) for X, p in zip(sols, params) if abs(p[6] - 0.005) < 1e-9}
SIX = [(2, True), (1, False), (4, True), (1, True), (2, False), (3, True)]  ## ordre de la partie IV.4 du rapport
EPS = 1e-10

COUL = {1: "tab:blue", 2: "tab:orange", 3: "tab:green", 4: "tab:red"}
SEUIL = 1 / np.pi**2
x = np.linspace(0, 1, 500)


def profil(X):
    return utils.eval_cos_series(X[:-1], x)


def v0(X):
    return X[0] + 2 * np.sum(X[1:-1])


def passer_a_N(X, N):
    """Recalcule une solution de départ (d2 = 0,005) avec N modes"""
    v = np.zeros(N)
    n = min(N, len(X) - 1)
    v[:n] = X[:n]
    def H_DH(Y):
        H, DH = continuation_d2.D_H_d2_dynamique(Y, 0.005)
        return H, DH[:, :-1]
    return newton.newton(H_DH, np.append(v, X[-1]), 1e-9, newton.norme_l1_nu_d2_fixe)


def calcul(tache):
    nom, cle, N, delta_s = tache
    if nom == "tous":  ## continuation sur les 7 paramètres, direction i = 6 (figure 3.10) ; cle = numéro dans solutions.json
        X, p = sols[cle], params[cle]
        s_m, p_m, f_m = continuation_all_params.methode_avec_continuation(X, p, 50, EPS, 0.02, delta_s, sens=-1)
        s_p, p_p, f_p = continuation_all_params.methode_avec_continuation(X, p, 50, EPS, 0.02, delta_s, sens=1)
        return tache, s_m[::-1] + [X] + s_p, np.array([q[6] for q in p_m[::-1] + [p] + p_p]), f_m + f_p
    X, p = DEPART[cle]
    if N != 80:
        X = passer_a_N(X, N)
    bif = []
    s_m, d_m, _ = continuation_d2.continuer_demi_branche(X, 0.005, -1, 1000, EPS, delta_s, bif)
    s_p, d_p, _ = continuation_d2.continuer_demi_branche(X, 0.005, 1, 1000, EPS, delta_s, bif)
    s, d = s_m[::-1] + [X] + s_p, np.array(d_m[::-1] + [0.005] + d_p)
    garde = np.array([Y[-1] > 0 for Y in s])  ## domaine physique : tau > 0
    return tache, [Y for Y, g in zip(s, garde) if g], d[garde], bif


def net(ax):
    ax.grid(alpha=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def figure(nb=1, **kw):
    fig, ax = plt.subplots(1, nb, figsize=(12, 6.2), **kw)
    for a in np.atleast_1d(ax):
        net(a)
    return fig, ax


def enregistrer(fig, nom, handles=None, ncol=4):
    if handles:
        lignes = -(-len(handles) // ncol)
        fig.tight_layout(rect=(0, 0.075 * lignes, 1, 1))
        fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=False, fontsize=17, columnspacing=1.4)
    else:
        fig.tight_layout()
    fig.savefig(OUT + nom)
    plt.close(fig)


def nombre(d):
    """d2 au format français, avec puissance de 10 si besoin"""
    if d < 1e-3:
        m, e = f"{d:.1e}".split("e")
        return m.replace(".", "{,}") + rf" \cdot 10^{{{int(e)}}}"
    return f"{d:.4f}".replace(".", "{,}")


def fig_solution_croissante(R):  ## figure 3.4
    s, d = R[("d2", (1, True), 80, 0.015)][:2]
    fig, ax = figure()
    cibles = [d.min() + f * (d.max() - d.min()) for f in (0.0, 0.15, 0.50, 0.999)]
    for t, c in zip(cibles, plt.cm.plasma(np.linspace(0.1, 0.85, 4))):
        i = np.argmin(abs(d - t))
        tau = f"{s[i][-1]:.3f}".replace(".", "{,}")
        print("3.4", d[i], s[i][-1])
        ax.plot(x, profil(s[i]), color=c, label=rf"$d_2 = {nombre(d[i])}$  ($\tau = {tau}$)")
    ax.set(xlabel="$x$", ylabel="$v(x)$", xlim=(0, 1))
    enregistrer(fig, "solution_croissante.pdf", ax.lines, ncol=2)


def points_modes(R):
    """Point de chaque mode à 40 % de son intervalle d'existence (même choix que le rapport)"""
    P = {}
    for k in COUL:
        s, d = R[("d2", (k, True), 80, 0.0015)][:2]
        i = np.argmin(abs(d - 0.4 * d.max()))
        P[k] = (s[i], d[i])
    return P


def fig_modes(R):  ## figure 3.8
    fig, ax = figure()
    for k, (X, d) in points_modes(R).items():
        print("3.8", k, d, X[-1])
        ax.plot(x, profil(X), color=COUL[k], label=f"mode {k} ($d_2 = {nombre(d)}$)")
    ax.set(xlabel="$x$", ylabel="$v(x)$", xlim=(0, 1), ylim=(0, 0.6))
    enregistrer(fig, "modes.pdf", ax.lines, ncol=2)


def fig_diag_v0(R):  ## figure 3.5
    fig, ax = figure()
    for k in COUL:
        for mini in (True, False):
            s, d = R[("d2", (k, mini), 80, 0.0015)][:2]
            ax.plot(d, [v0(X) for X in s], color=COUL[k], ls="-" if mini else "--", label=f"mode {k}" if mini else None)
    ax.plot([0, SEUIL], [0.6, 0.6], color="gray", ls=":", label="constante")
    H = [l for l in ax.lines if not l.get_label().startswith("_")]
    ax.set(xlabel="$d_2$", ylabel="$v(0)$", ylim=(0, None))
    enregistrer(fig, "diag_v0.pdf", H, ncol=5)


def fig_diag_tau(R):  ## figure 3.6
    fig, ax = figure()
    for k in COUL:
        for mini in (True, False):
            s, d = R[("d2", (k, mini), 80, 0.0015)][:2]
            ax.plot(d, [X[-1] for X in s], color=COUL[k], label=f"mode {k}" if mini else None)
    ax.plot([0, SEUIL], [0.24, 0.24], color="gray", ls=":", label="constante")
    H = [l for l in ax.lines if not l.get_label().startswith("_")]
    ax.set(xlabel="$d_2$", ylabel=r"$\tau$", ylim=(0, None))
    enregistrer(fig, "diag_tau.pdf", H, ncol=5)


def fig_diag_v0_tau(R):  ## figure 3.9, diagramme complet, avec en plus la 2e solution des modes 3 et 4
    fig, ax = figure()
    for k, mini in sorted(DEPART, key=lambda c: (c[0], not c[1])):
        s, d, bif = R[("d2", (k, mini), 300, 0.0015)]
        print("3.9 N = 300", k, mini, d.min(), [b[1] for b in bif])
        ax.plot(d, [v0(X) + X[-1] for X in s], color=COUL[k], ls="-" if mini else "--", label=f"mode {k}" if mini else None)
    H = [l for l in ax.lines if not l.get_label().startswith("_")]
    ax.set(xlabel="$d_2$", ylabel=r"$v(0) + \tau$", ylim=(0, None))
    ## cadre de la zone agrandie dans influence_N.pdf (d2 entre 1e-4 et 5e-4), élargi pour rester visible
    ax.add_patch(plt.Rectangle((-0.0009, 0.185), 0.0024, 0.09, fill=False, ec="black", lw=2, zorder=5))
    ax.annotate(r"zoom : $10^{-4} \leq d_2 \leq 5 \cdot 10^{-4}$", xy=(0.0016, 0.25), xytext=(0.029, 0.33), fontsize=19,
                va="center", zorder=5, arrowprops=dict(arrowstyle="-|>", color="black", lw=1.8))
    enregistrer(fig, "diag_v0_tau.pdf", H, ncol=4)


def fig_influence_N(R):  ## figure 3.9, zoom 2
    fig, axes = figure(3, sharey=True)
    for ax, N in zip(axes, (50, 100, 300)):
        for k in (2, 3, 4):
            s, d, bif = R[("d2", (k, True), N, 0.0015)]
            ax.plot(d * 1e4, [v0(X) + X[-1] for X in s], color=COUL[k], label=f"mode {k}")
            for X, d_bif in bif:
                print("3.9 bifurcation", N, k, d_bif)
                point, = ax.plot(d_bif * 1e4, v0(X) + X[-1], "ko", ms=10, zorder=4, label="bifurcation détectée")
        ax.set(xlim=(1, 5), ylim=(0.2, 0.26), xlabel=r"$d_2 \times 10^4$", title=f"$N = {N}$")
    axes[0].set_ylabel(r"$v(0) + \tau$")
    H = [l for l in axes[0].lines if l.get_label().startswith("mode")] + [point]
    enregistrer(fig, "influence_N.pdf", H, ncol=4)


def fig_diag_tous(R):  ## même continuation que la figure 3.10, à partir des 10 solutions de solutions.json
    fig, ax = figure()
    H = {}
    for i, X in enumerate(sols):
        s, d, filles = R[("tous", i, 80, 0.01)]
        k, mini = plot.mode_and_sens([X] * 4)
        print("tous", i, k, mini, len(s), d.min(), d.max(), "branches filles", len(filles))
        loin = params[i][6] > 0.01  ## mode 1 parti de d2 = 0,05 au lieu de 0,005
        nom = f"mode {k}" + (" (départ $d_2 = 0{,}05$)" if loin else "")
        H[(k, loin)], = ax.plot(d, [Y[0] for Y in s], "o-", color="skyblue" if loin else COUL[k], ms=4, lw=1.5, label=nom)
    ax.set(xlabel="$d_2$", ylabel=r"$v_0 = \int_0^1 v$", ylim=(0, None))
    enregistrer(fig, "diag_tous_parametres.pdf", [H[c] for c in sorted(H, key=lambda c: (c[1], c[0]))], ncol=5)


def fig_continuation():
    """Exemple des notes de Maxime Breden : H(X, lambda) = X^2 + lambda^2 - 1"""
    fig, (a, b) = figure(2, sharey=True)
    t = np.linspace(0, 2 * np.pi, 400)
    for ax in (a, b):
        ax.plot(np.cos(t), np.sin(t), color="lightgray", lw=3, zorder=1)
        ax.set(xlabel=r"$\lambda$", xlim=(-0.25, 1.6), ylim=(-1.25, 0.8), aspect="equal", xticks=[0, 0.5, 1], yticks=[-1, 0])
    ## à lambda fixé
    L = np.arange(0, 1, 0.28)
    Y = -np.sqrt(1 - L**2)
    a.plot(L, Y, "o", color="tab:blue", ms=11, zorder=4)
    for l0, y0, l1, y1 in zip(L, Y, L[1:], Y[1:]):
        a.plot([l0, l1, l1], [y0, y0, y1], color="tab:blue", lw=1.8)
    a.annotate("", (L[-1] + 0.28, Y[-1]), (L[-1], Y[-1]), arrowprops=dict(arrowstyle="-|>", color="tab:red", lw=2.5))
    a.axvline(L[-1] + 0.28, color="tab:red", ls="--", lw=2)
    a.text(L[-1] + 0.31, 0.1, "pas de\nsolution", color="tab:red", va="center", fontsize=19)
    a.set_ylabel("$X$", rotation=0)
    a.set_title(r"À $\lambda$ fixé")
    ## pseudo-longueur d'arc
    W = np.array([0.0, -1.0])
    ds = 0.55
    for k in range(4):
        T = np.array([-W[1], W[0]])  ## tangente unitaire au cercle
        P = W + ds * T
        W1 = P.copy()
        for _ in range(20):  ## Newton sur le système étendu
            W1 -= np.linalg.solve(np.array([T, 2 * W1]), [T @ (W1 - P), W1 @ W1 - 1])
        b.annotate("", P, W, arrowprops=dict(arrowstyle="-|>", color="tab:orange", lw=2.5, shrinkA=0, shrinkB=0))
        b.plot(*zip(P, W1), color="tab:green", ls="--", lw=2.5)
        b.plot(*W, "o", color="tab:blue", ms=11, zorder=4)
        if k == 1:
            b.text(*(W + [-0.06, 0.1]), "$W_k$", ha="center", fontsize=21)
            b.text(*(P + [0.05, -0.08]), r"$W_{\mathrm{pred}}$", fontsize=21)
            b.text(*(W1 + [-0.08, 0.02]), "$W_{k+1}$", ha="right", fontsize=21)
        W = W1
    b.plot(*W, "o", color="tab:blue", ms=11, zorder=4)
    b.set_title("Pseudo-longueur d'arc")
    enregistrer(fig, "continuation.pdf")


def fig_solutions_validees():  ## figure 4.1
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharex=True, sharey=True)
    for n, (ax, cle) in enumerate(zip(axes.flat, SIX), 1):
        ax.plot(x, profil(DEPART[cle][0]), color="tab:blue", lw=3)
        ax.axhline(0, color="black", lw=0.8)
        ax.set(xlim=(0, 1), xticks=[0, 0.5, 1])
        ax.set_title(f"{n} (mode {cle[0]})", fontsize=17)
        net(ax)
    for ax in axes[1]:
        ax.set_xlabel("$x$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\overline{v}(x)$")
    enregistrer(fig, "solutions_validees.pdf")


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 18, "lines.linewidth": 3})
    taches = [("d2", cle, 300, 0.0015) for cle in DEPART]
    taches += [("d2", (k, True), N, 0.0015) for N in (50, 100) for k in (2, 3, 4)]
    taches += [("d2", cle, 80, 0.0015) for cle in DEPART]
    taches += [("d2", (1, True), 80, 0.015)]
    taches += [("tous", i, 80, 0.01) for i in range(len(sols))]
    with Pool() as pool:
        R = {t: r for t, *r in pool.imap_unordered(calcul, taches)}
    for f in (fig_solution_croissante, fig_modes, fig_diag_v0, fig_diag_tau, fig_diag_v0_tau, fig_influence_N, fig_diag_tous):
        f(R)
    fig_continuation()
    fig_solutions_validees()
