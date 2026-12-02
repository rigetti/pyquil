"""Generate the plotted figures for docs/source/virtual_z.rst.

Run from the repository root::

    poetry run python docs/figures/virtual_z.py

The illustrative figures are Excalidraw scenes in this directory, rendered with::

    excal render docs/figures/<name>.excalidraw --outDir docs/source/images --png

Everything here is a small numpy calculation; no QPU or QVM is needed.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm

from pyquil.simulation.matrices import CZ, RX, RZ, X, Y, Z
from pyquil.simulation.matrices import I as I2

OUT = Path(__file__).parent.parent / "source" / "images"

# Rigetti palette. The blue/red pair passes the colour-vision checks of the dataviz validator; the grid is a tint of
# the grey.
BLUE, RED = "#3c47d9", "#ef476f"
INK, MUTED, GRID = "#0d0d36", "#8a8b92", "#e4e4e7"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "legend.frameon": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
    }
)


# --- Figure: detuned-frame Ramsey fringes -------------------------------------------------------------------------


def ramsey_p1(theta: np.ndarray, delta: float, T: float, sigma: int) -> np.ndarray:
    """P(1) after RX(pi/2), a wait T on a frame detuned by delta, a compiled RZ(theta), RX(pi/2).

    ``sigma = +1``: the compiled RZ(theta) acts as exp(-i theta Z/2). ``sigma = -1``: it acts as exp(+i theta Z/2).
    """
    zero = np.array([1, 0], dtype=complex)
    out = []
    for th in np.atleast_1d(theta):
        u = RX(np.pi / 2) @ RZ(sigma * th) @ RZ(2 * np.pi * delta * T) @ RX(np.pi / 2)
        out.append(abs((u @ zero)[1]) ** 2)
    return np.array(out)


def figure_ramsey() -> None:
    """Plot the Ramsey fringe for three frame detunings and both values of sigma."""
    delta, T = 0.5e6, 250e-9  # 2 pi delta T = 45 degrees
    theta = np.linspace(0, 2 * np.pi, 361)
    series = [
        (+delta, RED, "frame 0.5 MHz above"),
        (0.0, MUTED, "frame on resonance"),
        (-delta, BLUE, "frame 0.5 MHz below"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    panels = [
        (+1, r"$\sigma = +1$: compiled RZ(θ) is $e^{-i\theta Z/2}$"),
        (-1, r"$\sigma = -1$: compiled RZ(θ) is $e^{+i\theta Z/2}$"),
    ]
    for ax, (sigma, title) in zip(axes, panels, strict=True):
        for d, color, label in series:
            p = ramsey_p1(theta, d, T, sigma)
            ax.plot(np.degrees(theta), p, color=color, lw=2, label=label)
            peak = np.degrees(theta[np.argmax(p)]) % 360
            ax.plot([peak], [1.0], "o", color=color, ms=7, mec="white", mew=1.5, zorder=3, clip_on=False)
        ax.set_title(title)
        ax.set_xlabel("compiled RZ angle θ (degrees)")
        ax.set_xticks(range(0, 361, 45))
        ax.set_xlim(0, 360)
        ax.set_ylim(0, 1.04)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("P(1)")
    axes[0].annotate(
        "peak at −45°",
        xy=(315, 1.0),
        xytext=(232, 0.62),
        color=INK,
        fontsize=9,
        bbox=dict(fc="white", ec="none", pad=2),
        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8),
    )
    axes[1].annotate(
        "peak at +45°",
        xy=(45, 1.0),
        xytext=(62, 0.62),
        color=INK,
        fontsize=9,
        bbox=dict(fc="white", ec="none", pad=2),
        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8),
    )
    handles, names = axes[1].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncols=3, fontsize=9, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(OUT / "virtual_z_ramsey.png")
    plt.close(fig)


# --- Figure: compiled gates alone, and compiled gates around physical evolution --------------------------------------


def on_qubit(op: np.ndarray, q: int, n: int) -> np.ndarray:
    """Embed a single-qubit operator on qubit ``q`` of ``n``."""
    out = np.array([[1.0 + 0j]])
    for k in range(n):
        out = np.kron(out, op if k == q else I2)
    return out


def cz_on(q: int, n: int) -> np.ndarray:
    """Embed CZ on qubits ``q`` and ``q + 1`` of ``n``."""
    out = np.array([[1.0 + 0j]])
    k = 0
    while k < n:
        if k == q:
            out = np.kron(out, CZ)
            k += 2
        else:
            out = np.kron(out, I2)
            k += 1
    return out


def random_circuit(n: int, layers: int, sigma: int, idle: np.ndarray | None, seed: int = 7) -> np.ndarray:
    """Layers of RZ.RX(pi/2).RZ.RX(pi/2).RZ and CZ. Every RZ angle is multiplied by ``sigma``."""
    rng = np.random.default_rng(seed)
    u = np.eye(2**n, dtype=complex)
    for layer in range(layers):
        for q in range(n):
            a, b, c = sigma * rng.uniform(-np.pi, np.pi, 3)
            u = on_qubit(RZ(a) @ RX(np.pi / 2) @ RZ(b) @ RX(np.pi / 2) @ RZ(c), q, n) @ u
        u = cz_on(layer % 2, n) @ u
        if idle is not None and layer == layers // 2:
            u = idle @ u
    return u


def figure_gates_vs_physics() -> None:
    """Plot outcome distributions of a random circuit with and without an idle period, for both values of sigma."""
    n, t_idle = 3, 300e-9
    # Idle: qubit 0 detuned by 400 kHz, 200 kHz of ZZ between qubits 0 and 1. The same physics in both cases.
    h_idle = 2 * np.pi * (0.5 * 400e3 * on_qubit(Z, 0, n) + 0.25 * 200e3 * on_qubit(Z, 0, n) @ on_qubit(Z, 1, n))
    idle = expm(-1j * h_idle * t_idle)
    zero = np.zeros(2**n, dtype=complex)
    zero[0] = 1
    x = np.arange(2**n)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    for ax, idle_op, title in [
        (axes[0], None, "Compiled gates only"),
        (axes[1], idle, "Same gates around a 300 ns idle"),
    ]:
        p_text = np.abs(random_circuit(n, 6, +1, idle_op) @ zero) ** 2
        p_mirr = np.abs(random_circuit(n, 6, -1, idle_op) @ zero) ** 2
        ax.bar(x - 0.2, p_text, width=0.36, color=BLUE, label=r"$\sigma = +1$ (defined gate set)")
        ax.bar(x + 0.2, p_mirr, width=0.36, color=RED, label=r"$\sigma = -1$ (mirrored gate set)")
        tvd = 0.5 * np.abs(p_text - p_mirr).sum()
        ax.set_title(f"{title}\ntotal variation distance {tvd:.3f}")
        ax.set_xticks(x, [format(b, f"0{n}b") for b in x])
        ax.set_xlabel("measured bitstring")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("probability")
    axes[0].legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "virtual_z_gates_vs_physics.png")
    plt.close(fig)


# --- Figure: the Pauli rule -----------------------------------------------------------------------------------------

PAULIS = {"I": I2, "X": X, "Y": Y, "Z": Z}


def pauli(label: str) -> np.ndarray:
    """Return the matrix of a Pauli string such as ``"XZ"``."""
    out = np.array([[1.0 + 0j]])
    for ch in label:
        out = np.kron(out, PAULIS[ch])
    return out


def figure_pauli_rule() -> None:
    """Plot the coefficients of an example Hamiltonian and of its gate-referred form."""
    terms = {"ZI": 0.8, "XI": 0.5, "YI": 0.6, "ZZ": 0.7, "XX": 0.4, "YY": 0.3, "XZ": 0.9, "XY": 0.35}
    h_true = np.sum([c * pauli(label) for label, c in terms.items()], axis=0)
    zz = pauli("ZZ")
    h_seen = -zz @ h_true.conj() @ zz  # the gate-referred Hamiltonian
    seen = {label: float(np.real(np.trace(pauli(label) @ h_seen)) / 4) for label in terms}

    labels = list(terms)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.6, 3.5))
    ax.bar(x - 0.2, [terms[label] for label in labels], width=0.36, color=BLUE, label="physical coefficient")
    ax.bar(x + 0.2, [seen[label] for label in labels], width=0.36, color=RED, label="gate-referred coefficient")
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(x, [label.replace("I", "") if label.strip("I") else label for label in labels])
    for xi, label in zip(x, labels, strict=True):
        odd = label.count("X") % 2 == 1
        ax.text(
            float(xi),
            -1.12,
            "kept" if odd else "flipped",
            ha="center",
            va="center",
            fontsize=8.5,
            color=INK if not odd else MUTED,
            fontweight="bold" if not odd else "normal",
        )
    ax.set_ylim(-1.25, 1.1)
    ax.set_ylabel("coefficient (arbitrary units)")
    ax.set_xlabel("Pauli term of the Hamiltonian")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncols=2, fontsize=8.5, bbox_to_anchor=(0.5, 1.14))
    fig.tight_layout()
    fig.savefig(OUT / "virtual_z_pauli_rule.png")
    plt.close(fig)


if __name__ == "__main__":
    figure_ramsey()
    figure_gates_vs_physics()
    figure_pauli_rule()
    print(f"wrote figures to {OUT}")
