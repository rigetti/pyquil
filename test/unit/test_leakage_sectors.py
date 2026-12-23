##############################################################################
# Copyright 2026 Rigetti Computing
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
##############################################################################
"""Tests for the leakage-sector trajectory simulator, against exact density-matrix results."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax as qx

from pyquil.gates import CZ, MEASURE, RX, I
from pyquil.noise._channels import Channel, MeasurementChannel, SuperopChannel, get_instruction_unitary
from pyquil.noise._noise_model import NoiseModel
from pyquil.quil import Program
from pyquil.quilatom import MemoryReference
from pyquil.quilbase import Declare
from pyquil.simulation._simulator import (
    DensityMatrixSimulator,
    LeakageCoherenceError,
    LeakageSectorTrajectorySimulator,
    TrajectorySimulator,
    _check_parametric_gate,
)

QUTRIT = (3,)
QUTRITS = (3, 3)
A = np.diag(np.sqrt([1.0, 2.0]), k=1).astype(complex)  # qutrit annihilation
EYE = np.eye(3, dtype=complex)


def _ket_bra(final: tuple[int, ...], initial: tuple[int, ...], dims: tuple[int, ...]) -> np.ndarray:
    d = int(np.prod(dims))
    out = np.zeros((d, d), dtype=complex)
    out[np.ravel_multi_index(final, dims), np.ravel_multi_index(initial, dims)] = 1.0
    return out


def _lindbladian(*jumps: np.ndarray, dims: tuple[int, ...], hamiltonian: np.ndarray | None = None) -> qx.Lindbladian:
    operators = qx.Operator.from_matrix(jnp.asarray(np.stack(jumps)), (dims, dims))
    h = None if hamiltonian is None else qx.Observable.from_matrix(jnp.asarray(hamiltonian), (dims, dims))
    return qx.Lindbladian(hamiltonian=h, jump_operators=operators)


def _rx_noise(leak: float = 0.1, hamiltonian: np.ndarray | None = None) -> qx.Lindbladian:
    return _lindbladian(
        np.sqrt(0.05) * A,
        np.sqrt(0.04) * np.diag([0.0, 1.0, 2.0]).astype(complex),
        np.sqrt(leak) * _ket_bra((2,), (1,), QUTRIT),
        np.sqrt(0.1) * _ket_bra((1,), (2,), QUTRIT),
        dims=QUTRIT,
        hamiltonian=hamiltonian,
    )


def _cz_noise(conditioned: bool = True) -> qx.Lindbladian:
    """Relaxation, CZ leakage, and a leaked qutrit 0 that dephases qutrit 1 and makes it leak."""
    leaked = np.diag([0.0, 0.0, 1.0]).astype(complex)
    z_comp = np.diag([1.0, -1.0, 0.0]).astype(complex)
    jumps = [
        np.sqrt(0.05) * np.kron(A, EYE),
        np.sqrt(0.05) * np.kron(EYE, A),
        np.sqrt(0.4) * _ket_bra((2, 0), (1, 1), QUTRITS),
    ]
    if conditioned:
        jumps += [np.sqrt(2.0) * np.kron(leaked, z_comp), np.sqrt(3.0) * _ket_bra((2, 2), (2, 1), QUTRITS)]
    return _lindbladian(*jumps, dims=QUTRITS)


def _program(conditioned: bool = True, measure: bool = True) -> tuple[Program, NoiseModel]:
    """Three qutrits through RX and CZ layers, each RX and CZ noisy, read out three ways."""
    program = Program(Declare("ro", "BIT", 3)) if measure else Program()
    program += [RX(np.pi / 2, 0), RX(np.pi / 2, 1), RX(np.pi / 2, 2)]
    program += [CZ(0, 1), RX(np.pi, 0), CZ(1, 2), RX(-np.pi / 2, 1), RX(np.pi / 2, 2), RX(np.pi / 2, 0)]
    if measure:
        program += [MEASURE(q, ("ro", q)) for q in range(3)]
    gates = {RX(np.pi / 2, q) for q in range(3)} | {RX(np.pi, 0), RX(-np.pi / 2, 1)}
    channels: list = [Channel.from_lindbladian(gate, _rx_noise()) for gate in gates]
    channels += [Channel.from_lindbladian(cz, _cz_noise(conditioned)) for cz in (CZ(0, 1), CZ(1, 2))]
    confusion = np.array([[0.95, 0.04, 0.2], [0.05, 0.96, 0.3], [0.0, 0.0, 0.5]])
    channels += [MeasurementChannel.from_confusion_and_transition(MEASURE(q, ("ro", q)), confusion) for q in range(3)]
    return program, NoiseModel.from_channels(channels)


def _histogram(outcomes: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    flat = np.ravel_multi_index(tuple(outcomes.T), shape)
    return np.bincount(flat, minlength=int(np.prod(shape))).reshape(shape) / len(outcomes)


def _assert_sampled(simulator, exact: np.ndarray, shots: int, seed: int) -> None:
    """The simulator's outcome frequencies are within five standard errors of *exact*."""
    outcomes = np.asarray(simulator.sample(None, shots, jax.random.key(seed), batch_size=4096))
    sigma = np.sqrt(exact * (1 - exact) / shots)
    assert np.all(np.abs(_histogram(outcomes, exact.shape) - exact) <= 5 * sigma + 1e-12)


def _thermal(rate: float) -> qx.Lindbladian:
    """Relaxation and thermal excitation of one qutrit: a-dagger leaves a small coherence."""
    return _lindbladian(np.sqrt(0.05) * A, np.sqrt(rate) * A.conj().T, dims=QUTRIT)


def _on_qutrits(psi: np.ndarray, leaked: np.ndarray) -> np.ndarray:
    """Embed qubit states, ``(N, 2**n)`` with sectors ``(N, n)``, in the qutrits, ``(N, 3**n)``."""
    n = leaked.shape[-1]
    out = np.zeros((len(psi), 3**n), dtype=complex)
    for b, bits in enumerate(np.ndindex(*(2,) * n)):
        levels = np.where(leaked == 1, 2, np.array(bits))
        out[np.arange(len(psi)), np.ravel_multi_index(tuple(levels.T), (3,) * n)] += psi[:, b] * np.all(
            (leaked == 0) | (np.array(bits) == 0), axis=-1
        )
    return out


@pytest.mark.parametrize("max_subsystem_size", [1, 2, 3])
def test_matches_the_density_matrix_distribution(max_subsystem_size):
    program, noise_model = _program()
    exact = np.asarray(DensityMatrixSimulator(program, noise_model=noise_model).outcome_probabilities())
    simulator = LeakageSectorTrajectorySimulator(
        program, noise_model=noise_model, max_subsystem_size=max_subsystem_size
    )
    _assert_sampled(simulator, exact, 200_000, seed=7)
    # The leaked outcome is exercised.
    assert exact[..., 2].sum() > 0.01
    assert simulator.coherence < 1e-10


def test_the_final_state_matches_the_density_matrix():
    """Averaged over trajectories, the simulator's qubit states embedded in the qutrits are the exact state."""
    program, noise_model = _program(measure=False)
    exact = np.asarray(DensityMatrixSimulator(program, noise_model=noise_model).compute().matrix)
    simulator = LeakageSectorTrajectorySimulator(program, noise_model=noise_model)
    n = 20_000
    psi, leaked, _ = simulator.compute(None, jax.random.split(jax.random.key(11), n))
    states = _on_qutrits(np.asarray(psi.matrix), np.asarray(leaked))
    averaged = np.einsum("ni,nj->ij", states, states.conj()) / n
    np.testing.assert_allclose(averaged, exact, atol=5 / np.sqrt(n))
    # Leakage is exercised.
    assert 0.01 < np.asarray(leaked).mean() < 0.5


@pytest.mark.parametrize("conditioned", [True, False])
def test_a_leaked_partner_dephases_and_leaks_its_neighbour(conditioned):
    """Qutrit 0 leaked for certain; a CZ whose noise acts on qutrit 1 only while 0 is leaked."""
    leaked = np.diag([0.0, 0.0, 1.0]).astype(complex)
    z_comp = np.diag([1.0, -1.0, 0.0]).astype(complex)
    jumps = [np.sqrt(1e-3) * np.kron(EYE, A)]
    if conditioned:
        jumps += [np.sqrt(2.0) * np.kron(leaked, z_comp), np.sqrt(0.3) * _ket_bra((2, 2), (2, 1), QUTRITS)]
    program = Program(Declare("ro", "BIT", 2), RX(np.pi, 0), I(0), RX(np.pi / 2, 1), CZ(0, 1), RX(-np.pi / 2, 1))
    program += [MEASURE(q, ("ro", q)) for q in range(2)]
    confusion = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    channels = [
        Channel.from_lindbladian(I(0), _lindbladian(np.sqrt(50.0) * _ket_bra((2,), (1,), QUTRIT), dims=QUTRIT)),
        Channel.from_lindbladian(CZ(0, 1), _lindbladian(*jumps, dims=QUTRITS)),
    ]
    channels += [MeasurementChannel.from_confusion_and_transition(MEASURE(q, ("ro", q)), confusion) for q in range(2)]
    noise_model = NoiseModel.from_channels(channels)
    exact = np.asarray(DensityMatrixSimulator(program, noise_model=noise_model).outcome_probabilities())
    # Qutrit 0 reads 2; qutrit 1 returns to |0> unless the leaked partner acted on it.
    assert exact[2].sum() == pytest.approx(1.0, abs=1e-12)
    if conditioned:
        assert exact[2, 1] > 0.2 and exact[2, 2] > 0.05
    else:
        assert exact[2, 0] == pytest.approx(1.0, abs=1e-2)
    _assert_sampled(LeakageSectorTrajectorySimulator(program, noise_model=noise_model), exact, 50_000, seed=5)


def test_agrees_with_the_full_trajectory_simulator():
    """The same distribution as the 3**n trajectory simulator, which unravels differently."""
    program, noise_model = _program()
    exact = np.asarray(DensityMatrixSimulator(program, noise_model=noise_model).outcome_probabilities())
    shots = 20_000
    histograms = [
        _histogram(
            np.asarray(simulator(program, noise_model=noise_model).sample(None, shots, jax.random.key(1))), exact.shape
        )
        for simulator in (LeakageSectorTrajectorySimulator, TrajectorySimulator)
    ]
    sigma = np.sqrt(2 * exact * (1 - exact) / shots)
    assert np.all(np.abs(histograms[0] - histograms[1]) <= 5 * sigma + 1e-12)


def test_probability_bounds_are_taken_over_the_carried_states():
    """A leaked qutrit is carried in ``|0>`` alone, so its empty ``|1>`` must not lower a bound."""
    # The noise makes both qudits qutrits; the last two operations are noiseless.
    noisy = [RX(np.pi, q) for q in range(2)]
    noise_model = NoiseModel.from_channels([Channel.from_lindbladian(gate, _rx_noise()) for gate in noisy])
    program = Program(*noisy, RX(np.pi / 2, 0), CZ(0, 1))
    simulator = LeakageSectorTrajectorySimulator(program, noise_model=noise_model, max_subsystem_size=0)
    support = simulator._layout.support
    # Sectors in order: neither leaked, qutrit 1, qutrit 0, both. The RX has two, padded to four rows.
    np.testing.assert_array_equal(support[3], [[1, 1, 1, 1], [1, 0, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0]])
    np.testing.assert_array_equal(support[2], [[1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    # A unitary that keeps the sectors apart is certain in each of them; the padding rows bound nothing.
    cover = np.asarray(simulator._op_stack(None).bounds.sum(axis=-1))
    np.testing.assert_allclose(cover[3], 1.0, atol=1e-12)
    np.testing.assert_allclose(cover[2], [1, 1, 0, 0], atol=1e-12)


def test_complex64_evolution():
    program, noise_model = _program()
    exact = np.asarray(DensityMatrixSimulator(program, noise_model=noise_model).outcome_probabilities())
    simulator = LeakageSectorTrajectorySimulator(program, noise_model=noise_model, evolution_dtype=jnp.complex64)
    _assert_sampled(simulator, exact, 50_000, seed=13)


def test_outcomes_do_not_depend_on_the_batch_size():
    program, noise_model = _program()
    simulator = LeakageSectorTrajectorySimulator(program, noise_model=noise_model)
    key = jax.random.key(3)
    a = simulator.sample(None, 50, key, batch_size=7)
    b = simulator.sample(None, 50, key, batch_size=64)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_compute_returns_the_sectors():
    """A qutrit put in |1>, then leaked for certain, is reported leaked, its qubit held in |0>."""
    program = Program(RX(np.pi, 0), I(0))
    channel = Channel.from_lindbladian(I(0), _lindbladian(np.sqrt(50.0) * _ket_bra((2,), (1,), QUTRIT), dims=QUTRIT))
    simulator = LeakageSectorTrajectorySimulator(program, noise_model=NoiseModel.from_channels([channel]))
    psi, leaked, outcomes = simulator.compute(None, jax.random.split(jax.random.key(0), 4))
    assert leaked.shape == (4, 1) and outcomes.shape == (4, 0)
    np.testing.assert_array_equal(np.asarray(leaked), 1)
    np.testing.assert_allclose(np.abs(np.asarray(psi.matrix)), [[1.0, 0.0]] * 4, atol=1e-6)


def test_a_leaked_initial_state_seeps_back():
    """Started leaked, a qutrit that seeps for certain ends in |1>, no longer leaked."""
    channel = Channel.from_lindbladian(I(0), _lindbladian(np.sqrt(50.0) * _ket_bra((1,), (2,), QUTRIT), dims=QUTRIT))
    simulator = LeakageSectorTrajectorySimulator(Program(I(0)), noise_model=NoiseModel.from_channels([channel]))
    start = qx.StateVector.from_matrix(jnp.array([1.0, 0.0], dtype=complex), simulator.carried_dims)
    psi, leaked, _ = simulator.compute(None, jax.random.split(jax.random.key(2), 4), (start, jnp.array([1])))
    np.testing.assert_array_equal(np.asarray(leaked), 0)
    np.testing.assert_allclose(np.abs(np.asarray(psi.matrix)), [[0.0, 1.0]] * 4, atol=1e-6)


@pytest.mark.parametrize(
    ("amplitudes", "label", "match"),
    [([0.0, 1.0], 1, "weight on carried states of qudit 0"), ([1.0, 0.0], 2, "sector outside 0 to 1")],
)
def test_an_initial_state_outside_its_labelled_sector_is_refused(amplitudes, label, match):
    """A qutrit labelled leaked must have its qubit in |0>, and a label must name one of its sectors."""
    simulator = LeakageSectorTrajectorySimulator(Program(I(0)), noise_model=NoiseModel.from_channels([_leak(0.1)]))
    start = qx.StateVector.from_matrix(jnp.array(amplitudes, dtype=complex), simulator.carried_dims)
    with pytest.raises(ValueError, match=match):
        simulator.compute(None, jax.random.split(jax.random.key(3), 4), (start, jnp.array([label])))


def test_the_bound_does_not_depend_on_parameters_merged_between_noisy_operations():
    """A parametric gate between two noisy idles: the bound is summed before merging, so it holds for any angle."""
    program = Program(Declare("theta", "REAL"), I(0), RX(MemoryReference("theta"), 0), I(0))
    noise_model = NoiseModel.from_channels([Channel.from_lindbladian(I(0), _thermal(1e-5))])
    merged = LeakageSectorTrajectorySimulator(program, noise_model=noise_model)
    apart = LeakageSectorTrajectorySimulator(program, noise_model=noise_model, max_subsystem_size=0)
    one = LeakageSectorTrajectorySimulator(Program(I(0)), noise_model=noise_model).coherence
    assert len(merged.operations(jnp.zeros(1))) == 1
    assert merged.coherence == apart.coherence == pytest.approx(2 * one, rel=1e-6)


def test_a_parametric_program_traces_under_jit_and_vmap():
    channel = Channel.from_lindbladian(I(0), _lindbladian(np.sqrt(0.5) * _ket_bra((2,), (1,), QUTRIT), dims=QUTRIT))
    program = Program(Declare("theta", "REAL"), Declare("ro", "BIT", 1), RX(MemoryReference("theta"), 0), I(0))
    program += MEASURE(0, ("ro", 0))
    simulator = LeakageSectorTrajectorySimulator(program, noise_model=NoiseModel.from_channels([channel]))
    keys = jax.random.split(jax.random.key(4), 64)
    thetas = jnp.array([[0.0], [np.pi]])
    batched = jax.jit(jax.vmap(lambda params: simulator.compute(params, keys)[-1]))(thetas)
    for theta, outcomes in zip(thetas, batched, strict=True):
        np.testing.assert_array_equal(np.asarray(outcomes), np.asarray(simulator.compute(theta, keys)[-1]))
    # Without the rotation nothing leaks; with it, the leakage channel acts.
    assert np.all(np.asarray(batched[0]) == 0) and np.any(np.asarray(batched[1]) == 2)


def test_thermal_excitation_is_accepted_with_a_small_bound():
    program = Program(Declare("ro", "BIT", 1), RX(np.pi / 2, 0), I(0), MEASURE(0, ("ro", 0)))
    noise_model = NoiseModel.from_channels([Channel.from_lindbladian(I(0), _thermal(1e-5))])
    simulator = LeakageSectorTrajectorySimulator(program, noise_model=noise_model)
    assert 0 < simulator.coherence < simulator.coherence_tolerance
    exact = np.asarray(DensityMatrixSimulator(program, noise_model=noise_model).outcome_probabilities())
    _assert_sampled(simulator, exact, 50_000, seed=9)


def test_the_bound_adds_up_over_the_operations_applied():
    """Idles kept apart by measurements, so never merged: n of them carry n times the bound of one."""

    def build(n: int, coherence_tolerance: float = 1.0) -> LeakageSectorTrajectorySimulator:
        program = Program(Declare("ro", "BIT", n))
        for i in range(n):
            program += [I(0), MEASURE(0, ("ro", i))]
        return LeakageSectorTrajectorySimulator(
            program,
            noise_model=NoiseModel.from_channels([Channel.from_lindbladian(I(0), _thermal(1e-4))]),
            coherence_tolerance=coherence_tolerance,
        )

    one = build(1).coherence
    assert build(5).coherence == pytest.approx(5 * one, rel=1e-6)
    with pytest.raises(LeakageCoherenceError, match="error bound"):
        build(5, coherence_tolerance=3 * one)


def test_coherent_leakage_is_refused():
    """A 1-2 rotation leaves a superposition of sectors: an error naming the operation."""
    sigma_x12 = _ket_bra((1,), (2,), QUTRIT) + _ket_bra((2,), (1,), QUTRIT)
    channel = Channel.from_lindbladian(RX(np.pi / 2, 0), _rx_noise(hamiltonian=0.3 * sigma_x12))
    program = Program(RX(np.pi / 2, 0))
    with pytest.raises(LeakageCoherenceError, match="qudits \\(0,\\)"):
        LeakageSectorTrajectorySimulator(program, noise_model=NoiseModel.from_channels([channel]))
    loose = LeakageSectorTrajectorySimulator(
        program, noise_model=NoiseModel.from_channels([channel]), coherence_tolerance=float("inf")
    )
    assert loose.coherence > 1e-3


def test_a_qubit_register_is_refused():
    with pytest.raises(ValueError, match="nothing to carry by sector"):
        LeakageSectorTrajectorySimulator(Program(RX(np.pi, 0)))


def _hybrid_program() -> tuple[Program, NoiseModel]:
    """Qutrit 0 rotated coherently between 1 and 2; qutrit 1 leaking incoherently; a CZ between them."""
    sigma_x12 = _ket_bra((1,), (2,), QUTRIT) + _ket_bra((2,), (1,), QUTRIT)
    program = Program(Declare("ro", "BIT", 2), RX(np.pi / 2, 0), RX(np.pi / 2, 1), CZ(0, 1), RX(np.pi / 2, 0))
    program += [MEASURE(q, ("ro", q)) for q in range(2)]
    confusion = np.array([[0.95, 0.04, 0.2], [0.05, 0.96, 0.3], [0.0, 0.0, 0.5]])
    channels = [
        Channel.from_lindbladian(RX(np.pi / 2, 0), _rx_noise(hamiltonian=0.3 * sigma_x12)),
        Channel.from_lindbladian(RX(np.pi / 2, 1), _rx_noise()),
        Channel.from_lindbladian(CZ(0, 1), _cz_noise()),
    ]
    channels += [MeasurementChannel.from_confusion_and_transition(MEASURE(q, ("ro", q)), confusion) for q in range(2)]
    return program, NoiseModel.from_channels(channels)


def test_a_qutrit_left_whole_keeps_its_coherent_leakage():
    """Leave whole the qutrit a 1-2 rotation acts on: exact, where splitting it by leakage is refused."""
    program, noise_model = _hybrid_program()
    with pytest.raises(LeakageCoherenceError):
        LeakageSectorTrajectorySimulator(program, noise_model=noise_model)
    simulator = LeakageSectorTrajectorySimulator(
        program, noise_model=noise_model, sectors=[qx.Sectors.trivial(3), qx.Sectors.leakage()]
    )
    assert simulator.coherence < 1e-10
    assert simulator.carried_dims == (3, 2)
    assert simulator.labelled_qudits == (1,)
    exact = np.asarray(DensityMatrixSimulator(program, noise_model=noise_model).outcome_probabilities())
    assert exact[2].sum() > 0.05 and exact[:, 2].sum() > 0.01  # both kinds of leakage are exercised
    _assert_sampled(simulator, exact, 100_000, seed=17)
    psi, labels, outcomes = simulator.compute(None, jax.random.split(jax.random.key(0), 8))
    assert psi.dims == (3, 2) and labels.shape == (8, 1) and outcomes.shape == (8, 2)


def test_a_register_of_qubits_and_qutrits():
    """A qubit beside a leaking qutrit: the qubit carries no label, and the distribution is exact."""
    program = Program(Declare("ro", "BIT", 2), RX(np.pi / 2, 0), RX(np.pi / 2, 1), CZ(0, 1), RX(np.pi / 2, 1))
    program += [MEASURE(q, ("ro", q)) for q in range(2)]
    confusion = np.array([[0.95, 0.04, 0.2], [0.05, 0.96, 0.3], [0.0, 0.0, 0.5]])
    noise_model = NoiseModel.from_channels(
        [
            Channel.from_lindbladian(RX(np.pi / 2, 1), _rx_noise()),
            MeasurementChannel.from_confusion_and_transition(MEASURE(1, ("ro", 1)), confusion),
        ]
    )
    simulator = LeakageSectorTrajectorySimulator(program, noise_model=noise_model)
    assert simulator.dims == (2, 3)
    assert simulator.carried_dims == (2, 2)
    assert simulator.labelled_qudits == (1,)
    exact = np.asarray(DensityMatrixSimulator(program, noise_model=noise_model).outcome_probabilities())
    assert exact[:, 2].sum() > 0.01
    _assert_sampled(simulator, exact, 50_000, seed=19)


def test_sectors_that_do_not_fit_the_register_are_refused():
    program, noise_model = _hybrid_program()
    with pytest.raises(ValueError, match="2 qudits"):
        LeakageSectorTrajectorySimulator(program, noise_model=noise_model, sectors=[qx.Sectors.leakage()])
    with pytest.raises(ValueError, match="dimension 2"):
        LeakageSectorTrajectorySimulator(
            program, noise_model=noise_model, sectors=[qx.Sectors.trivial(2), qx.Sectors.leakage()]
        )


def test_a_parametric_gate_must_stay_in_one_sector():
    leakage, whole = [qx.Sectors.leakage()], [qx.Sectors.trivial(3)]
    on_qubit = qx.Unitary.from_matrix(jnp.eye(2, dtype=complex), ((2,), (2,)))
    on_qutrit = qx.Unitary.from_matrix(jnp.eye(3, dtype=complex), ((3,), (3,)))
    _check_parametric_gate(on_qubit, (0,), leakage)
    _check_parametric_gate(on_qutrit, (0,), whole)
    with pytest.raises(ValueError, match="span more than one of its sectors"):
        _check_parametric_gate(on_qutrit, (0,), leakage)


# ──────────────────────────────────────────────
# Channel-by-channel comparisons with the qutrit density matrix
# ──────────────────────────────────────────────

IDENTITY_READOUT = np.eye(3)


def _qutrit_unitary_channel(gate, unitary: np.ndarray) -> SuperopChannel:
    """*unitary*, on the qutrits *gate* acts on, as the channel that replaces it."""
    n = len(gate.qubits)
    dims = ((3,) * n, (3,) * n)
    ideal = qx.promote(get_instruction_unitary(gate), (3,) * n)
    process = qx.to_superop(qx.Unitary.from_matrix(jnp.asarray(unitary), dims))
    return SuperopChannel(inst=gate, process=process, ideal_unitary=ideal)


def _leak(probability: float) -> Channel:
    """An idle on qutrit 0 that leaks |1> to |2> with *probability*."""
    rate = -np.log(1.0 - probability) if probability < 1.0 else 50.0
    return Channel.from_lindbladian(I(0), _lindbladian(np.sqrt(rate) * _ket_bra((2,), (1,), QUTRIT), dims=QUTRIT))


def _readout(qubits: range) -> list[MeasurementChannel]:
    return [MeasurementChannel.from_confusion_and_transition(MEASURE(q, ("ro", q)), IDENTITY_READOUT) for q in qubits]


def _cz_matrix(leaked_phase: float = 0.0, phase_20: float = 0.0, theta_11_20: float = 0.0) -> np.ndarray:
    """A two-qutrit CZ: -1 on |11>, the identity on the leaked levels except as asked.

    :param leaked_phase: Phase on the computational partner's ``|1>`` while the other qutrit is
        leaked: ``|21>`` and ``|12>`` pick up ``exp(i leaked_phase)``.
    :param phase_20: Phase ``|20>`` picks up.
    :param theta_11_20: Angle of a rotation between ``|11>`` and ``|20>`` applied after the phases.
    """
    phases = np.ones(9, dtype=complex)
    phases[np.ravel_multi_index((1, 1), QUTRITS)] = -1.0
    phases[np.ravel_multi_index((2, 1), QUTRITS)] = np.exp(1j * leaked_phase)
    phases[np.ravel_multi_index((1, 2), QUTRITS)] = np.exp(1j * leaked_phase)
    phases[np.ravel_multi_index((2, 0), QUTRITS)] = np.exp(1j * phase_20)
    coupling = _ket_bra((1, 1), (2, 0), QUTRITS) + _ket_bra((2, 0), (1, 1), QUTRITS)
    rotation = np.cos(theta_11_20 / 2) * np.eye(9) - 1j * np.sin(theta_11_20 / 2) * coupling
    rotation[np.diag_indices(9)] += (1 - np.cos(theta_11_20 / 2)) * (1 - np.diag(coupling @ coupling))
    return rotation @ np.diag(phases)


def _incoherent_leaked_population(q: float, n: int) -> float:
    """Population of a two-level jump process, swapping with probability *q* per step, after *n*."""
    return (1 - (1 - 2 * q) ** n) / 2


@pytest.mark.parametrize("max_subsystem_size", [0, 2])
@pytest.mark.parametrize("start_leaked", [False, True])
def test_stochastic_leakage_and_seepage_are_exact(max_subsystem_size, start_leaked):
    """RX(pi/2) gates that leak (2e-3) and seep (1e-3) incoherently: carrying leakage by sector is exact.

    Averaged over trajectories the simulator's state is the density matrix, from a computational
    start (leakage) and from a leaked one (seepage), with merging on or off.
    """
    n_gates, shots = 200, 20_000
    noise = _lindbladian(
        np.sqrt(2e-3) * _ket_bra((2,), (1,), QUTRIT), np.sqrt(1e-3) * _ket_bra((1,), (2,), QUTRIT), dims=QUTRIT
    )
    noise_model = NoiseModel.from_channels([Channel.from_lindbladian(RX(np.pi / 2, 0), noise)])
    program = Program([RX(np.pi / 2, 0)] * n_gates)
    simulator = LeakageSectorTrajectorySimulator(
        program, noise_model=noise_model, max_subsystem_size=max_subsystem_size
    )
    assert simulator.coherence < 1e-10

    level = 2 if start_leaked else 0
    rho0 = qx.DensityMatrix.from_matrix(jnp.asarray(_ket_bra((level,), (level,), QUTRIT)), QUTRIT)
    exact = np.asarray(DensityMatrixSimulator(program, noise_model=noise_model).compute(initial_state=rho0).matrix)
    start = (
        qx.StateVector.from_matrix(jnp.array([1.0, 0.0], dtype=complex), simulator.carried_dims),
        jnp.array([int(start_leaked)]),
    )
    psi, leaked, _ = simulator.compute(None, jax.random.split(jax.random.key(17), shots), start)
    states = _on_qutrits(np.asarray(psi.matrix), np.asarray(leaked))
    averaged = np.einsum("ni,nj->ij", states, states.conj()) / shots
    np.testing.assert_allclose(averaged, exact, atol=5 / np.sqrt(shots))
    # Leakage, or seepage, is well above the sampling error.
    leaked_population = exact[2, 2].real
    assert 0.1 < (1 - leaked_population if start_leaked else leaked_population) < 0.9


def test_coherent_leakage_accumulates_quadratically_but_the_sectors_grow_linearly():
    """A 1-2 rotation after each of n idles on |1>: dropping the sector coherence turns it into jumps.

    Exactly, the angles add, and the leaked population is sin^2(n theta / 2): quadratic in n.
    The simulator drops the 1-2 coherence after every idle, so each one leaks with probability
    sin^2(theta / 2): linear in n.  The difference stays within the simulator's bound.
    """
    theta, n_idles, shots = 0.02, 50, 20_000
    rotation = np.eye(3, dtype=complex)
    rotation[1:, 1:] = [[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]]
    noise_model = NoiseModel.from_channels([_qutrit_unitary_channel(I(0), rotation)])
    program = Program(RX(np.pi, 0), [I(0)] * n_idles)

    exact = np.asarray(DensityMatrixSimulator(program, noise_model=noise_model).compute().matrix)[2, 2].real
    assert exact == pytest.approx(np.sin(n_idles * theta / 2) ** 2, rel=1e-6)

    simulator = LeakageSectorTrajectorySimulator(
        program, noise_model=noise_model, max_subsystem_size=0, coherence_tolerance=float("inf")
    )
    _, leaked, _ = simulator.compute(None, jax.random.split(jax.random.key(19), shots))
    sampled = float(np.asarray(leaked).mean())
    expected = _incoherent_leaked_population(np.sin(theta / 2) ** 2, n_idles)
    assert abs(sampled - expected) <= 5 * np.sqrt(expected * (1 - expected) / shots)
    # Linear, not quadratic: the simulator leaks about n times less than the exact evolution.
    assert sampled < exact / 10
    assert abs(exact - expected) <= simulator.coherence / 2

    # Merged into one operation, the coherence is dropped once, at the end, and the populations are exact.
    merged = LeakageSectorTrajectorySimulator(program, noise_model=noise_model, coherence_tolerance=float("inf"))
    _, leaked, _ = merged.compute(None, jax.random.split(jax.random.key(19), shots))
    assert abs(float(np.asarray(leaked).mean()) - exact) <= 5 * np.sqrt(exact * (1 - exact) / shots)


@pytest.mark.parametrize("leak_probability", [1.0, 0.4])
def test_a_cz_that_is_the_identity_on_a_leaked_partner(leak_probability):
    """Qutrit 0 leaked with some probability, qutrit 1 on the equator: a CZ only on the qubits.

    Without leakage the CZ turns qutrit 1 to |1>; with qutrit 0 leaked it does nothing, and
    qutrit 1 returns to |0>.  The simulator reproduces the mixture exactly.
    """
    program = Program(Declare("ro", "BIT", 2), RX(np.pi, 0), I(0), RX(np.pi / 2, 1), CZ(0, 1), RX(-np.pi / 2, 1))
    program += [MEASURE(q, ("ro", q)) for q in range(2)]
    channels = [_leak(leak_probability), _qutrit_unitary_channel(CZ(0, 1), _cz_matrix())]
    noise_model = NoiseModel.from_channels(channels + _readout(range(2)))
    exact = np.asarray(DensityMatrixSimulator(program, noise_model=noise_model).outcome_probabilities())
    assert exact[2, 0] == pytest.approx(leak_probability, abs=1e-12)
    assert exact[1, 1] == pytest.approx(1 - leak_probability, abs=1e-12)

    simulator = LeakageSectorTrajectorySimulator(program, noise_model=noise_model)
    assert simulator.coherence < 1e-10
    _assert_sampled(simulator, exact, 20_000, seed=23)


def test_a_cz_on_a_leaked_initial_state():
    """|2,+> given as the simulator's initial state, (|0> (x) |+>, leaked = (1, 0)), and the qutrit density matrix."""
    program = Program(CZ(0, 1), RX(-np.pi / 2, 1))
    noise_model = NoiseModel.from_channels([_qutrit_unitary_channel(CZ(0, 1), _cz_matrix())])
    plus = np.array([1.0, -1j]) / np.sqrt(2)  # RX(pi/2)|0>, which RX(-pi/2) returns to |0>
    qutrit_plus = np.append(plus, 0.0)
    two_plus = np.kron([0.0, 0.0, 1.0], qutrit_plus)
    rho0 = qx.DensityMatrix.from_matrix(jnp.asarray(np.outer(two_plus, two_plus.conj())), QUTRITS)
    exact = np.asarray(DensityMatrixSimulator(program, noise_model=noise_model).compute(initial_state=rho0).matrix)
    twenty = np.ravel_multi_index((2, 0), QUTRITS)
    assert exact[twenty, twenty].real == pytest.approx(1.0)  # CZ did nothing; RX(-pi/2) undid the |+>

    simulator = LeakageSectorTrajectorySimulator(program, noise_model=noise_model)
    start = (
        qx.StateVector.from_matrix(jnp.asarray(np.kron([1.0, 0.0], plus)), simulator.carried_dims),
        jnp.array([1, 0]),
    )
    psi, leaked, _ = simulator.compute(None, jax.random.split(jax.random.key(29), 8), start)
    states = _on_qutrits(np.asarray(psi.matrix), np.asarray(leaked))
    averaged = np.einsum("ni,nj->ij", states, states.conj()) / len(states)
    np.testing.assert_allclose(averaged, exact, atol=1e-6)


def test_a_leaked_partner_puts_a_coherent_phase_on_its_neighbour():
    """A CZ that, with qutrit 0 leaked, rotates qutrit 1 about Z by pi/2 instead.

    The phase is coherent on qutrit 1 but leaves the sectors alone, so the simulator is exact: qutrit
    1 reads 1 with probability 1/2 in the leaked branch, where a plain CZ would give 0.
    """
    phase = np.pi / 2
    program = Program(Declare("ro", "BIT", 2), RX(np.pi, 0), I(0), RX(np.pi / 2, 1), CZ(0, 1), RX(-np.pi / 2, 1))
    program += [MEASURE(q, ("ro", q)) for q in range(2)]
    channels = [_leak(0.4), _qutrit_unitary_channel(CZ(0, 1), _cz_matrix(leaked_phase=phase))]
    noise_model = NoiseModel.from_channels(channels + _readout(range(2)))
    exact = np.asarray(DensityMatrixSimulator(program, noise_model=noise_model).outcome_probabilities())
    assert exact[2, 1] == pytest.approx(0.4 * np.sin(phase / 2) ** 2, abs=1e-12)

    simulator = LeakageSectorTrajectorySimulator(program, noise_model=noise_model)
    assert simulator.coherence < 1e-10
    _assert_sampled(simulator, exact, 20_000, seed=31)


@pytest.mark.parametrize("phase_20", [0.0, np.pi])
def test_coherent_cz_leakage_depends_on_the_phase_of_20(phase_20):
    """n CZs on |11>, each followed by a rotation by theta between |11> and |20>.

    Whether the rotations add up depends on the phase |20> picks up relative to |11> (-1) in a CZ:

    * ``phase_20 = 0``: the CZ echoes the rotation, U**2 = 1, and nothing builds up.  The simulator,
      which dephases after every CZ, overestimates the leakage.
    * ``phase_20 = pi``: the rotations add, sin^2(n theta / 2), and the simulator underestimates it.

    Either way the simulator leaks sin^2(theta / 2) per CZ, linear in n, within its bound.
    """
    theta, n_czs, shots = 0.02, 50, 20_000
    noise_model = NoiseModel.from_channels(
        [_qutrit_unitary_channel(CZ(0, 1), _cz_matrix(phase_20=phase_20, theta_11_20=theta))]
    )
    program = Program(RX(np.pi, 0), RX(np.pi, 1), [CZ(0, 1)] * n_czs)
    twenty = np.ravel_multi_index((2, 0), QUTRITS)

    exact = np.asarray(DensityMatrixSimulator(program, noise_model=noise_model).compute().matrix)[twenty, twenty].real
    resonant = np.sin(n_czs * theta / 2) ** 2
    assert exact == pytest.approx(resonant if phase_20 else 0.0, abs=1e-9)

    simulator = LeakageSectorTrajectorySimulator(
        program, noise_model=noise_model, max_subsystem_size=0, coherence_tolerance=float("inf")
    )
    _, leaked, _ = simulator.compute(None, jax.random.split(jax.random.key(37), shots))
    leaked = np.asarray(leaked)
    assert not leaked[:, 1].any()  # only qutrit 0 leaks, to |20>
    sampled = float(leaked[:, 0].mean())
    expected = _incoherent_leaked_population(np.sin(theta / 2) ** 2, n_czs)
    assert abs(sampled - expected) <= 5 * np.sqrt(expected * (1 - expected) / shots)
    assert (sampled > 10 * exact) if phase_20 == 0.0 else (sampled < exact / 10)
    assert abs(exact - expected) <= simulator.coherence / 2
