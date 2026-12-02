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
"""Tests for the leakage-frame trajectory simulator, against exact density-matrix probabilities."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax as qx

from pyquil.gates import CZ, MEASURE, RX, I
from pyquil.noise._channels import Channel, MeasurementChannel
from pyquil.noise._noise_model import NoiseModel
from pyquil.quil import Program
from pyquil.quilbase import Declare
from pyquil.simulation._simulator import (
    DensityMatrixSimulator,
    FrameCoherenceError,
    LeakageFrameTrajectorySimulator,
    TrajectorySimulator,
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


def _program(conditioned: bool = True) -> tuple[Program, NoiseModel]:
    """Three qutrits through RX and CZ layers, each RX and CZ noisy, read out three ways."""
    program = Program(Declare("ro", "BIT", 3))
    program += [RX(np.pi / 2, 0), RX(np.pi / 2, 1), RX(np.pi / 2, 2)]
    program += [CZ(0, 1), RX(np.pi, 0), CZ(1, 2), RX(-np.pi / 2, 1), RX(np.pi / 2, 2), RX(np.pi / 2, 0)]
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


@pytest.mark.parametrize("max_subsystem_size", [1, 2, 3])
def test_matches_the_density_matrix_distribution(max_subsystem_size):
    program, noise_model = _program()
    exact = np.asarray(DensityMatrixSimulator(program, noise_model=noise_model).outcome_probabilities())
    frame = LeakageFrameTrajectorySimulator(program, noise_model=noise_model, max_subsystem_size=max_subsystem_size)
    shots = 200_000
    sampled = _histogram(np.asarray(frame.sample(None, shots, jax.random.key(7), batch_size=4096)), exact.shape)
    sigma = np.sqrt(exact * (1 - exact) / shots)
    assert np.all(np.abs(sampled - exact) <= 5 * sigma + 1e-12)
    # The leaked outcome is exercised.
    assert exact[..., 2].sum() > 0.01
    assert frame.coherence < 1e-12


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
    shots = 50_000
    frame = LeakageFrameTrajectorySimulator(program, noise_model=noise_model)
    sampled = _histogram(np.asarray(frame.sample(None, shots, jax.random.key(5), batch_size=4096)), exact.shape)
    sigma = np.sqrt(exact * (1 - exact) / shots)
    assert np.all(np.abs(sampled - exact) <= 5 * sigma + 1e-12)


def test_outcomes_do_not_depend_on_the_batch_size():
    program, noise_model = _program()
    frame = LeakageFrameTrajectorySimulator(program, noise_model=noise_model)
    key = jax.random.key(3)
    a = frame.sample(None, 50, key, batch_size=7)
    b = frame.sample(None, 50, key, batch_size=64)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_compute_returns_the_sectors():
    """A qutrit put in |1>, then leaked for certain, is reported leaked, its qubit held in |0>."""
    program = Program(RX(np.pi, 0), I(0))
    channel = Channel.from_lindbladian(I(0), _lindbladian(np.sqrt(50.0) * _ket_bra((2,), (1,), QUTRIT), dims=QUTRIT))
    frame = LeakageFrameTrajectorySimulator(program, noise_model=NoiseModel.from_channels([channel]))
    psi, leaked, outcomes = frame.compute(None, jax.random.split(jax.random.key(0), 4))
    assert leaked.shape == (4, 1) and outcomes.shape == (4, 0)
    np.testing.assert_array_equal(np.asarray(leaked), 1)
    np.testing.assert_allclose(np.abs(np.asarray(psi.matrix)), [[1.0, 0.0]] * 4, atol=1e-6)


def test_coherent_leakage_is_refused():
    """A 1-2 rotation leaves a superposition of sectors: an error naming the operation."""
    sigma_x12 = _ket_bra((1,), (2,), QUTRIT) + _ket_bra((2,), (1,), QUTRIT)
    channel = Channel.from_lindbladian(RX(np.pi / 2, 0), _rx_noise(hamiltonian=0.3 * sigma_x12))
    program = Program(RX(np.pi / 2, 0))
    with pytest.raises(FrameCoherenceError, match="qutrits \\(0,\\)"):
        LeakageFrameTrajectorySimulator(program, noise_model=NoiseModel.from_channels([channel]))
    loose = LeakageFrameTrajectorySimulator(
        program, noise_model=NoiseModel.from_channels([channel]), frame_tolerance=1.0
    )
    assert loose.coherence > 1e-3


def test_a_qubit_register_is_refused():
    with pytest.raises(ValueError, match="register of qutrits"):
        LeakageFrameTrajectorySimulator(Program(RX(np.pi, 0)))


def test_agrees_with_the_full_trajectory_simulator():
    """The same distribution as the 3**n trajectory simulator, which unravels differently."""
    program, noise_model = _program()
    exact = np.asarray(DensityMatrixSimulator(program, noise_model=noise_model).outcome_probabilities())
    shots = 20_000
    full = _histogram(
        np.asarray(TrajectorySimulator(program, noise_model=noise_model).sample(None, shots, jax.random.key(1))),
        exact.shape,
    )
    sigma = np.sqrt(exact * (1 - exact) / shots)
    assert np.all(np.abs(full - exact) <= 5 * sigma + 1e-12)
