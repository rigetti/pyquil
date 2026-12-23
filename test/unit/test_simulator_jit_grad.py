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

"""jit/grad contract for the differentiable simulators.

Both :class:`PureStateVectorSimulator` and :class:`DensityMatrixSimulator` advertise
``compute`` as directly usable under ``jax.jit`` and ``jax.grad``. These tests pin that
claim: gradients are checked against central finite differences, and jitted results against
their eager counterparts. Without them the scan/switch machinery could silently lose
differentiability (e.g. by introducing a Python-level branch on a traced value) while every
value-based test kept passing.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax as qx

from pyquil.gates import CNOT, RX, RY, RZ, H, X
from pyquil.noise._channels import Channel
from pyquil.noise._noise_model import NoiseModel
from pyquil.quil import Program
from pyquil.quilatom import MemoryReference
from pyquil.quilbase import Declare
from pyquil.simulation._simulator import DensityMatrixSimulator, PureStateVectorSimulator

_Z = np.diag([1.0, -1.0]).astype(complex)
_FD_STEP = 1e-6
_FD_TOL = 1e-6


def _parametric_program(n_params, n_qubits=1):
    """A program with ``n_params`` distinct runtime angles, entangling when multi-qubit."""
    program = Program(Declare("theta", "REAL", n_params))
    for i in range(n_params):
        gate = (RX, RY, RZ)[i % 3]
        program += gate(MemoryReference("theta", i), i % n_qubits)
        if n_qubits > 1 and i % n_qubits == n_qubits - 1:
            program += CNOT(0, n_qubits - 1)
    return program


def _central_difference(fn, params, index, step=_FD_STEP):
    plus = params.at[index].add(step)
    minus = params.at[index].add(-step)
    return (fn(plus) - fn(minus)) / (2 * step)


def _z_on_first_qubit(dims):
    """Observable Z on the most significant subsystem, identity elsewhere (big-endian)."""
    observable = _Z
    for d in dims[1:]:
        observable = np.kron(observable, np.eye(d))
    return jnp.asarray(observable)


class TestStateVectorJitAndGrad:
    @pytest.fixture
    def sim(self):
        return PureStateVectorSimulator(_parametric_program(3), qubits=[0])

    @staticmethod
    def _expectation(sim, params):
        psi = sim.compute(params).matrix.reshape(-1)
        observable = _z_on_first_qubit(sim.dims)
        return jnp.real(jnp.vdot(psi, observable @ psi))

    def test_jit_matches_eager(self, sim):
        params = jnp.array([0.3, 1.1, 0.7])
        eager = np.asarray(sim.compute(params).matrix)
        jitted = np.asarray(jax.jit(sim.compute)(params).matrix)
        np.testing.assert_allclose(jitted, eager, atol=1e-12)

    def test_jit_recompiles_correctly_for_new_values(self, sim):
        """A jitted callable must track parameter values, not bake the first ones in."""
        jitted = jax.jit(sim.compute)
        for values in ([0.3, 1.1, 0.7], [0.9, 0.2, 1.4], [0.0, 0.0, 0.0]):
            params = jnp.array(values)
            np.testing.assert_allclose(
                np.asarray(jitted(params).matrix), np.asarray(sim.compute(params).matrix), atol=1e-12
            )

    @pytest.mark.parametrize("index", [0, 1, 2])
    def test_grad_matches_finite_difference(self, sim, index):
        params = jnp.array([0.3, 1.1, 0.7])

        def fn(p):
            return self._expectation(sim, p)

        analytic = np.asarray(jax.grad(fn)(params))[index]
        numeric = float(_central_difference(fn, params, index))
        assert analytic == pytest.approx(numeric, abs=_FD_TOL)

    def test_grad_under_jit_matches_grad(self, sim):
        params = jnp.array([0.3, 1.1, 0.7])

        def fn(p):
            return self._expectation(sim, p)

        np.testing.assert_allclose(
            np.asarray(jax.jit(jax.grad(fn))(params)), np.asarray(jax.grad(fn)(params)), atol=1e-10
        )

    def test_grad_of_analytically_known_expectation(self):
        """For ``RY(theta)`` on |0>, <Z> = cos(theta) so the derivative is -sin(theta)."""
        sim = PureStateVectorSimulator(_parametric_program(1), qubits=[0])

        def fn(p):
            return self._expectation(sim, p)

        for theta in (0.0, 0.4, 1.3, np.pi / 2):
            params = jnp.array([theta])
            assert float(fn(params)) == pytest.approx(np.cos(theta), abs=1e-9)
            assert float(jax.grad(fn)(params)[0]) == pytest.approx(-np.sin(theta), abs=1e-9)

    def test_second_derivative(self):
        """``RY``'s <Z> is cos(theta), so the second derivative is -cos(theta)."""
        sim = PureStateVectorSimulator(_parametric_program(1), qubits=[0])

        def fn(theta):
            return self._expectation(sim, jnp.array([theta]))

        for theta in (0.4, 1.3):
            assert float(jax.grad(jax.grad(fn))(theta)) == pytest.approx(-np.cos(theta), abs=1e-7)

    def test_vmap_over_parameter_batch(self):
        sim = PureStateVectorSimulator(_parametric_program(1), qubits=[0])
        batch = jnp.array([[0.1], [0.5], [1.2]])
        batched = jax.vmap(lambda p: sim.compute(p).matrix)(batch)
        for i, theta in enumerate([0.1, 0.5, 1.2]):
            np.testing.assert_allclose(
                np.asarray(batched[i]).reshape(-1),
                np.asarray(sim.compute(jnp.array([theta])).matrix).reshape(-1),
                atol=1e-12,
            )

    def test_grad_through_multi_qubit_entangling_program(self):
        sim = PureStateVectorSimulator(_parametric_program(4, n_qubits=2), qubits=[0, 1])
        params = jnp.array([0.3, 1.1, 0.7, 0.2])

        def fn(p):
            return self._expectation(sim, p)

        analytic = np.asarray(jax.grad(fn)(params))
        for index in range(params.size):
            assert analytic[index] == pytest.approx(float(_central_difference(fn, params, index)), abs=_FD_TOL)

    def test_unitary_is_jittable_and_differentiable(self):
        sim = PureStateVectorSimulator(_parametric_program(2), qubits=[0])
        params = jnp.array([0.3, 1.1])
        np.testing.assert_allclose(
            np.asarray(jax.jit(sim.unitary)(params).matrix), np.asarray(sim.unitary(params).matrix), atol=1e-12
        )

        def trace_real(p):
            return jnp.real(jnp.trace(sim.unitary(p).matrix))

        analytic = np.asarray(jax.grad(trace_real)(params))
        for index in range(params.size):
            assert analytic[index] == pytest.approx(float(_central_difference(trace_real, params, index)), abs=_FD_TOL)


class TestStateVectorEvolutionDtype:
    """``evolution_dtype`` sets the precision of the state; the gates are built at the default."""

    def test_single_precision_state_matches_the_default(self):
        program = _parametric_program(5, n_qubits=3)
        params = jnp.array([0.3, 1.1, 0.7, -0.4, 2.0])
        reference = PureStateVectorSimulator(program).compute(params)
        single = PureStateVectorSimulator(program, evolution_dtype=jnp.complex64).compute(params)
        assert reference.data.dtype == jnp.result_type(complex)
        assert single.data.dtype == jnp.complex64
        np.testing.assert_allclose(np.asarray(single.matrix), np.asarray(reference.matrix), atol=1e-6)

    def test_initial_state_is_cast(self):
        program = _parametric_program(2, n_qubits=2)
        params = jnp.array([0.3, 1.1])
        sim = PureStateVectorSimulator(program, evolution_dtype=jnp.complex64)
        start = PureStateVectorSimulator(Program(H(0), CNOT(0, 1))).compute()
        assert start.data.dtype == jnp.result_type(complex)
        out = sim.compute(params, initial_state=start)
        assert out.data.dtype == jnp.complex64
        reference = PureStateVectorSimulator(program).compute(params, initial_state=start)
        np.testing.assert_allclose(np.asarray(out.matrix), np.asarray(reference.matrix), atol=1e-6)

    def test_an_empty_program_returns_the_state_at_the_evolution_dtype(self):
        sim = PureStateVectorSimulator(Program(), evolution_dtype=jnp.complex64)
        assert sim.compute().data.dtype == jnp.complex64

    def test_jit_and_grad_in_single_precision(self):
        program = _parametric_program(3)
        params = jnp.array([0.3, 1.1, 0.7])
        single = PureStateVectorSimulator(program, qubits=[0], evolution_dtype=jnp.complex64)
        reference = PureStateVectorSimulator(program, qubits=[0])
        expectation = TestStateVectorJitAndGrad._expectation
        gradient = jax.jit(jax.grad(lambda p: expectation(single, p)))(params)
        np.testing.assert_allclose(
            np.asarray(gradient), np.asarray(jax.grad(lambda p: expectation(reference, p))(params)), atol=1e-5
        )

    def test_the_unitary_stays_at_the_default_precision(self):
        sim = PureStateVectorSimulator(_parametric_program(2), qubits=[0], evolution_dtype=jnp.complex64)
        assert sim.unitary(jnp.array([0.3, 1.1])).matrix.dtype == jnp.result_type(complex)

    def test_a_real_dtype_is_refused(self):
        with pytest.raises(ValueError, match="complex dtype"):
            PureStateVectorSimulator(Program(H(0)), evolution_dtype=jnp.float32)


@pytest.mark.parametrize("num_gates", [1, 2, 3, 4, 5])
def test_the_evolution_scan_handles_any_number_of_operations(num_gates):
    """The scan runs two operations per iteration; an odd count leaves one over."""
    program = Program(Declare("theta", "REAL", num_gates))
    for i in range(num_gates):
        # Alternate qubits so neighbouring gates do not merge into one operation.
        program += (RX, RY)[i % 2](MemoryReference("theta", i), i % 2)
    params = jnp.linspace(0.2, 1.4, num_gates)
    sim = PureStateVectorSimulator(program, max_subsystem_size=0)
    assert len(sim.plan.groups) == num_gates
    expected = np.asarray(sim.unitary(params).matrix)[:, 0]
    np.testing.assert_allclose(np.asarray(sim.compute(params).matrix), expected, atol=1e-12)
    rho = DensityMatrixSimulator(program, max_subsystem_size=0).compute(params)
    np.testing.assert_allclose(np.asarray(rho.matrix), np.outer(expected, expected.conj()), atol=1e-12)


class TestDensityMatrixJitAndGrad:
    @pytest.fixture
    def sim(self):
        return DensityMatrixSimulator(_parametric_program(3), qubits=[0])

    @staticmethod
    def _expectation(sim, params):
        rho = sim.compute(params).matrix
        return jnp.real(jnp.trace(rho @ _z_on_first_qubit(sim.dims)))

    def test_a_single_precision_initial_state_is_cast(self, sim):
        """It used to fail inside the scan, whose carry changed dtype after one operation."""
        params = jnp.array([0.3, 1.1, 0.7])
        start = qx.DensityMatrix.from_matrix(jnp.array([[0.25, 0], [0, 0.75]], dtype=jnp.complex64), sim.dims)
        out = sim.compute(params, initial_state=start)
        assert out.data.dtype == jnp.result_type(complex)
        reference = sim.compute(
            params, initial_state=qx.DensityMatrix.from_matrix(start.matrix.astype(complex), sim.dims)
        )
        np.testing.assert_allclose(np.asarray(out.matrix), np.asarray(reference.matrix), atol=1e-12)

    def test_jit_matches_eager(self, sim):
        params = jnp.array([0.3, 1.1, 0.7])
        np.testing.assert_allclose(
            np.asarray(jax.jit(sim.compute)(params).matrix), np.asarray(sim.compute(params).matrix), atol=1e-12
        )

    @pytest.mark.parametrize("index", [0, 1, 2])
    def test_grad_matches_finite_difference(self, sim, index):
        params = jnp.array([0.3, 1.1, 0.7])

        def fn(p):
            return self._expectation(sim, p)

        analytic = np.asarray(jax.grad(fn)(params))[index]
        assert analytic == pytest.approx(float(_central_difference(fn, params, index)), abs=_FD_TOL)

    def test_grad_of_analytically_known_expectation(self):
        sim = DensityMatrixSimulator(_parametric_program(1), qubits=[0])

        def fn(p):
            return self._expectation(sim, p)

        for theta in (0.0, 0.4, 1.3):
            assert float(fn(jnp.array([theta]))) == pytest.approx(np.cos(theta), abs=1e-9)
            assert float(jax.grad(fn)(jnp.array([theta]))[0]) == pytest.approx(-np.sin(theta), abs=1e-9)

    def test_grad_survives_a_noise_model(self):
        """A gradient must flow through a noisy (non-unitary) operation.

        The noise sits on a *literal-angle* gate downstream of the parametric one, because a
        channel cannot currently be attached to a runtime-parametric gate at all -- see
        :meth:`test_noise_model_does_not_apply_to_parametric_gates`.

        Depolarizing with constant p scales the Bloch vector by p, so <Z> and hence its
        derivative are both scaled by exactly p.
        """
        shrink = 0.8
        program = Program(Declare("theta", "REAL", 1), RY(MemoryReference("theta", 0), 0), X(0))
        noiseless = DensityMatrixSimulator(program, qubits=[0])
        noisy = DensityMatrixSimulator(
            program,
            qubits=[0],
            noise_model=NoiseModel.from_channels([Channel.from_depolarizing_constant(X(0), shrink)]),
        )

        def fn(sim):
            return lambda p: self._expectation(sim, p)

        params = jnp.array([0.7])
        clean_grad = float(jax.grad(fn(noiseless))(params)[0])
        noisy_grad = float(jax.grad(fn(noisy))(params)[0])
        assert noisy_grad == pytest.approx(float(_central_difference(fn(noisy), params, 0)), abs=_FD_TOL)
        assert noisy_grad == pytest.approx(shrink * clean_grad, abs=1e-6)
        assert abs(noisy_grad) < abs(clean_grad), "noise must damp the gradient"

    def test_noise_model_does_not_apply_to_parametric_gates(self):
        """Noise on a runtime-parametric gate is intentionally unsupported.

        Channels are keyed by instruction, and a program's parametric instruction is
        ``RX(theta[0]) 0`` -- not equal to any concrete ``RX(angle) 0``. A channel also cannot be
        *built* from the symbolic gate, since resolving its ideal unitary needs a number. A noise
        model passed alongside a parametric program is therefore inert for that gate.

        This is a deliberate design decision, not a gap to be closed. On real hardware the only
        genuinely continuous gate is ``RZ``, which is virtual -- implemented as a frame change
        with no pulse and hence no duration and no noise. Every other nominally parametric gate
        (``RX``, ``RY``, two-qubit rotations) is calibrated at a fixed set of angles in practice,
        so its noise is naturally described by a channel keyed on that concrete instruction.

        The test pins the behaviour so a future change to it is a considered one.
        """
        program = Program(Declare("theta", "REAL", 1), RX(MemoryReference("theta", 0), 0))
        symbolic = program.instructions[-1]
        noise_model = NoiseModel.from_channels([Channel.from_depolarizing_constant(RX(0.6, 0), 0.8)])

        # The concrete channel does not match the symbolic instruction...
        assert noise_model.get_channel(symbolic) is None
        # ...so the noisy and noiseless simulations coincide.
        params = jnp.array([0.6])
        noisy = np.asarray(DensityMatrixSimulator(program, qubits=[0], noise_model=noise_model).compute(params).matrix)
        clean = np.asarray(DensityMatrixSimulator(program, qubits=[0]).compute(params).matrix)
        np.testing.assert_allclose(noisy, clean, atol=1e-12)
        # ...and building a channel from the symbolic gate is not possible either.
        with pytest.raises(ValueError, match="Cannot evaluate expression"):
            Channel.from_depolarizing_constant(symbolic, 0.8)

    def test_grad_through_measurement_dephasing(self):
        """MEASURE is a dephasing superop, so it must stay differentiable."""
        from pyquil.gates import MEASURE

        program = Program(Declare("theta", "REAL", 1), RY(MemoryReference("theta", 0), 0), MEASURE(0, None))
        sim = DensityMatrixSimulator(program, qubits=[0])

        def fn(p):
            return self._expectation(sim, p)

        params = jnp.array([0.7])
        # Populations survive dephasing, so <Z> is still cos(theta).
        assert float(fn(params)) == pytest.approx(np.cos(0.7), abs=1e-9)
        assert float(jax.grad(fn)(params)[0]) == pytest.approx(-np.sin(0.7), abs=1e-7)

    def test_grad_through_multi_qubit_noisy_program(self):
        program = _parametric_program(4, n_qubits=2)
        sim = DensityMatrixSimulator(
            program,
            qubits=[0, 1],
            noise_model=NoiseModel.from_channels([Channel.from_depolarizing_constant(CNOT(0, 1), 0.9)]),
        )
        params = jnp.array([0.3, 1.1, 0.7, 0.2])

        def fn(p):
            return self._expectation(sim, p)

        analytic = np.asarray(jax.grad(fn)(params))
        for index in range(params.size):
            assert analytic[index] == pytest.approx(float(_central_difference(fn, params, index)), abs=_FD_TOL)

    def test_vmap_over_parameter_batch(self):
        sim = DensityMatrixSimulator(_parametric_program(1), qubits=[0])
        batch = jnp.array([[0.1], [0.5], [1.2]])
        batched = jax.vmap(lambda p: sim.compute(p).matrix)(batch)
        for i, theta in enumerate([0.1, 0.5, 1.2]):
            np.testing.assert_allclose(
                np.asarray(batched[i]), np.asarray(sim.compute(jnp.array([theta])).matrix), atol=1e-12
            )

    def test_parameter_free_program_is_jittable(self):
        """The constant-stack fast path must still work under jit."""
        sim = DensityMatrixSimulator(Program(H(0), CNOT(0, 1)), qubits=[0, 1])
        eager = np.asarray(sim.compute().matrix)
        np.testing.assert_allclose(np.asarray(jax.jit(sim.compute)().matrix), eager, atol=1e-12)
        # And repeated calls (which reuse the cached stack) stay correct.
        np.testing.assert_allclose(np.asarray(sim.compute().matrix), eager, atol=1e-12)


# ══════════════════════════════════════════════════════════
# Parameter layout: one slot per distinct memory reference
# ══════════════════════════════════════════════════════════


def _z_expectation(sim, params):
    psi = sim.compute(params).matrix.reshape(-1)
    return jnp.real(jnp.vdot(psi, _z_on_first_qubit(sim.dims) @ psi))


def _shared_reference_program():
    """``RX(theta[0]) 0; RY(theta[0]) 0``: one memory reference read by two gates."""
    theta0 = MemoryReference("theta", 0)
    return Program(Declare("theta", "REAL", 2), RX(theta0, 0), RY(theta0, 0))


class TestParameterLayout:
    def test_shared_reference_uses_one_slot(self):
        sim = PureStateVectorSimulator(_shared_reference_program())
        assert sim.parameters == (("theta", 0),)
        assert sim.num_parameters == 1
        assert sim.parameter_index("theta", 0) == 0

    def test_parameter_index_reports_unknown_references(self):
        sim = PureStateVectorSimulator(_shared_reference_program())
        with pytest.raises(KeyError, match=r"theta\[1\] is not a parameter of this program"):
            sim.parameter_index("theta", 1)

    def test_slots_follow_first_use_not_declaration(self):
        program = Program(
            Declare("theta", "REAL", 2),
            Declare("phi", "REAL", 1),
            RX(MemoryReference("theta", 1), 0),
            RZ(MemoryReference("phi", 0), 0),
            RY(MemoryReference("theta", 0), 0),
        )
        sim = PureStateVectorSimulator(program)
        assert sim.parameters == (("theta", 1), ("phi", 0), ("theta", 0))
        assert sim.parameter_index("phi") == 1
        params = sim.linearize({"theta": [0.1, 0.2], "phi": [0.3]})
        np.testing.assert_allclose(np.asarray(params), [0.2, 0.3, 0.1])

    def test_shared_slot_gradient_is_the_total_derivative(self):
        """One slot feeding two gates yields d/dθ f(θ, θ) = ∂₁f + ∂₂f without manual summing."""
        shared = PureStateVectorSimulator(_shared_reference_program())
        split = PureStateVectorSimulator(
            Program(Declare("theta", "REAL", 2), RX(MemoryReference("theta", 0), 0), RY(MemoryReference("theta", 1), 0))
        )
        theta = 0.7
        np.testing.assert_allclose(
            np.asarray(shared.compute(jnp.array([theta])).matrix),
            np.asarray(split.compute(jnp.array([theta, theta])).matrix),
            atol=1e-12,
        )
        total = jax.grad(lambda p: _z_expectation(shared, p))(jnp.array([theta]))
        partials = jax.grad(lambda p: _z_expectation(split, p))(jnp.array([theta, theta]))
        assert float(total[0]) == pytest.approx(float(partials.sum()), abs=1e-10)

    def test_linearize_is_a_gather_over_the_memory_map(self):
        """``linearize`` can be jitted and differentiated through, so memory maps are first-class."""
        sim = PureStateVectorSimulator(_parametric_program(2), qubits=[0])
        theta = jnp.array([0.3, 1.1])

        def fn(t):
            return _z_expectation(sim, sim.linearize({"theta": t}))

        np.testing.assert_allclose(
            np.asarray(jax.jit(sim.linearize)({"theta": theta})), np.asarray(sim.linearize({"theta": theta}))
        )
        through_map = np.asarray(jax.grad(fn)(theta))
        direct = np.asarray(jax.grad(lambda p: _z_expectation(sim, p))(theta))
        np.testing.assert_allclose(through_map, direct, atol=1e-10)

    def test_linearize_reports_missing_and_short_regions(self):
        sim = PureStateVectorSimulator(_parametric_program(2), qubits=[0])
        with pytest.raises(KeyError, match="no region 'theta'"):
            sim.linearize({})
        with pytest.raises(ValueError, match=r"reads theta\[1\]"):
            sim.linearize({"theta": [0.1]})

    def test_parameter_free_program_has_an_empty_layout(self):
        sim = PureStateVectorSimulator(Program(H(0)))
        assert sim.parameters == ()
        assert sim.linearize({}).shape == (0,)


class TestAbstractInterface:
    def test_bases_cannot_be_instantiated(self):
        from pyquil.simulation._simulator import ProgramSimulator, _DifferentiableSimulator

        with pytest.raises(TypeError, match="abstract"):
            ProgramSimulator(Program(X(0)))  # type: ignore[abstract]
        with pytest.raises(TypeError, match="abstract"):
            _DifferentiableSimulator(Program(X(0)))  # type: ignore[abstract]
