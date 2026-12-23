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
"""Program simulators backed by quax.

.. warning::
    **Experimental.**  This module is deliberately private (``pyquil.simulation._simulator``)
    and its API is not stable: names, signatures and return types may change in any release
    before pyQuil 5.  It is published so the simulators can be exercised in real work and the
    design settled against that experience.

All simulators share the preprocessing in :class:`ProgramSimulator` (expansion, dimension
inference, ``linearize``/``resolve``/``compress``).  Two families build on it:

* The **differentiable** family (:class:`_DifferentiableSimulator`) — jit/grad-friendly
  evolution of a compressed ``Unitary``/``SuperOp`` stack, with measurements collapsed to
  dephasing SuperOps: :class:`PureStateVectorSimulator` for gate-only programs and
  :class:`DensityMatrixSimulator` for any program, optionally with noise.
* The **trajectory** simulator (:class:`TrajectorySimulator`) — Monte-Carlo sampling of pure
  state vectors, with measurements kept as sampled instruments.

The ``compute`` method is the main entry point.  For the differentiable family it can be
passed directly to ``jax.jit`` or ``jax.grad``, and returns a quax state on which any quax
metric can be evaluated inside the same transformation::

    sim = DensityMatrixSimulator(program, noise_model=noise_model)
    loss = lambda params: 1 - qx.fidelity(target, sim.compute(params))
    jax.grad(loss)(sim.linearize(memory_map))

For the trajectory simulator it takes a PRNG key as well and returns the sampled measurement
outcomes alongside the state; ``sample`` returns outcomes alone, in batches.  That simulator is
``jit``-traceable but not differentiable (``jax.grad`` raises), the sampled Kraus index being a
discrete choice.

Both share the preprocessing pipeline ``resolve`` → ``compress`` → ``adapt``, which
``operations(params)`` runs end to end.

.. warning::
    **Qubit ordering is big-endian here, unlike the rest of pyQuil.**  The first entry of
    the simulator's ``qubits`` list is the *most* significant subsystem of the returned
    state, so for ``qubits=[0, 1]`` the program ``X 0`` yields the basis state ``|10>``
    (index 2).  Every other simulator in pyQuil -- :class:`~pyquil.api.WavefunctionSimulator`,
    :class:`~pyquil.simulation.ReferenceWavefunctionSimulator`, the QVM -- is little-endian,
    where qubit 0 is the least significant bit and ``X 0`` gives ``|01>`` (index 1).

    This is a deliberate departure: tying subsystem order to the ``qubits`` list makes the
    state's axes read in the same order the register is written, which removes a persistent
    source of confusion when working with multi-qudit registers.  It does mean amplitudes
    must be reversed to compare against pyQuil's other simulators or against QVM readout
    bit order.
"""

from __future__ import annotations

import math
import secrets
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import partial, reduce
from typing import Any, ClassVar, Generic, NamedTuple, TypeAlias, TypeVar, cast, final

import jax
import jax.numpy as jnp
import numpy as np
import quax as qx
from jax import Array

from pyquil.api import MemoryMap
from pyquil.noise._noise_model import NoiseModelLike
from pyquil.quil import Program
from pyquil.quilbase import Measurement, Reset, ResetQubit
from pyquil.simulation._circuit import Circuit, CircuitOp, Group, MergePlan, Placement
from pyquil.simulation._resolver import (
    ExpandedOp,
    ParameterExpression,
    ParameterRef,
    ParametricGate,
    Resolution,
    resolve_program,
)

#: The state a differentiable simulator evolves.
StateT = TypeVar("StateT", qx.StateVector, qx.DensityMatrix)


# ══════════════════════════════════════════════════════════
# Base class
# ══════════════════════════════════════════════════════════


def _warn_if_matmul_precision_reduced() -> None:
    """Warn when an accelerator backend would run matrix products at reduced precision.

    On GPUs and TPUs JAX defaults to fast, reduced-precision matrix multiplication (TF32 or
    bfloat16 passes) unless ``jax_default_matmul_precision`` is ``"highest"``.  That is a poor
    fit for simulating quantum circuits, where errors compound over every operator applied.
    CPUs always multiply at full precision, so the flag is irrelevant there.
    """
    if jax.default_backend() == "cpu":
        return
    # JAX defines its flags dynamically, so they are read through ``config.values``: attribute
    # access works at runtime but is invisible to type checkers.
    precision = jax.config.values["jax_default_matmul_precision"]
    if precision in ("highest", "float32"):
        return
    warnings.warn(
        f"JAX's default matmul precision is {precision!r} on the {jax.default_backend()!r} backend, which "
        "lets matrix products run at reduced (TF32/bfloat16) precision. Set "
        "jax.config.update('jax_default_matmul_precision', 'highest') (or JAX_DEFAULT_MATMUL_PRECISION=highest) "
        "before simulating.",
        stacklevel=3,
    )


class ProgramSimulator(ABC):
    """Shared preprocessing base for program simulators.

    Handles what every simulator does with a program before evolving anything: expanding it
    into operators, ordering the register, inferring qudit dimensions, laying out the runtime
    parameters, and planning which operators to merge.  Concrete simulators add the evolution
    itself through :meth:`compute`.

    A simulator is constructed **from a program** rather than called on one, because the
    expensive work — analysing the program and compiling the evolution — depends only on the
    program and noise model, not on the parameter values.  Doing it once lets a parameter
    sweep, a gradient or a batch of trajectories reuse it.

    Instances are immutable after construction.
    """

    #: Operations a state-evolution scan runs per iteration.  ``lax.scan`` copies its carry, the
    #: state, once per iteration: a pass over the state, which is what applying an operation should
    #: cost.  Two operations per iteration share that copy.  More gain nothing further and compile
    #: more slowly.
    _SCAN_UNROLL: ClassVar[int] = 2

    # Style note: explicit ``__init__`` rather than the frozen dataclass + ``cached_property``
    # pattern of pyQuil's noise code, because the derived JAX values (operator stacks, compiled
    # kernels) must be materialised outside any ``jax.jit`` trace.  Do not mix the two styles.
    def __init__(
        self,
        program: Program,
        qubits: Sequence[int] | None = None,
        *,
        noise_model: NoiseModelLike | None = None,
        max_subsystem_size: int = 2,
    ) -> None:
        """Expand *program* and plan its compressed operator stack.

        :param program: The Quil program to simulate. May contain ``DEFGATE`` and
            ``DEFCIRCUIT`` definitions, which are expanded.
        :param qubits: The register order: the state's subsystems follow this list, most
            significant first. Defaults to the program's qubits in ascending order. If provided,
            it must contain exactly the qubits the program acts on.
        :param noise_model: Optional noise model. Channels are looked up per instruction;
            instructions with no channel are simulated ideally.
        :param max_subsystem_size: Largest number of qudits the compressor may merge
            adjacent operations onto. Larger values mean fewer, bigger operators: usually
            faster to run and slower to compile. It does not change the simulated channel,
            the state, or the distribution of measurement outcomes. (For a trajectory
            simulator it does change which *unravelling* those outcomes are sampled from;
            see the architecture guide.)
        :raises ValueError: If ``qubits`` contains duplicates or is not exactly the program's
            qubit set, or if the program contains an instruction the simulator does not
            support.
        """
        _warn_if_matmul_precision_reduced()
        self._validate(program)
        self.qubits: tuple[int, ...] = self._register(program, qubits)

        # Expand the program into operators, inferring register dimensions.  Expansion is
        # backend-agnostic: a MEASURE always arrives as a QuantumInstrument, and a backend that
        # does not branch on outcomes collapses it in ``_prepare_ops``.
        resolution = resolve_program(program, noise_model, list(self.qubits))
        resolution = replace(resolution, ops=self._prepare_ops(resolution.ops, resolution.subsystems))
        self._validate_ops(resolution.ops, resolution.subsystems)
        self._resolution = resolution
        self.dims: tuple[int, ...] = resolution.dims

        # Parameter layout: one slot per distinct memory reference, in slot order.
        self.parameters: tuple[ParameterRef, ...] = resolution.parameters
        self._slot_of: dict[ParameterRef, int] = {ref: i for i, ref in enumerate(self.parameters)}
        self._region_gathers: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name in dict.fromkeys(region for region, _ in self.parameters):
            pairs = [(slot, offset) for slot, (region, offset) in enumerate(self.parameters) if region == name]
            slots, offsets = zip(*pairs, strict=True)
            self._region_gathers[name] = (np.asarray(slots, dtype=np.int32), np.asarray(offsets, dtype=np.int32))

        # A surviving instrument has to stay addressable.  Fusing one into a neighbour would
        # preserve the circuit's overall channel, so the convexity check alone permits it --
        # but the outcome would no longer be observable.  A backend that collapsed its
        # instruments in ``_prepare_ops`` therefore has nothing atomic, and its measurements
        # merge like any other channel; one that kept them gets them pinned.
        atomic = tuple(i for i, op in enumerate(resolution.ops) if isinstance(op, qx.QuantumInstrument))

        # Merge planning is purely structural -- it needs the subsystems and nothing else.  The
        # plan is data: the vectorized stack builder reads its groups without ever
        # materialising a resolved operator.
        self.plan: MergePlan = MergePlan.greedy(resolution.subsystems, max_subsystem_size, atomic=atomic)

    @staticmethod
    def _register(program: Program, qubits: Sequence[int] | None) -> tuple[int, ...]:
        """Validate ``qubits`` against the program and return the register order."""
        program_qubits = set(program.get_qubit_indices())
        if qubits is None:
            return tuple(sorted(program_qubits))
        register = tuple(int(q) for q in qubits)
        if len(set(register)) != len(register):
            duplicates = sorted({q for q in register if register.count(q) > 1})
            raise ValueError(
                f"qubits contains duplicate entries {duplicates}: {list(register)}. Each qubit must "
                "appear exactly once, since the list defines the register's subsystems."
            )
        if set(register) != program_qubits:
            extra = sorted(set(register) - program_qubits)
            missing = sorted(program_qubits - set(register))
            raise ValueError(
                f"qubits must be exactly the qubits the program acts on, {sorted(program_qubits)}, in the "
                f"desired order; got {list(register)}"
                + (f" (not in the program: {extra})" if extra else "")
                + (f" (missing: {missing})" if missing else "")
                + "."
            )
        return register

    # -- hooks for subclasses -----------------------------

    def _validate(self, program: Program) -> None:  # noqa: B027 -- optional hook, not abstract
        """Reject unsupported top-level instructions before expansion.

        The default accepts everything :func:`~pyquil.simulation._resolver.expand_program`
        accepts.  Override to narrow, e.g. a unitary-only backend rejecting ``MEASURE``.
        """

    def _prepare_ops(
        self, ops: tuple[ExpandedOp, ...], subsystems: tuple[tuple[int, ...], ...]
    ) -> tuple[ExpandedOp, ...]:
        """Adapt the expanded operators to what this backend evolves.

        The default keeps them as expanded, which retains a ``MEASURE`` as a sampleable
        ``QuantumInstrument``.  Override to convert; see
        :meth:`_DifferentiableSimulator._prepare_ops`.  The returned tuple must have one entry
        per input operation, so that ``subsystems`` still lines up with it.

        :param ops: The expanded operators, in program order.
        :param subsystems: The register indices each operator acts on.
        """
        return ops

    def _validate_ops(  # noqa: B027 -- optional hook, not abstract
        self, ops: tuple[ExpandedOp, ...], subsystems: tuple[tuple[int, ...], ...]
    ) -> None:
        """Reject expanded operators this backend cannot evolve.

        Runs after :meth:`_prepare_ops` and before any stack is built, so a backend can check
        the *expanded* program -- which is where a ``MEASURE`` hidden in a ``DEFCIRCUIT`` body
        or a channel contributed by a noise model first becomes visible.  The default accepts
        everything.
        """

    # -- abstract interface -------------------------------

    @abstractmethod
    def compute(self, params: Array | None = None, **kwargs: Any) -> Any:
        """Compute the simulation result.

        :param params: Flat parameter vector from :meth:`linearize`; omit for a
            parameter-free program.
        :param kwargs: Backend-specific options.
        :return: The simulated result (a state vector, density matrix, ...).
        """

    # -- final public pipeline ----------------------------

    @property
    def num_parameters(self) -> int:
        """The length of the parameter vector :meth:`compute` expects."""
        return len(self.parameters)

    @final
    def parameter_index(self, name: str, offset: int = 0) -> int:
        """Return the slot of memory reference ``name[offset]`` in the parameter vector.

        Use this to read the component of a gradient that belongs to a given ``DECLARE``
        entry::

            grad = jax.grad(loss)(params)
            d_theta0 = grad[sim.parameter_index("theta", 0)]

        :param name: The memory region, as declared.
        :param offset: The index within the region.
        :return: The slot index.
        :raises KeyError: If the program's gates never read ``name[offset]``.
        """
        try:
            return self._slot_of[(name, offset)]
        except KeyError:
            known = ", ".join(f"{n}[{o}]" for n, o in self.parameters) or "none"
            raise KeyError(
                f"{name}[{offset}] is not a parameter of this program; its parameters are: {known}."
            ) from None

    @final
    def linearize(self, memory_map: MemoryMap) -> Array:
        """Convert a memory map to the flat parameter vector.

        The vector has one slot per distinct memory reference the program's gates read, in
        the order of :attr:`parameters`.  The conversion is differentiable, so a loss can be
        differentiated with respect to the declared memory directly::

            jax.grad(lambda theta: loss(sim.compute(sim.linearize({"theta": theta}))))(theta)

        :param memory_map: Values for each declared memory region, as passed to the QVM.
        :return: A flat ``float`` vector with one entry per parameter slot.
        :raises KeyError: If a region the program reads is missing from ``memory_map``.
        :raises ValueError: If a region is too short for an offset the program reads.
        """
        values = jnp.zeros(len(self.parameters), dtype=float)
        for name, (slots, offsets) in self._region_gathers.items():
            if name not in memory_map:
                raise KeyError(f"memory_map has no region {name!r}; this program reads {sorted(self._region_gathers)}.")
            region = jnp.asarray(memory_map[name], dtype=float)
            if region.ndim != 1 or region.shape[0] <= int(offsets.max()):
                raise ValueError(
                    f"Region {name!r} has shape {tuple(region.shape)} but the program reads "
                    f"{name}[{int(offsets.max())}]."
                )
            values = values.at[slots].set(region[offsets])
        return values

    @final
    def _default_params(self, params: Array | None) -> Array:
        """Return *params*, validated against the program's parameter count.

        Lets callers omit ``params`` for parameter-free programs. Anything else -- a
        parametric program called with no vector, or a vector of the wrong length -- is a
        caller error, and is reported as one: the underlying ``jax`` indexing would
        otherwise fail with an opaque gather-out-of-range message, or silently ignore
        trailing values.

        :raises ValueError: If ``params`` has the wrong length, or is omitted for a
            program that takes parameters.
        """
        n = self.num_parameters
        if params is None:
            if n:
                raise ValueError(
                    f"This program has {n} parameter(s); params cannot be omitted. "
                    "Build the vector with linearize(memory_map)."
                )
            return jnp.array([], dtype=float)

        params = jnp.asarray(params)
        if params.shape != (n,):
            raise ValueError(
                f"Expected {n} parameter(s) for this program, got shape "
                f"{tuple(params.shape)}. Build the vector with linearize(memory_map)."
            )
        return params

    @final
    def resolve(self, params: Array | None = None) -> Circuit:
        """Resolve parameters into the program's circuit.

        :param params: Flat parameter vector from :meth:`linearize`.  Omit (or pass ``None``)
            for a parameter-free program.
        :return: A :class:`~pyquil.simulation._circuit.Circuit` with one operation per
            expanded operation, in program order.
        """
        return self._resolution.resolve(self._default_params(params))

    @final
    def compress(self, resolved: Circuit) -> Circuit:
        """Merge operations according to :attr:`plan`.

        :param resolved: The circuit from :meth:`resolve`.
        :return: The merged circuit, one operation per plan group, in application order. A
            merged group's subsystem is ascending; an unmerged operation keeps its own
            operand order.
        """
        return self.plan.apply(resolved)

    def adapt(self, compressed: Circuit) -> Circuit:
        """Convert a merged circuit to the representation this backend evolves.

        The default is the identity.  Override to convert; see
        :meth:`TrajectorySimulator.adapt`.  The differentiable family does not override it:
        its compiled path builds superoperators inside the vectorised stack constructor rather
        than by walking a circuit, so a hook here would never run on the path that matters.

        :param compressed: The circuit from :meth:`compress`.
        :return: The circuit in this backend's representation, one operation per input.
        """
        return compressed

    @final
    def operations(self, params: Array | None = None) -> Circuit:
        """Resolve, merge and adapt the program for *params*.

        The whole preprocessing pipeline in one call: :meth:`resolve`, then :meth:`compress`,
        then :meth:`adapt`.

        :param params: Flat parameter vector from :meth:`linearize`.  Omit (or pass ``None``)
            for a parameter-free program.
        :return: The operations this backend evolves, in application order.
        """
        return self.adapt(self.compress(self.resolve(params)))


# ══════════════════════════════════════════════════════════
# Differentiable family base (state-vector / density-matrix)
# ══════════════════════════════════════════════════════════


class _DifferentiableSimulator(ProgramSimulator, Generic[StateT]):
    """Base for the jit/grad-friendly state-vector and density-matrix simulators.

    The merged operators are built as one stack and applied to the initial state in a single
    compiled loop, so compile time depends on the number of distinct gate kinds and subsystem
    shapes rather than on the number of gates.  A concrete simulator supplies only its
    representation: whether operators are unitaries or superoperators (:attr:`_as_superop`),
    the initial state (:meth:`_initial_state`) and how one operator is applied
    (:meth:`_make_branch`).

    A measurement followed by further operations on its qudits is replaced by its total
    channel (:meth:`_prepare_ops`), so it merges with neighbouring operations like any other
    channel.  A *terminal* measurement -- one nothing acts on afterwards -- is held back
    instead: :meth:`compute` applies its total channel last, and the density-matrix backend
    reads the outcome distribution off the pre-measurement state in
    :meth:`DensityMatrixSimulator.outcome_probabilities`.
    """

    def __init__(
        self,
        program: Program,
        qubits: Sequence[int] | None = None,
        *,
        noise_model: NoiseModelLike | None = None,
        max_subsystem_size: int = 2,
        evolution_dtype: Any | None = None,
    ) -> None:
        """Set up the compressed-stack evolution machinery.

        Other arguments are as :meth:`ProgramSimulator.__init__`.

        :param evolution_dtype: Complex dtype the state evolves in.  The operator stack and any
            caller-supplied initial state are cast to it.  ``None`` keeps JAX's default.
        :raises ValueError: If ``evolution_dtype`` is not a complex dtype.
        """
        super().__init__(program, qubits, noise_model=noise_model, max_subsystem_size=max_subsystem_size)
        self.evolution_dtype = _complex_dtype(evolution_dtype)

        # The merge structure depends only on the subsystems (not on parameter values), so
        # the base subsystems can be read straight off the plan -- no ``resolve``/``compress``
        # probe is required.
        self.bases: tuple[tuple[int, ...], ...] = self.plan.bases
        self.base_dims: tuple[tuple[int, ...], ...] = tuple(tuple(self.dims[q] for q in base) for base in self.bases)
        self.base_total_dim: tuple[int, ...] = tuple(math.prod(d) for d in self.base_dims)
        self.d_max: int = max(self.base_total_dim, default=1)
        self._idx_arr = jnp.asarray(self.plan.op_index, dtype=jnp.int32)

        # Vectorized gate construction (vmap per gate type) followed by a segmented matmul
        # fold for compression.  This gives both fast compilation (small traced graph) and
        # fast runtime (compressed op count in the state-evolution scan).
        self._build_stack: Callable[[Array], Array] = _build_vectorized_operator_constructor(
            self._resolution.ops,
            self._resolution.subsystems,
            self.plan.groups,
            self.dims,
            self.d_max,
            as_superop=self._as_superop,
        )

        # One switch branch per distinct base subsystem.  The base owns the table; the
        # concrete class only says how one branch rebuilds and applies its operator.
        self._branches: tuple[Callable[[Array, StateT], StateT], ...] = tuple(
            self._make_branch(base, base_dims, total_dim)
            for base, base_dims, total_dim in zip(self.bases, self.base_dims, self.base_total_dim, strict=True)
        )
        self._state0: StateT = self._initial_state()

    # -- abstract representation --------------------------

    @property
    @abstractmethod
    def _as_superop(self) -> bool:
        """Whether the stack holds superoperators (density matrix) or unitaries (state vector)."""

    @abstractmethod
    def _initial_state(self) -> StateT:
        """Return the all-zeros state on :attr:`dims`, in this backend's representation."""

    @abstractmethod
    def _make_branch(
        self, base: tuple[int, ...], base_dims: tuple[int, ...], total_dim: int
    ) -> Callable[[Array, StateT], StateT]:
        """Return the switch branch for one base subsystem.

        The branch receives one row of the fused stack -- a ``(width, width)`` matrix padded
        beyond ``total_dim`` (or ``total_dim ** 2`` for superoperators) -- and the current
        state, and returns the evolved state.

        :param base: Register indices the branch's operators act on.
        :param base_dims: Their per-qudit dimensions.
        :param total_dim: Their total Hilbert-space dimension.
        """

    # -- final implementation -----------------------------

    @final
    def _prepare_ops(
        self, ops: tuple[ExpandedOp, ...], subsystems: tuple[tuple[int, ...], ...]
    ) -> tuple[ExpandedOp, ...]:
        """Collapse mid-circuit measurements to their total channel; hold terminal ones back.

        This family evolves the state deterministically, so a measurement whose qudits are
        acted on again later can only enter as the dephasing channel obtained by summing over
        its outcomes.  A terminal measurement -- one whose qudits nothing touches afterwards --
        is taken out of the operator stack (its slot becomes the identity, which the merge plan
        absorbs) and remembered in ``_terminal``.  :meth:`compute` applies its total channel
        after the stack, so the returned state is the same outcome-averaged state either way,
        while :meth:`DensityMatrixSimulator.outcome_probabilities` can still read the joint
        outcome distribution off the state just before the measurements.
        """
        prepared = list(ops)
        terminal: list[tuple[int, qx.QuantumInstrument, tuple[int, ...]]] = []
        for index, (op, subsystem) in enumerate(zip(ops, subsystems, strict=True)):
            if not isinstance(op, qx.QuantumInstrument):
                continue
            touched_later = any(set(subsystem) & set(later) for later in subsystems[index + 1 :])
            if touched_later:
                prepared[index] = qx.to_superop(op.total_channel())
            else:
                terminal.append((index, op, subsystem))
                in_dims = op.dims[1]
                identity = jnp.eye(math.prod(in_dims), dtype=complex)
                prepared[index] = qx.to_superop(qx.Unitary.from_matrix(identity, (in_dims, in_dims)))
        self._terminal: tuple[tuple[int, qx.QuantumInstrument, tuple[int, ...]], ...] = tuple(terminal)
        self._terminal_channels: tuple[tuple[qx.SuperOp, tuple[int, ...]], ...] = tuple(
            (qx.to_superop(op.total_channel()), subsystem) for _, op, subsystem in terminal
        )
        return tuple(prepared)

    @final
    def _pre_measurement_state(self, params: Array | None, initial_state: StateT | None = None) -> StateT:
        """Evolve the initial state through the operator stack, terminal measurements excluded."""
        state = self._state0 if initial_state is None else self._validated_initial_state(initial_state)
        if state.data.dtype != self.evolution_dtype:
            state = type(state)(data=state.data.astype(self.evolution_dtype), num_qubits=state.num_qubits)
        # No operations (e.g. empty program): the initial state is the result, and
        # ``lax.switch`` cannot be given zero branches.
        if not self._branches:
            return state
        op_stack = self._build_stack(self._default_params(params)).astype(self.evolution_dtype)
        return self._apply(state, op_stack)

    @final
    def _validated_initial_state(self, state: StateT) -> StateT:
        """Check that a caller-supplied initial state is this simulator's representation and shape.

        A mismatched state would otherwise fail deep inside the scan with an opaque shape error,
        or -- worse, for a state vector handed to the density-matrix backend -- broadcast silently.
        """
        if not isinstance(state, type(self._state0)):
            raise TypeError(
                f"initial_state must be a {type(self._state0).__name__} for {type(self).__name__}, "
                f"not a {type(state).__name__}."
            )
        if tuple(state.dims) != tuple(self.dims):
            raise ValueError(
                f"initial_state has dims {tuple(state.dims)} but this simulator's register is {tuple(self.dims)}."
            )
        return state

    @final
    def compute(self, params: Array | None = None, initial_state: StateT | None = None) -> StateT:  # type: ignore[override]
        """Compute the final state.

        Builds the merged operators for *params* and applies them to the initial state.  The
        call can be wrapped in ``jax.jit``, ``jax.grad`` or ``jax.vmap``.

        A ``MEASURE`` contributes its total channel, so the returned density matrix is the
        state averaged over measurement outcomes; the outcome distribution itself is available
        from :meth:`DensityMatrixSimulator.outcome_probabilities`.

        :param params: Flat parameter vector from :meth:`linearize`.  Omit (or
            pass ``None``) for a parameter-free program.
        :param initial_state: State to start from, in this simulator's representation and on
            this simulator's ``dims``.  Omit to start from the all-zero register.  This lets a
            circuit be split in two: evolve the shared prefix once, then run the varying tail
            from the state it produced, instead of re-running the prefix for every tail.
        :return: The final state: a ``StateVector`` or a ``DensityMatrix``.
        """
        state = self._pre_measurement_state(params, initial_state)
        for channel, subsystem in self._terminal_channels:
            # Only the density-matrix backend can hold an instrument, so ``state`` is a
            # ``DensityMatrix`` whenever this loop runs.
            state = cast(StateT, qx.targeted_apply_superop(channel, cast(qx.DensityMatrix, state), subsystem))
        return state

    @final
    def _apply(self, state: StateT, op_stack: Array) -> StateT:
        """Apply a stack of operator matrices to *state* via a scan + switch.

        :param state: The state to evolve.
        :param op_stack: Operator matrices, one row per compressed operation, zero-padded
            to a common size and ordered as the plan emits them.
        :return: The evolved state.
        """
        branches = self._branches

        def body(state: StateT, xs: tuple[Array, Array]) -> tuple[StateT, None]:
            op_mat, sidx = xs
            return jax.lax.switch(sidx, branches, op_mat, state), None

        state, _ = jax.lax.scan(body, state, (op_stack, self._idx_arr), unroll=self._SCAN_UNROLL)
        return state


# ══════════════════════════════════════════════════════════
# Vectorized gate construction
# ══════════════════════════════════════════════════════════


def _embed_op_to_group(
    op: CircuitOp,
    target_dims: tuple[int, ...],
    positions: tuple[int, ...],
    width: int,
    *,
    as_superop: bool,
) -> Array:
    """Embed *op* into a merge group, optionally lift to a superoperator, and pad to ``width``.

    :func:`quax.embed` places ``op`` (whose qudits map to ``positions`` within the group) into
    the group Hilbert space ``target_dims``.  With ``as_superop`` the embedded operator is then
    converted with :func:`quax.to_superop`; embedding and lifting commute for a unitary
    (``to_superop`` is a homomorphism), so doing the lift last lets the density-matrix path
    reuse this whole helper unchanged.  The trailing pad to ``width`` — the stack width shared
    by every group, ``d_max`` for unitaries and ``d_max**2`` for superoperators — is plain
    array padding with no quax equivalent.

    This is traceable, so it serves both the eager constant path and the vmapped parametric
    path.
    """
    embedded: CircuitOp = qx.embed(op, target_dims=target_dims, positions=positions)
    if as_superop:
        embedded = qx.to_superop(embedded)
    matrix = embedded.matrix
    return jnp.pad(matrix, [(0, width - size) for size in matrix.shape])


@dataclass
class _GateBatch:
    """A set of gates sharing one constructor, argument layout, and embedding.

    Members differ only in which entries of the parameter vector feed their
    expression-valued arguments, so all of them are built with a single ``jax.vmap``.  This
    keeps the traced graph proportional to the number of distinct gate *kinds*
    rather than the number of gates.

    This is a mutable dataclass on purpose: it is an accumulator that
    :func:`_build_vectorized_operator_constructor` fills while it walks the plan, and it is
    consumed by :meth:`builder` immediately afterwards.
    """

    gate_fn: Callable[..., qx.Operator]
    n_args: int
    #: ``(position, value)`` for each literal argument.
    literal_args: tuple[tuple[int, float | complex], ...]
    #: ``(position, expression)`` for each expression-valued argument.  Every member's
    #: expressions have the same keys, so the first member's serve as the template: they are
    #: evaluated on the narrowed vector of slot values gathered for each member.
    expression_args: tuple[tuple[int, ParameterExpression], ...]
    #: Per-qudit dimensions of the merge group each member embeds into.
    target_dims: tuple[int, ...]
    #: Positions within the group occupied by the gate's qudits.
    group_positions: tuple[int, ...]
    #: Uniform stack width every embedded matrix is padded to.
    width: int
    #: Whether members are lifted to superoperators after embedding.
    as_superop: bool
    #: Sorted-array positions this batch fills, one per member.
    positions: list[int] = field(default_factory=list)
    #: Parameter-vector slots read by each member: the slot indices of its expression
    #: arguments, concatenated in argument order.
    slot_indices: list[list[int]] = field(default_factory=list)

    def builder(self) -> Callable[[Array], Array]:
        """Return ``params -> (n_members, width, width)`` embedded gate matrices."""
        gate_fn, n_args, literal_args, expression_args = (
            self.gate_fn,
            self.n_args,
            self.literal_args,
            self.expression_args,
        )
        target_dims, group_positions = self.target_dims, self.group_positions
        width, as_superop = self.width, self.as_superop
        slot_indices = jnp.asarray(self.slot_indices, dtype=jnp.int32)  # (n_members, n_slots)

        def single(slot_values: Array) -> Array:
            """Build one member's embedded matrix from the slot values it reads, in order."""
            args: list[Any] = [None] * n_args
            for position, value in literal_args:
                args[position] = value
            offset = 0
            for position, expression in expression_args:
                count = len(expression.slot_indices)
                args[position] = expression.evaluate(slot_values[offset : offset + count])
                offset += count
            gate = gate_fn(*args)
            if not isinstance(gate, qx.Unitary):
                gate = qx.Unitary.from_matrix(gate.matrix, gate.dims)
            return _embed_op_to_group(gate, target_dims, group_positions, width, as_superop=as_superop)

        batched = jax.vmap(single)
        return lambda params: batched(params[slot_indices])


def _make_group_fold(group_start: list[int], n_ops: int, width: int) -> Callable[[Array], Array]:
    """Build the per-group matrix-product fold.

    ``fold(raw)`` takes ``(n_ops, width, width)`` embedded matrices laid out in group order and
    returns ``(n_groups, width, width)`` — the ordered matrix product of each group's members.
    Groups are gathered into a padded ``(n_groups, max_size, ...)`` array (short groups padded
    with an identity sentinel) so every group folds under a single ``jax.vmap``.

    The fold is representation-agnostic: composing superoperators is the same left-multiplication
    as composing unitaries, so only ``width`` changes between the two simulators.
    """
    n_groups = len(group_start) - 1
    sizes = np.diff(group_start)
    max_size = int(sizes.max()) if n_groups else 1

    # gather[g, k] = sorted position of group g's k-th gate, or n_ops (the
    # identity sentinel appended in ``fold``) for padding.
    gather = np.full((n_groups, max_size), n_ops, dtype=np.int32)
    for g in range(n_groups):
        gather[g, : sizes[g]] = np.arange(group_start[g], group_start[g + 1])
    gather_jax = jnp.asarray(gather)
    eye = jnp.eye(width, dtype=complex)

    def group_product(mats: Array) -> Array:
        final_mat, _ = jax.lax.scan(lambda acc, m: (m @ acc, None), eye, mats)
        return final_mat

    def fold(raw: Array) -> Array:
        padded = jnp.concatenate([raw, eye[None]], axis=0)[gather_jax]  # (n_groups, max_size, d, d)
        return jax.vmap(group_product)(padded)

    return fold


def _build_vectorized_operator_constructor(
    expanded_ops: tuple[ExpandedOp, ...],
    raw_subsystems: tuple[tuple[int, ...], ...],
    groups: tuple[Group, ...],
    dims: tuple[int, ...],
    d_max: int,
    *,
    as_superop: bool,
) -> Callable[[Array], Array]:
    """Build a JIT-friendly constructor for the compressed operator stack.

    Returns ``build(params) -> (n_groups, width, width)`` with ``width = d_max`` for unitaries
    and ``d_max ** 2`` for superoperators: one matrix per merge group, equal to
    ``compress(resolve(params))`` but assembled so the traced graph scales with the number of
    distinct gate *kinds* rather than the number of gates.  Each operation is embedded into its
    merge group's Hilbert space, then each group's members are folded together via
    :func:`_make_group_fold`.

    This is the single most performance-critical piece of the module, and the reason for its
    complexity is measured rather than assumed.  Building the stack the obvious way — a Python
    comprehension over ``compress(resolve(params))`` — puts one traced operation per *gate* in
    the graph, and XLA compile time grows superlinearly: at 12 qubits x 20 layers that is
    **180 s versus 0.35 s**, a 518x difference (XLA itself prints "Very slow compile?").  The
    density-matrix simulator used the obvious construction until this was generalized, and
    compiled 51x slower than the state-vector one for parametric programs.

    :param expanded_ops: Operators from expansion, one per operation.
    :param raw_subsystems: Each operator's own qubit tuple, in operand order.
    :param groups: The plan's ``(operation indices, subsystem)`` groups, in application order.
    :param dims: Per-qudit dimensions of the whole register.
    :param d_max: Largest group Hilbert-space dimension.
    :param as_superop: Lift every operation to a superoperator (density-matrix evolution).
    """
    n_ops = len(expanded_ops)
    width = d_max * d_max if as_superop else d_max

    # Lay raw ops out in group order: group g occupies sorted positions
    # [group_start[g], group_start[g + 1]).
    sorted_indices: list[int] = []
    group_subsystems: list[tuple[int, ...]] = []  # merge subsystem per sorted position
    group_start: list[int] = [0]
    for nodes, subsystem in groups:
        for nk in nodes:
            sorted_indices.append(nk)
            group_subsystems.append(subsystem)
        group_start.append(len(sorted_indices))

    # Plan how each op's embedded matrix is produced: parametric gates are
    # collected into vmapped batches; constant gates are embedded eagerly.
    batches: dict[tuple, _GateBatch] = {}
    const_positions: list[int] = []
    const_mats: list[Array] = []
    for pos, raw_idx in enumerate(sorted_indices):
        op = expanded_ops[raw_idx]
        op_sub = raw_subsystems[raw_idx]
        grp_sub = group_subsystems[pos]
        # Where the op's qudits sit within the merge group, and the group's dims.
        target_dims = tuple(dims[q] for q in grp_sub)
        group_positions = tuple(grp_sub.index(q) for q in op_sub)
        if isinstance(op, ParametricGate):
            # Key by embedding *type* (op dims + group dims + positions), not
            # physical qubits: embeddings that trace to the same graph share a vmap.
            embed_key = (tuple(dims[q] for q in op_sub), target_dims, group_positions)
            literal_args = tuple(
                (j, arg) for j, arg in enumerate(op.arguments) if not isinstance(arg, ParameterExpression)
            )
            expression_args = tuple(
                (j, arg) for j, arg in enumerate(op.arguments) if isinstance(arg, ParameterExpression)
            )
            # Expressions enter the key by *shape* only, so ``SIN(theta[0])`` and ``SIN(theta[1])``
            # share a batch and differ in the slots they read.
            key = (id(op.gate_fn), literal_args, tuple((j, arg.key) for j, arg in expression_args), embed_key)
            batch = batches.get(key)
            if batch is None:
                batch = _GateBatch(
                    gate_fn=op.gate_fn,
                    n_args=len(op.arguments),
                    literal_args=literal_args,
                    expression_args=expression_args,
                    target_dims=target_dims,
                    group_positions=group_positions,
                    width=width,
                    as_superop=as_superop,
                )
                batches[key] = batch
            batch.positions.append(pos)
            batch.slot_indices.append([slot for _, arg in expression_args for slot in arg.slot_indices])
        else:
            # Constant operations are embedded once, eagerly. In superoperator mode this
            # also covers the non-unitary ops a noise model contributes (channel SuperOps,
            # and instrument total channels): ``qx.embed`` handles them, and ``to_superop``
            # is idempotent, so they need no special case.
            const_positions.append(pos)
            const_mats.append(_embed_op_to_group(op, target_dims, group_positions, width, as_superop=as_superop))

    builders = [(np.asarray(b.positions), b.builder()) for b in batches.values()]
    const_pos_arr = np.asarray(const_positions) if const_positions else None
    const_stack = jnp.stack(const_mats) if const_mats else None

    fold = _make_group_fold(group_start, n_ops, width)

    def build(params: Array) -> Array:
        raw = jnp.zeros((n_ops, width, width), dtype=complex)
        for positions, builder in builders:
            raw = raw.at[positions].set(builder(params))
        if const_stack is not None:
            raw = raw.at[const_pos_arr].set(const_stack)
        return fold(raw)

    return build


# ══════════════════════════════════════════════════════════
# Pure state-vector simulator
# ══════════════════════════════════════════════════════════


class PureStateVectorSimulator(_DifferentiableSimulator[qx.StateVector]):
    """Simulator for gate-only programs (no noise, measurements, or resets).

    All methods are jit- and grad-friendly::

        sim = PureStateVectorSimulator(program)
        params = sim.linearize(memory_map)
        psi = jax.jit(sim.compute)(params)
        U = jax.jit(sim.unitary)(params)
    """

    def __init__(
        self,
        program: Program,
        qubits: Sequence[int] | None = None,
        *,
        max_subsystem_size: int = 2,
        evolution_dtype: Any | None = None,
    ) -> None:
        """Prepare a pure-state simulator for a gate-only program.

        :param program: A Quil program of unitary operations only. Measurements, resets and
            noise channels are rejected -- including ones reached through a ``DEFCIRCUIT``.
            Use :class:`DensityMatrixSimulator` for those.
        :param qubits: Register order; see :meth:`ProgramSimulator.__init__`. Remember the
            ordering is big-endian.
        :param max_subsystem_size: Compressor merge budget; performance only. See
            :meth:`ProgramSimulator.__init__`.
        :param evolution_dtype: Complex dtype the state evolves in, e.g. ``jnp.complex64``, which
            halves the memory of the state. The gates are built and merged at JAX's default
            precision and cast with the state; a caller's ``initial_state`` is cast too.
            :meth:`unitary` is not affected. ``None`` (the default) keeps the JAX default
            throughout.
        :raises ValueError: If the program contains a non-unitary operation, or
            ``evolution_dtype`` is not a complex dtype.
        """
        super().__init__(
            program,
            qubits,
            noise_model=None,
            max_subsystem_size=max_subsystem_size,
            evolution_dtype=evolution_dtype,
        )

    @property
    def _as_superop(self) -> bool:
        return False

    def _validate(self, program: Program) -> None:  # noqa: B027 -- optional hook, not abstract
        for inst in program.instructions:
            if isinstance(inst, Measurement):
                raise ValueError(f"PureStateVectorSimulator does not support measurements.  Found: {inst}")
            if isinstance(inst, (Reset, ResetQubit)):
                raise ValueError(f"PureStateVectorSimulator does not support resets.  Found: {inst}")

    def _validate_ops(self, ops: tuple[ExpandedOp, ...], subsystems: tuple[tuple[int, ...], ...]) -> None:
        """Reject any expanded operation that is not a pure unitary.

        ``_validate`` sees only top-level instructions, so a ``MEASURE`` or ``RESET`` hidden
        in a ``DEFCIRCUIT`` body slips past it and would otherwise surface much later as a
        shape error from the unitary-only vectorized builder. Checking the expanded stack
        catches those, and anything else non-unitary a noise model or future instruction
        type might introduce.
        """
        for op, subsystem in zip(ops, subsystems, strict=True):
            if not isinstance(op, (qx.Unitary, ParametricGate)):
                raise ValueError(
                    f"PureStateVectorSimulator supports unitary operations only, but the "
                    f"expanded program contains a {type(op).__name__} on qubit(s) "
                    f"{list(subsystem)}. Measurements, resets and noise channels require "
                    "DensityMatrixSimulator; note that these may come from a DEFCIRCUIT body."
                )

    def _initial_state(self) -> qx.StateVector:
        return _zero_state_vector(self.dims, (), self.evolution_dtype)

    def _make_branch(
        self, base: tuple[int, ...], base_dims: tuple[int, ...], total_dim: int
    ) -> Callable[[Array, qx.StateVector], qx.StateVector]:
        def branch(op_mat: Array, psi: qx.StateVector) -> qx.StateVector:
            unitary = qx.Unitary.from_matrix(op_mat[:total_dim, :total_dim], (base_dims, base_dims))
            return qx.targeted_apply_unitary(unitary, psi, base)

        return branch

    def unitary(self, params: Array | None = None) -> qx.Unitary:
        """Compute the full program unitary.

        This folds the merged circuit eagerly into one operator on the whole register and is exponentially
        expensive in the register size; it is meant for verification, not simulation.

        :param params: Flat parameter vector from :meth:`linearize`.  Omit (or
            pass ``None``) for a parameter-free program.
        :return: The full unitary matrix.
        """
        circuit = self.compress(self.resolve(self._default_params(params)))
        if circuit.num_ops == 0:
            d = math.prod(self.dims)
            return qx.Unitary.from_matrix(jnp.eye(d, dtype=complex), (self.dims, self.dims))
        return cast(qx.Unitary, circuit.full_operator())


# ══════════════════════════════════════════════════════════
# Density-matrix simulator
# ══════════════════════════════════════════════════════════


class DensityMatrixSimulator(_DifferentiableSimulator[qx.DensityMatrix]):
    """Density-matrix simulator for any program, optionally with noise.

    All methods are jit- and grad-friendly::

        sim = DensityMatrixSimulator(program, noise_model=noise_model)
        params = sim.linearize(memory_map)
        rho = jax.jit(sim.compute)(params)

    :meth:`compute` returns the density matrix averaged over measurement outcomes: a
    ``MEASURE`` enters as its total channel and no classical register is simulated.  The
    outcome statistics of the program's *terminal* measurements -- those nothing acts on
    afterwards, which is where a program normally reads out -- come from
    :meth:`outcome_probabilities`, which includes any readout error the noise model assigns
    to them::

        probs = jax.jit(sim.outcome_probabilities)(params)  # shape (2, 2) for two measured qubits
        probs[1, 0]  # P(qubit A -> 1, qubit B -> 0)

    Arguments are as :meth:`ProgramSimulator.__init__`.
    """

    def __init__(
        self,
        program: Program,
        qubits: Sequence[int] | None = None,
        *,
        noise_model: NoiseModelLike | None = None,
        max_subsystem_size: int = 2,
    ) -> None:
        """Prepare a density-matrix simulator.

        Arguments are as :meth:`ProgramSimulator.__init__`.
        """
        super().__init__(program, qubits, noise_model=noise_model, max_subsystem_size=max_subsystem_size)
        for _, _, subsystem in self._terminal:
            if len(subsystem) != 1:
                raise NotImplementedError(
                    f"A measurement instrument on {len(subsystem)} qudits (register indices {subsystem}) is not "
                    "supported; outcome probabilities are only computed for single-qudit measurements."
                )
        # POVM element of each terminal measurement, ``E[k, b, a] = Tr[S_k(|a><b|)]``, so that
        # ``P(k) = sum_ab E[k, b, a] rho[a, b] = Tr[E_k rho]``.  Built by applying each
        # outcome's map to the matrix units, which needs no Kraus decomposition.
        self._povms: tuple[Array, ...] = tuple(_povm_elements(instrument) for _, instrument, _ in self._terminal)

    @property
    def _as_superop(self) -> bool:
        return True

    def _initial_state(self) -> qx.DensityMatrix:
        return qx.zero_state_matrix(dims=self.dims)

    @property
    def measured_qubits(self) -> tuple[int, ...]:
        """The qubit each axis of :meth:`outcome_probabilities` refers to, in program order."""
        return tuple(self.qubits[subsystem[0]] for _, _, subsystem in self._terminal)

    def outcome_probabilities(
        self, params: Array | None = None, initial_state: qx.DensityMatrix | None = None
    ) -> Array:
        """Compute the joint distribution of the program's terminal measurement outcomes.

        Axis ``j`` of the result runs over the outcomes of the ``j``-th terminal measurement in
        program order, on qubit ``measured_qubits[j]``; ``probs[1, 0]`` is the probability that
        the first measured qubit reads ``1`` and the second ``0``.  Readout error assigned by
        the noise model is included, so on a noiseless ``|0>`` a measurement with 90% readout
        fidelity gives ``[0.9, 0.1]`` even though :meth:`compute` returns ``|0><0|``.

        Only terminal measurements count: a ``MEASURE`` followed by another operation on the
        same qubit is applied as its total channel and does not appear here.  Like
        :meth:`compute`, this is a pure JAX function of ``params``.

        :param params: Flat parameter vector from :meth:`linearize`.  Omit (or pass ``None``)
            for a parameter-free program.
        :param initial_state: Density matrix to start from, as :meth:`compute`.
        :return: Real array of shape ``(n_1, ..., n_m)``, ``n_j`` being the number of outcomes
            of the ``j``-th terminal measurement.  The entries sum to one.
        :raises ValueError: If the program has no terminal measurement.
        """
        if not self._terminal:
            raise ValueError(
                "The program has no terminal measurement to read out. Add a MEASURE that is not followed by "
                "another operation on the same qubit, or use compute() for the state itself."
            )
        rho = self._pre_measurement_state(params, initial_state).matrix
        n = len(self.dims)
        tensor = jnp.reshape(rho, self.dims + self.dims)
        # Label the row axis of qudit q as q and its column axis as n + q; a measured qudit's pair
        # is contracted with its POVM tensor, an unmeasured one is traced out by sharing a label.
        row_labels = list(range(n))
        col_labels = list(range(n, 2 * n))
        operands: list[Any] = []
        outcome_labels: list[int] = []
        for j, ((_, _, subsystem), povm) in enumerate(zip(self._terminal, self._povms, strict=True)):
            (qudit,) = subsystem
            label = 2 * n + j
            outcome_labels.append(label)
            operands += [povm, [label, col_labels[qudit], row_labels[qudit]]]
        measured = {subsystem[0] for _, _, subsystem in self._terminal}
        for qudit in range(n):
            if qudit not in measured:
                col_labels[qudit] = row_labels[qudit]
        probabilities = jnp.einsum(tensor, row_labels + col_labels, *operands, outcome_labels)
        return jnp.real(probabilities)

    def _make_branch(
        self, base: tuple[int, ...], base_dims: tuple[int, ...], total_dim: int
    ) -> Callable[[Array, qx.DensityMatrix], qx.DensityMatrix]:
        width = total_dim * total_dim

        def branch(op_mat: Array, rho: qx.DensityMatrix) -> qx.DensityMatrix:
            superop = qx.SuperOp.from_matrix(op_mat[:width, :width], (base_dims, base_dims))
            return qx.targeted_apply_superop(superop, rho, base)

        return branch


def _povm_elements(instrument: qx.QuantumInstrument) -> Array:
    """Return the POVM elements of *instrument* as an array ``E[k, b, a] = (E_k)_{ba}``.

    ``(E_k)_{ba} = Tr[S_k(|a><b|)]`` for the outcome-``k`` map ``S_k``, so ``Tr[E_k rho]`` is the
    probability of outcome ``k`` on ``rho``.  Each map is applied to the matrix units directly;
    no Kraus decomposition (and hence no eigendecomposition) is involved.
    """
    in_dims = instrument.dims[1]
    d = math.prod(in_dims)
    units = jnp.eye(d * d, dtype=complex).reshape(d * d, d, d)  # unit (a, b) at flat index a * d + b
    elements = []
    for k in range(instrument.num_outcomes):
        superop, _ = instrument.outcome_superop(k)

        def trace_after(unit: Array, superop: qx.SuperOp = superop) -> Array:
            return jnp.trace(
                qx.apply_superop_to_density_matrix(superop, qx.DensityMatrix.from_matrix(unit, in_dims)).matrix
            )

        traces = jax.vmap(trace_after)(units).reshape(d, d)  # traces[a, b] = Tr[S_k(|a><b|)]
        elements.append(traces.T)  # E[b, a]
    return jnp.stack(elements)


# ══════════════════════════════════════════════════════════
# Trajectory simulator
# ══════════════════════════════════════════════════════════


class _SampledTrajectorySimulator(ProgramSimulator):
    """Trajectory sampling, shared by :class:`TrajectorySimulator` and :class:`LeakageSectorTrajectorySimulator`.

    Keeps every ``MEASURE`` as a sampleable ``QuantumInstrument`` (the default
    :meth:`~ProgramSimulator._prepare_ops`), which the merge plan therefore pins as ``atomic``,
    compiles the sampling kernel once, at construction, from the merge plan alone, and runs it
    batched across devices in :meth:`sample`.

    Each register qudit is described by its :class:`quax.Sectors`.  A qudit split into more than
    one sector is carried on its smaller carried space, and a trajectory keeps a classical
    **sector label** for it: an operation on labelled qudits samples from the Kraus set of the
    trajectory's input sector, written by :func:`quax.sector_kraus`, and writes back the output
    sector the sampled operator lands in.  A qudit left whole -- one sector -- carries no label,
    and an operation on such qudits alone is sampled exactly as in a plain trajectory.  Which
    qudits are split is data, fixed at construction: :class:`TrajectorySimulator` leaves every
    qudit whole, and :class:`LeakageSectorTrajectorySimulator` splits qutrits by leakage.
    """

    def __init__(
        self,
        program: Program,
        qubits: Sequence[int] | None = None,
        *,
        noise_model: NoiseModelLike | None = None,
        max_subsystem_size: int = 2,
        evolution_dtype: Any | None = None,
        devices: Sequence[Any] | None = None,
        sectors: Sequence[qx.Sectors] | None = None,
    ) -> None:
        """Prepare the sampling kernel.

        :param sectors: Each register qudit's sectors, in register order; :meth:`_default_sectors`
            when omitted.  The other parameters are as for :class:`TrajectorySimulator`.
        :raises ValueError: If ``evolution_dtype`` is not complex, or *sectors* do not fit the
            register.
        """
        super().__init__(program, qubits, noise_model=noise_model, max_subsystem_size=max_subsystem_size)
        self.evolution_dtype = _complex_dtype(evolution_dtype)
        self._devices = tuple(devices) if devices is not None else tuple(jax.devices())
        given = self._default_sectors(self.dims) if sectors is None else tuple(sectors)
        self._sectors = _check_sectors(given, self.dims)
        self._layout = _KrausStackLayout.from_plan(self.plan, self._resolution.ops, self._sectors)
        self._kernel = _build_trajectory_kernel(self._layout)
        self._batched_kernels: dict[int, Callable[[_KrausStack, Array], Array]] = {}

    def _default_sectors(self, dims: tuple[int, ...]) -> tuple[qx.Sectors, ...]:
        """Give the sectors used when none are given: every qudit left whole."""
        return tuple(qx.Sectors.trivial(d) for d in dims)

    @final
    def adapt(self, compressed: Circuit) -> Circuit:
        """Convert a merged circuit to the representation the trajectory kernel samples from.

        Dense superoperators on unlabelled qudits become ``KrausMap`` operators; unitaries, Kraus
        maps and instruments pass through.  See
        :meth:`~pyquil.simulation._circuit.Circuit.to_kraus_maps`.  An operation on a labelled
        qudit passes through too: :func:`quax.sector_kraus` decomposes it block by block, with the
        square of the *carried* dimension in operators per block, where a Kraus map on the register
        would carry the square of the register's.
        """
        return compressed.to_kraus_maps(where=self._layout.unlabelled)

    @final
    def _trajectories(
        self, params: Array | None, key: Array | None, state: qx.StateVector | None, labels: Array | None
    ) -> tuple[qx.StateVector, Array, Array]:
        """Run the kernel from *state* and *labels*, or from the all-zero state in every qudit's first sector.

        A start state or label record without an ensemble axis is shared by every trajectory.

        :raises ValueError: If ``key`` is omitted.
        """
        if key is None:
            raise ValueError(f"{type(self).__name__}.compute requires a JAX PRNG key.")
        ensemble_size = () if key.ndim == 0 else (key.shape[0],)
        psi = self._zero_state(ensemble_size) if state is None else self._start_state(state, ensemble_size)
        labels = jnp.zeros((), jnp.int32) if labels is None else jnp.asarray(labels, jnp.int32)
        labels = jnp.broadcast_to(labels, (*psi.ensemble_size, self._layout.label_width))
        if state is not None:
            self._check_start(psi, labels)
        return self._kernel(self._op_stack(params), psi, labels, key)

    @final
    def _check_start(self, psi: qx.StateVector, labels: Array) -> None:
        """Refuse labels out of range, or a state with weight outside its labelled sectors.

        A qudit labelled with sector ``s`` is carried on that sector's levels, the leading states of
        its carried space; the states above them must be empty.  For leakage sectors, a leaked
        qutrit's qubit must be in ``|0>``.  Traced values, under :func:`jax.jit` or :func:`jax.vmap`,
        are not checked.

        :raises ValueError: If a label names no sector of its qudit, or the state has weight on a
            carried state its label's sector does not hold.
        """
        if isinstance(psi.matrix, jax.core.Tracer) or isinstance(labels, jax.core.Tracer):
            return
        dims = self._layout.dims
        amplitudes = np.asarray(psi.matrix).reshape(*psi.ensemble_size, *dims)
        labels = np.asarray(labels)
        ensemble_axes = len(psi.ensemble_size)
        tolerance = 10 * np.finfo(amplitudes.dtype).eps
        for column, qudit in enumerate(self._layout.labelled_qudits):
            sizes = np.array([len(levels) for levels in self._sectors[qudit].levels])
            label = labels[..., column]
            if np.any((label < 0) | (label >= len(sizes))):
                raise ValueError(f"initial_state labels qudit {qudit} with a sector outside 0 to {len(sizes) - 1}.")
            # Move this qudit's carried axis last and sum the weight above each trajectory's sector.
            moved = np.moveaxis(np.abs(amplitudes) ** 2, ensemble_axes + qudit, -1)
            per_level = moved.reshape(*psi.ensemble_size, -1, dims[qudit]).sum(axis=-2)
            outside = np.arange(dims[qudit]) >= sizes[label][..., None]
            if np.any((per_level * outside).sum(axis=-1) > tolerance):
                raise ValueError(
                    f"initial_state has weight on carried states of qudit {qudit} that its labelled sector does "
                    "not hold. For leakage sectors, a qutrit labelled leaked (1) must have its qubit in |0>."
                )

    @final
    def _start_state(self, state: qx.StateVector, ensemble_size: tuple[int, ...]) -> qx.StateVector:
        """Check a caller-supplied initial state, cast it to the evolution dtype, and give it the keys' ensemble."""
        if not isinstance(state, qx.StateVector):
            raise TypeError(
                f"initial_state must be a StateVector, not a {type(state).__name__}. A trajectory "
                "carries a pure state; unravel a density matrix into eigenvectors first."
            )
        dims = self._layout.dims
        if tuple(state.dims) != dims:
            raise ValueError(f"initial_state has dims {tuple(state.dims)} but this simulator evolves {dims}.")
        matrix = state.matrix.astype(self.evolution_dtype)
        if not state.ensemble_size:
            matrix = jnp.broadcast_to(matrix, (*ensemble_size, matrix.shape[-1]))
        return qx.StateVector.from_matrix(matrix, dims)

    @final
    def _op_stack(self, params: Array | None) -> _KrausStack:
        """Build the padded Kraus stack and its bounds for *params*, and cast them to the evolution dtype."""
        return self._layout.stack(self.operations(params)).astype(self.evolution_dtype)

    @final
    def _zero_state(self, ensemble_size: tuple[int, ...]) -> qx.StateVector:
        """Build the all-zero state the kernel evolves, at the evolution dtype."""
        return _zero_state_vector(self._layout.dims, ensemble_size, self.evolution_dtype)

    def sample(
        self,
        params: Array | None = None,
        num_trajectories: int = 1000,
        key: Array | None = None,
        *,
        batch_size: int | None = None,
    ) -> Array:
        """Run trajectory simulation in batches, returning only measurement outcomes.

        State vectors are discarded after each batch, so **device** memory is bounded by one
        batch however many trajectories are asked for.  The returned outcome array is not: it
        grows as ``num_trajectories * n_measurements * 4`` bytes in host memory.  When multiple
        devices are available the batch is run **data-parallel** via :func:`jax.pmap`: each
        device runs an independent replica of the trajectory kernel on its own slice of
        trajectories, with no cross-device communication.

        Each trajectory's randomness is derived from its *global* index, so the outcomes depend
        only on ``key`` and ``num_trajectories`` -- never on ``batch_size`` or on how many
        devices happen to be present.

        :param params: Flat parameter vector from :meth:`linearize`.  Omit (or
            pass ``None``) for a parameter-free program.
        :param num_trajectories: Total number of trajectories to simulate.
        :param key: JAX PRNG key.  Omit for fresh entropy, so that repeated calls accumulate
            independent samples; pass one to make a run reproducible.
        :param batch_size: Trajectories per device per batch.  With ``n`` devices each batch
            runs ``n * batch_size`` trajectories concurrently.  Purely a memory/performance
            knob: the results do not depend on it.  ``None`` (the default) derives a width from
            the kernel's per-trajectory footprint against a fixed device-memory budget
            (:func:`_default_batch_size`), capped at what ``num_trajectories`` needs.  Pass a
            value to pin one compiled width across calls of differing size, or to trade memory
            for throughput by hand.
        :return: Measurement outcomes with shape ``(num_trajectories, n_measurements)``.
        """
        op_stack = self._op_stack(params)
        if key is None:
            key = jax.random.key(secrets.randbits(63))
        if batch_size is None:
            batch_size = _default_batch_size(self._layout, self.evolution_dtype, num_trajectories, len(self._devices))
        if batch_size not in self._batched_kernels:
            self._batched_kernels[batch_size] = _batched_trajectory_kernel(
                self._kernel, self._layout, batch_size, dtype=self.evolution_dtype, devices=self._devices
            )
        batches = _run_batched_kernel(
            self._batched_kernels[batch_size], op_stack, num_trajectories, batch_size, key, len(self._devices)
        )
        if not batches:
            return jnp.empty((0, len(self._layout.measure_positions)), dtype=jnp.int32)
        return batches[0] if len(batches) == 1 else jnp.concatenate(batches, axis=0)


def _check_sectors(sectors: tuple[qx.Sectors, ...], dims: tuple[int, ...]) -> tuple[qx.Sectors, ...]:
    """Check that *sectors* describe the register: one per qudit, of its dimension.

    :raises TypeError: If an entry is not a :class:`quax.Sectors`.
    :raises ValueError: If the count or a dimension does not match.
    """
    if len(sectors) != len(dims):
        raise ValueError(f"sectors has {len(sectors)} entries, but the register has {len(dims)} qudits.")
    for q, (qudit, d) in enumerate(zip(sectors, dims, strict=True)):
        if not isinstance(qudit, qx.Sectors):
            raise TypeError(f"sectors[{q}] must be a quax.Sectors, not a {type(qudit).__name__}.")
        if qudit.dim != d:
            raise ValueError(
                f"sectors[{q}] describes a qudit of dimension {qudit.dim}, but qudit {q} has dimension {d}."
            )
    return sectors


class TrajectorySimulator(_SampledTrajectorySimulator):
    """Monte Carlo trajectory simulator for programs with measurements and resets.

    Keeps every ``MEASURE`` as a sampleable ``QuantumInstrument`` (the default
    :meth:`~ProgramSimulator._prepare_ops`), which the merge plan therefore pins as ``atomic``,
    and adapts the merged circuit to the ``Unitary`` / ``KrausMap`` / ``QuantumInstrument``
    representation its sampling kernel consumes, with
    :meth:`~pyquil.simulation._circuit.Circuit.to_kraus_maps`.

    ``compute`` requires a JAX PRNG key.  The number of trajectories is determined by the key
    shape: a scalar key runs one trajectory; a batch of keys ``jax.random.split(key, n)`` runs
    *n* trajectories as one batch on one device::

        sim = TrajectorySimulator(program, noise_model=noise_model)
        params = sim.linearize(memory_map)

        # Single trajectory
        psi, outcomes = sim.compute(params, jax.random.key(0))

        # Batched trajectories
        keys = jax.random.split(jax.random.key(0), 100)
        psi_batch, outcomes_batch = sim.compute(params, keys)

    ``sample`` runs trajectories in batches and discards the state vectors, returning only the
    measurement outcomes.  It is also the multi-device entry point: each batch is spread over
    ``devices`` with :func:`jax.pmap`, one independent kernel replica per device.

    The sampling kernel is compiled once, at construction, from the merge plan alone: which
    subsystem each merged operation acts on, which operations are measurements, and how many
    Kraus operators each has are all properties of the program's structure, never of a
    parameter value.  Every ``compute`` and ``sample`` call rebuilds just the Kraus stack and
    reuses the compiled kernel.

    ``compute`` is ``jax.jit``- and ``jax.vmap``-traceable, so a parameter sweep can be
    compiled as a whole.  It is **not** differentiable: the sampled Kraus index is a discrete
    choice, so ``jax.grad`` raises ``NotImplementedError`` at trace time rather than returning
    a gradient that is silently zero.  Use :class:`DensityMatrixSimulator` for gradients.
    """

    def __init__(
        self,
        program: Program,
        qubits: Sequence[int] | None = None,
        *,
        noise_model: NoiseModelLike | None = None,
        max_subsystem_size: int = 2,
        evolution_dtype: Any | None = None,
        devices: Sequence[Any] | None = None,
    ) -> None:
        """Prepare a trajectory simulator.

        :param program: Any Quil program, including measurements and resets.
        :param qubits: Register order; see :meth:`ProgramSimulator.__init__`.
        :param noise_model: Optional noise model. Instructions with no channel are ideal.
        :param max_subsystem_size: Compressor merge budget. Measurements are never merged,
            whatever the budget. It does not change the simulated channel or the outcome
            distribution, but it does change *which unravelling* the trajectories sample; see
            the architecture guide.
        :param evolution_dtype: Complex dtype the sampling kernel evolves in, e.g.
            ``jnp.complex64``. Preprocessing -- resolution, merging and the Choi
            eigendecomposition -- always runs at JAX's default precision, which must be 64-bit;
            only the Kraus stack and the state vector are cast. ``None`` (the default) keeps
            the JAX default throughout.
        :param devices: Devices :meth:`sample` runs data-parallel across, one independent
            replica each. Defaults to ``jax.devices()``.
        :raises ValueError: If ``evolution_dtype`` is not a complex dtype.
        """
        super().__init__(
            program,
            qubits,
            noise_model=noise_model,
            max_subsystem_size=max_subsystem_size,
            evolution_dtype=evolution_dtype,
            devices=devices,
        )

    def compute(  # type: ignore[override]
        self,
        params: Array | None = None,
        key: Array | None = None,
        initial_state: qx.StateVector | None = None,
    ) -> tuple[qx.StateVector, Array]:
        """Run trajectory simulation.

        :param params: Flat parameter vector from :meth:`linearize`.  Omit (or
            pass ``None``) for a parameter-free program.
        :param key: JAX PRNG key (required).  Scalar key → single trajectory.
            Batch of keys (from ``jax.random.split``) → batched trajectories.
        :param initial_state: Pure state to start the trajectory from, on this simulator's
            ``dims``; omit to start from the all-zero register.  A trajectory carries a *pure*
            state, so a ``DensityMatrix`` is rejected.  The prefix/tail split this enables pays
            off mainly on the density-matrix path (see the architecture guide); a trajectory
            run has to run its trajectories either way.
        :return: Tuple of ``(state_vector, measurement_outcomes)``.  Outcome columns follow the
            ``MEASURE`` instructions in program order.  The state is at
            :attr:`evolution_dtype`.
        :raises ValueError: If ``key`` is omitted.
        """
        # ``key`` is required, but the abstract ``ProgramSimulator.compute`` takes only
        # ``params`` and ``**kwargs``, so typing it optional is what keeps this a signature
        # override mypy accepts.  Do not "fix" it to a required positional argument.
        psi, _, outcomes = self._trajectories(params, key, initial_state, None)
        return psi, outcomes


# ══════════════════════════════════════════════════════════
# Trajectory simulation internals
# ══════════════════════════════════════════════════════════


def _complex_dtype(dtype: Any | None) -> Any:
    """Validate an evolution dtype, defaulting to JAX's current complex type.

    :raises ValueError: If *dtype* is not a complex dtype.  Evolving a state in a real dtype
        would silently discard every phase, so it is rejected rather than coerced.
    """
    resolved = jnp.result_type(complex) if dtype is None else jnp.dtype(dtype)
    if not jnp.issubdtype(resolved, jnp.complexfloating):
        raise ValueError(f"evolution_dtype must be a complex dtype (jnp.complex64 or jnp.complex128), got {resolved}.")
    return resolved


def _zero_state_vector(dims: tuple[int, ...], ensemble_size: tuple[int, ...], dtype: Any) -> qx.StateVector:
    """Build the all-zero register state at *dtype*.

    ``qx.zero_state_vector`` takes no dtype and builds at JAX's default complex type, which is
    the preprocessing precision rather than the evolution precision; this keeps the two
    independent.  quax issue 59 asks for a ``dtype`` argument; drop this helper when it lands.
    """
    matrix = jnp.zeros((*ensemble_size, math.prod(dims)), dtype).at[..., 0].set(1)
    return qx.StateVector.from_matrix(matrix, dims)


def _trajectory_keys(key: Array, start: int, count: int) -> Array:
    """Per-trajectory PRNG keys for the global trajectory indices ``start .. start + count``.

    Deriving each key from its *global* index, rather than by splitting a chain per batch, is
    what makes :meth:`TrajectorySimulator.sample` return the same outcomes whatever the batch
    size and however many devices are present: trajectory *g* always gets ``fold_in(key, g)``.
    """
    return jax.vmap(lambda i: jax.random.fold_in(key, i))(jnp.arange(start, start + count, dtype=jnp.uint32))


def _pad_matrix(mat: Array, sectors: int, max_k: int, dim: int) -> Array:
    """Zero-pad a ``(n_sectors, n_kraus, d, d)`` Kraus matrix out to ``(sectors, max_k, dim, dim)``.

    Padding is top-left aligned, so the operators keep their meaning on the leading block and
    the padding is exactly zero: a zero Kraus operator carries zero Born probability, and a
    zero row of the Kraus axis is never sampled.
    """
    target = (sectors, max_k, dim, dim)
    if mat.shape == target:
        return mat
    return jnp.pad(mat, [(0, t - n) for t, n in zip(target, mat.shape, strict=True)])


def _op_to_kraus_matrix(op: CircuitOp) -> tuple[Array, int, bool]:
    """Convert a single trajectory operator to a bare Kraus *matrix*.

    A matrix rather than a ``KrausMap``, because the operators are zero-padded and stacked into
    the homogeneous array ``lax.scan`` needs; and every operator is expressed in Kraus form so a
    single, uniform ``jax.lax.switch`` branch (Kraus trajectory sampling) handles every type:

    - ``qx.Unitary`` → its own matrix, as a one-operator Kraus map.
    - ``qx.KrausMap`` → itself.
    - ``qx.QuantumInstrument`` → its outcome and Kraus axes are merged into a single Kraus axis
      (replicating the flattening in :func:`quax.targeted_apply_instrument_to_state_vector`).
      The returned *divisor* is the number of Kraus operators per outcome, so the sampled Kraus
      index ``k`` decodes to the measurement outcome ``k // divisor``.

    :param op: The operator (already acting on its base subsystem).
    :return: ``(matrix, divisor, is_measurement)`` where ``matrix`` has shape
        ``(n_kraus, d, d)``.
    :raises TypeError: For any other operator type, which :meth:`Circuit.to_kraus_maps` should
        already have converted.
    :raises ValueError: If an instrument's outcomes do not all carry the same number of Kraus
        operators, which would make the ``k // divisor`` decoding wrong.
    """
    match op:
        case qx.Unitary():
            return op.matrix[None], 1, False
        case qx.KrausMap():
            return op.matrix, 1, False
        case qx.QuantumInstrument():
            kraus_mats = [qx.superop_to_kraus(op.outcome_superop(i)[0]).matrix for i in range(op.num_outcomes)]
            # Decoding an outcome as ``k // divisor`` needs one divisor for every outcome, so
            # the per-outcome counts have to agree.  They always do today -- quax's Choi
            # decomposition returns a fixed d_out*d_in set -- and this guards the day it does
            # not, which would otherwise mis-label every outcome silently.
            counts = {mat.shape[-3] for mat in kraus_mats}
            if len(counts) != 1:
                raise ValueError(
                    f"Instrument outcomes carry differing Kraus counts {sorted(counts)}; the outcome decoding "
                    "requires one count per outcome."
                )
            return jnp.concatenate(kraus_mats, axis=-3), kraus_mats[0].shape[-3], True
        case _:
            raise TypeError(f"Unsupported operator type for trajectory sampling: {type(op).__name__}")


def _promote_to_register(op: CircuitOp, subsystem: tuple[int, ...], dims: tuple[int, ...]) -> CircuitOp:
    """Promote *op* to the register dimension on its subsystem (identity on the higher levels).

    Without this, an op authored at a lower dimension than the register (e.g. a qubit-dimension
    channel on a register promoted to qutrits by a leakage model) would be zero-padded to
    ``d_max`` instead — silently wrong on the high levels, and a reshape error when ``d_max``
    is below the branch's dimension.
    """
    target_dims = tuple(dims[q] for q in subsystem)
    return op if op.dims[0] == target_dims else qx.promote(op, target_dims)


#: An operation sequence the trajectory kernel accepts: a circuit, or bare placements.
_Operations: TypeAlias = Circuit | Sequence[Placement]


class _KrausStack(NamedTuple):
    """The padded operators of a trajectory, one row per operation, as :meth:`_KrausStackLayout.stack` builds them.

    :param kraus: Kraus matrices, ``(n_ops, sectors_per_row, max_k, d_max, d_max)``.
    :param bounds: Each operator's :func:`quax.kraus_probability_bounds`, ``(n_ops, sectors_per_row, max_k)``.
    """

    kraus: Array
    bounds: Array

    def astype(self, dtype: Any) -> _KrausStack:
        """Cast the operators to the complex *dtype*, and the bounds to its real counterpart."""
        return _KrausStack(self.kraus.astype(dtype), self.bounds.astype(np.finfo(dtype).dtype))


#: A ``run(op_stack, psi, labels, key) -> (psi, labels, outcomes)`` trajectory kernel.
_TrajectoryRun: TypeAlias = Callable[[_KrausStack, qx.StateVector, Array, Array], tuple[qx.StateVector, Array, Array]]

#: A ``branch(op, block_size, psi, labels, key) -> (psi, labels, sampled_index)`` switch branch.
_KrausBranch: TypeAlias = Callable[
    [_KrausStack, Array, qx.StateVector, Array, Array], tuple[qx.StateVector, Array, Array]
]


def _kraus_count(members: Sequence[ExpandedOp], base_dim: int) -> tuple[int, int, bool]:
    """Derive a merged group's Kraus count from its members' *types* alone.

    Merging is structural and a noise channel is never parametric -- a channel is looked up by
    concrete instruction equality, so only ideal gates can carry a memory reference.  That
    makes every count below a property of the program, fixed for all parameter values, which is
    what lets the kernel be compiled once at construction with no probe:

    - all-unitary group → one Kraus operator, whatever the angles;
    - a group containing a channel → the Choi decomposition's fixed ``d²`` set;
    - an instrument → ``num_outcomes`` blocks of ``d²``.

    A *singleton* channel is measured at its own dimension rather than the register's, because
    :meth:`MergePlan.apply` passes a lone operation through untouched: a qubit-dimension channel
    on a register a leakage model promoted to qutrits decomposes at ``d = 2`` and is only then
    padded up by :func:`_promote_to_register`.

    :param members: The expanded operations the group fuses, in application order.
    :param base_dim: The total dimension of the group's subsystem in the register.
    :return: ``(kraus_count, divisor, is_measurement)``, matching :func:`_op_to_kraus_matrix`.
    """
    # A ParametricGate is a resolver callable, not a quax operator, so it has no ``dims``; the
    # unitary test has to come first.
    if all(isinstance(member, ParametricGate | qx.Unitary) for member in members):
        return 1, 1, False
    if len(members) == 1 and isinstance(members[0], qx.QuantumInstrument):
        per_outcome = base_dim**2
        return members[0].num_outcomes * per_outcome, per_outcome, True
    if len(members) == 1 and isinstance(members[0], qx.KrausMap):
        # A Kraus map passes through the conversion untouched, and nothing says its operator
        # count is the canonical d^2 -- a composed set can be larger -- so read it directly.
        return members[0].matrix.shape[-3], 1, False
    if len(members) == 1 and isinstance(members[0], qx.SuperOperator):
        own_dim = math.prod(members[0].dims[1])
        return own_dim**2, 1, False
    return base_dim**2, 1, False


def _sector_kraus_count(members: Sequence[ExpandedOp], n_sectors: int, carried_dim: int) -> tuple[int, int, bool]:
    """Derive a merged group's Kraus count per input sector, on labelled qudits, from its members' *types* alone.

    :func:`quax.sector_kraus` writes each block of the operation, from one input sector to one
    output sector for one outcome, with ``m`` Kraus operators: one for a unitary, the map's own
    count for a Kraus map, and ``carried_dim**2`` for any other channel or an instrument.  Each
    input sector then has ``n_outcomes * n_sectors * m`` operators.  As in :func:`_kraus_count`,
    every one of these is fixed by the program's structure.

    :param members: The expanded operations the group fuses, in application order.
    :param n_sectors: The number of sectors of the group's subsystem.
    :param carried_dim: The total carried dimension of the group's subsystem.
    :return: ``(kraus_count, block_size, is_measurement)``: operators per input sector, and ``m``.
    """
    is_measure = len(members) == 1 and isinstance(members[0], qx.QuantumInstrument)
    if all(isinstance(member, ParametricGate | qx.Unitary) for member in members):
        block_size, n_outcomes = 1, 1
    elif len(members) == 1 and isinstance(members[0], qx.KrausMap):
        block_size, n_outcomes = members[0].matrix.shape[-3], 1
    else:
        block_size = carried_dim**2
        n_outcomes = cast(qx.QuantumInstrument, members[0]).num_outcomes if is_measure else 1
    return n_outcomes * n_sectors * block_size, block_size, is_measure


def _sector_matrix(op: CircuitOp, sectors: Sequence[qx.Sectors]) -> Array:
    """Write an operation as Kraus matrices on its carried space per input sector, ``(n_in, count, d, d)``.

    For each input sector, the operators of every block of :func:`quax.sector_kraus` in (outcome,
    output sector, operator) order, so a sampled index ``i`` decodes to outcome
    ``i // (n_out * m)`` and output sector ``(i // m) % n_out``, ``m`` being the block size.
    """
    blocks: Array = qx.sector_kraus(op, tuple(sectors)).matrix
    return blocks.reshape(blocks.shape[0], -1, *blocks.shape[-2:])


@dataclass(frozen=True)
class _KrausStackLayout:
    """The structural, parameter-independent shape of a trajectory operation sequence.

    Every operation is expressed as zero-padded Kraus matrices so the scan can index a single
    homogeneous ``(n_ops, sectors_per_row, max_k, d_max, d_max)`` stack (operators live on
    different subsystems with different Kraus counts, and there is no ragged stacking).
    Zero-padded Kraus operators carry zero Born probability and are never sampled; each branch
    re-slices ``[:k_base, :db, :db]`` back to its own budget before rebuilding a ``KrausMap``.

    Each register qudit has its :class:`quax.Sectors`.  A trajectory keeps a sector label for
    every qudit split into more than one (see :class:`_SampledTrajectorySimulator`), and an
    operation on a subsystem of ``n`` sectors has one Kraus set per input sector.  An operation on
    unlabelled qudits alone has a single one, the plain Kraus decomposition.

    The layout is what the compiled kernel closes over.  :meth:`stack` produces the matching
    stack for one concrete operation sequence, and is the only per-parameter work.

    :param dims: Dimensions of the state the kernel evolves: each qudit's carried dimension.
    :param register_dims: Dimensions of the register the operations act on.
    :param sectors: Each register qudit's sectors.
    :param subsystems: The subsystem each operation acts on, in application order.
    :param bases: The distinct subsystems, in first-seen order (one switch branch each).
    :param branch_index: For each operation, its index into ``bases``.
    :param base_max_k: Kraus operators each base needs, one entry per entry of ``bases``.
    :param block_sizes: Per-operation Kraus operators per block: per outcome and output sector.
        A measurement outcome is ``index // (n_out_sectors * block)``.
    :param measure_positions: Indices of the measurement operations, in outcome-column order.
    :param d_max: Matrix dimension per stack row.
    """

    dims: tuple[int, ...]
    register_dims: tuple[int, ...]
    sectors: tuple[qx.Sectors, ...]
    subsystems: tuple[tuple[int, ...], ...]
    bases: tuple[tuple[int, ...], ...]
    branch_index: tuple[int, ...]
    base_max_k: tuple[int, ...]
    block_sizes: tuple[int, ...]
    measure_positions: tuple[int, ...]
    d_max: int

    @property
    def n_ops(self) -> int:
        return len(self.subsystems)

    @property
    def max_k(self) -> int:
        """Kraus operators per stack row: the widest base, since the stack is homogeneous."""
        return max(self.base_max_k, default=1)

    @property
    def radix(self) -> tuple[int, ...]:
        """The number of sectors of each register qudit."""
        return tuple(qudit.num_sectors for qudit in self.sectors)

    @property
    def labelled_qudits(self) -> tuple[int, ...]:
        """The register qudits a trajectory keeps a sector label for, in label-column order."""
        return tuple(q for q, n in enumerate(self.radix) if n > 1)

    @property
    def label_width(self) -> int:
        """Sector labels a trajectory carries: one per labelled qudit."""
        return len(self.labelled_qudits)

    def n_sectors(self, subsystem: tuple[int, ...]) -> int:
        """Count the sectors of *subsystem*: the product of its qudits'."""
        return math.prod(self.radix[q] for q in subsystem)

    def unlabelled(self, subsystem: tuple[int, ...]) -> bool:
        """Whether *subsystem* has no labelled qudit, so an operation on it is a plain Kraus map."""
        return self.n_sectors(subsystem) == 1

    def labels_of(self, subsystem: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Give the label columns of *subsystem*'s labelled qudits, in its order, and their sector counts."""
        column = {q: i for i, q in enumerate(self.labelled_qudits)}
        labelled = [q for q in subsystem if q in column]
        return tuple(column[q] for q in labelled), tuple(self.radix[q] for q in labelled)

    @property
    def sectors_per_row(self) -> int:
        """Input sectors per stack row: the most of any base, one when no qudit is labelled."""
        return max((self.n_sectors(base) for base in self.bases), default=1)

    @property
    def support(self) -> np.ndarray:
        """The carried basis states each stack row's operators can meet, ``(n_ops, sectors_per_row, d_max)``.

        A row narrower than ``d_max`` is padded, and a qudit labelled with a sector is carried on
        that sector's levels alone.  A probability bound taken over any other state would be zero.
        A row for a sector its subsystem does not have is empty.
        """
        support = np.zeros((len(self.bases), self.sectors_per_row, self.d_max), dtype=bool)
        for rows, base in zip(support, self.bases, strict=True):
            # Kronecker products number the sectors, like the basis states, in mixed radix.
            carried = reduce(np.kron, [self.sectors[q].isometries.any(axis=1) for q in base])
            rows[: carried.shape[0], : carried.shape[1]] = carried
        by_operation: np.ndarray = support[np.asarray(self.branch_index, dtype=int)]
        return by_operation

    @property
    def outcome_divisors(self) -> tuple[int, ...]:
        """Per operation, what a sampled index is divided by to give its measurement outcome."""
        return tuple(
            self.n_sectors(subsystem) * block
            for subsystem, block in zip(self.subsystems, self.block_sizes, strict=True)
        )

    @classmethod
    def from_plan(
        cls,
        plan: MergePlan,
        ops: Sequence[ExpandedOp],
        sectors: Sequence[qx.Sectors],
    ) -> _KrausStackLayout:
        """Derive the layout from the merge plan, without resolving any parameter.

        Everything the kernel needs is structural (see :func:`_kraus_count` and
        :func:`_sector_kraus_count`), so the layout is read straight off the plan -- including the
        Kraus counts, which is why a simulator can compile its kernel at construction and never
        re-derive the shape.

        :param plan: The merge plan; supplies the groups, bases and branch indices directly.
        :param ops: The expanded operations, in program order, indexed by the plan's groups.
        :param sectors: Each register qudit's sectors.
        """
        sectors = tuple(sectors)
        register = tuple(qudit.dim for qudit in sectors)
        carried = tuple(qudit.carried_dim for qudit in sectors)
        base_of = {base: i for i, base in enumerate(plan.bases)}
        base_max_k = [1] * len(plan.bases)
        block_sizes: list[int] = []
        measure_positions: list[int] = []
        for position, (nodes, subsystem) in enumerate(plan.groups):
            members = [ops[node] for node in nodes]
            n_sectors = math.prod(sectors[q].num_sectors for q in subsystem)
            if n_sectors == 1:
                count, block, is_measure = _kraus_count(members, math.prod(register[q] for q in subsystem))
            else:
                count, block, is_measure = _sector_kraus_count(
                    members, n_sectors, math.prod(carried[q] for q in subsystem)
                )
            index = base_of[subsystem]
            base_max_k[index] = max(base_max_k[index], count)
            block_sizes.append(block)
            if is_measure:
                measure_positions.append(position)
        # Outcome columns follow the MEASURE instructions in *program* order.  The plan may emit
        # two independent measurements in either order (see the warning on ``MergePlan``), so
        # each position is ordered by the program index its group carries.
        measure_positions.sort(key=lambda position: plan.groups[position][0][0])
        return cls(
            dims=carried,
            register_dims=register,
            sectors=sectors,
            subsystems=tuple(subsystem for _, subsystem in plan.groups),
            bases=plan.bases,
            branch_index=plan.op_index,
            base_max_k=tuple(base_max_k),
            block_sizes=tuple(block_sizes),
            measure_positions=tuple(measure_positions),
            d_max=max((math.prod(carried[q] for q in base) for base in plan.bases), default=1),
        )

    @classmethod
    def from_operations(
        cls,
        operations: _Operations,
        dims: tuple[int, ...],
        program_index: Sequence[int] | None = None,
    ) -> _KrausStackLayout:
        """Read the layout of a plain trajectory off one concrete operation sequence, by measuring its matrices.

        :meth:`from_plan` is what the simulators use; this is for callers holding bare
        placements rather than a plan, and it is the oracle the structural derivation is tested
        against -- the two must agree on any circuit a plan produced.  Every qudit is left whole.

        :param operations: The operations, in application order.
        :param dims: Per-qudit register dimensions.
        :param program_index: For each operation, the index that orders measurement outcome
            columns -- typically the original program index of the group's operation, so that
            columns follow ``MEASURE`` instructions in program order even when the merge plan
            emitted independent measurements in a different order. Defaults to application
            order.
        :raises ValueError: If ``program_index`` does not have one entry per operation.
        """
        dims = tuple(dims)
        subsystems: list[tuple[int, ...]] = []
        bases: dict[tuple[int, ...], int] = {}
        branch_index: list[int] = []
        base_max_k: list[int] = []
        block_sizes: list[int] = []
        measure_positions: list[int] = []
        d_max = 1
        for i, (op, subsystem) in enumerate(operations):
            subsystem = tuple(subsystem)
            mat, divisor, is_measure = _op_to_kraus_matrix(_promote_to_register(op, subsystem, dims))
            subsystems.append(subsystem)
            if subsystem not in bases:
                bases[subsystem] = len(bases)
                base_max_k.append(1)
            index = bases[subsystem]
            branch_index.append(index)
            base_max_k[index] = max(base_max_k[index], mat.shape[0])
            block_sizes.append(divisor)
            if is_measure:
                measure_positions.append(i)
            d_max = max(d_max, mat.shape[-1])
        if program_index is not None:
            if len(program_index) != len(subsystems):
                raise ValueError(f"program_index has {len(program_index)} entries for {len(subsystems)} operation(s).")
            measure_positions.sort(key=lambda position: program_index[position])
        return cls(
            dims=dims,
            register_dims=dims,
            sectors=tuple(qx.Sectors.trivial(d) for d in dims),
            subsystems=tuple(subsystems),
            bases=tuple(bases),
            branch_index=tuple(branch_index),
            base_max_k=tuple(base_max_k),
            block_sizes=tuple(block_sizes),
            measure_positions=tuple(measure_positions),
            d_max=d_max,
        )

    def stack(self, operations: _Operations) -> _KrausStack:
        """Build the Kraus stack, with its probability bounds, for one operation sequence.

        :raises ValueError: If *operations* does not fit this layout, which means it was not
            produced from the same program.
        """
        if len(operations) != self.n_ops:
            raise ValueError(f"Layout covers {self.n_ops} operation(s) but {len(operations)} were given.")
        mats: list[Array] = []
        for i, (op, subsystem) in enumerate(operations):
            subsystem = tuple(subsystem)
            if subsystem != self.subsystems[i]:
                raise ValueError(f"Operation {i} acts on {subsystem}; the layout expects {self.subsystems[i]}.")
            promoted = _promote_to_register(op, subsystem, self.register_dims)
            if self.unlabelled(subsystem):
                mat = _op_to_kraus_matrix(promoted)[0][None]
            else:
                mat = _sector_matrix(promoted, [self.sectors[q] for q in subsystem])
            budget = self.base_max_k[self.branch_index[i]]
            if mat.shape[1] > budget or mat.shape[-1] > self.d_max:
                raise ValueError(
                    f"Operation {i} has {mat.shape[1]} Kraus operator(s) of dimension {mat.shape[-1]}, "
                    f"but the layout allows {budget} of dimension {self.d_max}."
                )
            mats.append(_pad_matrix(mat, self.sectors_per_row, self.max_k, self.d_max))
        kraus = jnp.stack(mats, axis=0)
        row_dims = (self.d_max,)
        support = self.support
        bounds = qx.kraus_probability_bounds(qx.KrausMap.from_matrix(kraus, (row_dims, row_dims)), support)
        # A sector the subsystem does not have meets no state, so nothing bounds its operators.
        return _KrausStack(kraus, jnp.where(support.any(axis=-1, keepdims=True), bounds, 0.0))


def _kraus_branch(
    base: tuple[int, ...],
    base_dims: tuple[int, ...],
    base_max_k: int,
    label_columns: tuple[int, ...],
    radix: tuple[int, ...],
    op: _KrausStack,
    block_size: Array,
    psi: qx.StateVector,
    labels: Array,
    key: Array,
) -> tuple[qx.StateVector, Array, Array]:
    """Apply one padded stack row to *psi* as a Kraus map on *base*; return the sampled index too.

    The scanned stack has to be homogeneous, but a branch need only look at its own base's
    ``base_max_k`` Kraus operators and ``prod(base_dims)`` block -- the rest is zero padding
    that would only cost work.

    :func:`quax.sample_kraus_map_trajectory_with_bounds` first tries to draw the operator from the
    row's probability bounds, and computes the subsystem's reduced density matrix only for the
    trajectories whose draw falls outside them.  The sampling is exact, but the state comes back **unnormalised**:
    :func:`_run_trajectory` normalises once, after the last operation.

    When *base* has labelled qudits (their columns in *labels*, and their sector counts in
    *radix*), each trajectory samples from the Kraus set of its own input sector, the labels read
    in mixed radix with the first the most significant digit, and the sampled operator's output
    sector is written back.  Otherwise the row has a single Kraus set and the labels are untouched.

    The first five arguments are layout facts, bound with :func:`functools.partial` by
    :func:`_build_branch`; the rest are traced.
    """
    db = math.prod(base_dims)
    place_values = np.array([math.prod(radix[j + 1 :]) for j in range(len(radix))], dtype=np.int32)
    columns = list(label_columns)
    sector = labels[..., columns] @ place_values if columns else 0
    kraus_map = qx.KrausMap.from_matrix(op.kraus[sector, :base_max_k, :db, :db], (base_dims, base_dims))
    bounds = op.bounds[sector, :base_max_k]
    psi, index = qx.sample_kraus_map_trajectory_with_bounds(kraus_map, psi, key, base, bounds)
    index = index.astype(jnp.int32)
    if columns:
        out_sector = (index // block_size) % math.prod(radix)
        labels = labels.at[..., columns].set((out_sector[..., None] // place_values) % np.asarray(radix, np.int32))
    return psi, labels, index


def _unitary_branch(
    base: tuple[int, ...],
    base_dims: tuple[int, ...],
    op: _KrausStack,
    block_size: Array,
    psi: qx.StateVector,
    labels: Array,
    key: Array,
) -> tuple[qx.StateVector, Array, Array]:
    """Apply one padded stack row to *psi* as a unitary on *base*: :func:`_kraus_branch` with nothing to sample.

    A trace-preserving map with a single Kraus operator is unitary, so a base whose operations all
    have one needs neither a random draw nor the state's probabilities, and the index is always zero.
    """
    db = math.prod(base_dims)
    unitary = qx.Unitary.from_matrix(op.kraus[0, 0, :db, :db], (base_dims, base_dims))
    return qx.targeted_apply_unitary(unitary, psi, base), labels, jnp.zeros(psi.ensemble_size, dtype=jnp.int32)


def _build_branch(layout: _KrausStackLayout, base: tuple[int, ...], base_max_k: int) -> _KrausBranch:
    """Bind the switch branch for *base*: a unitary when it has one Kraus operator, otherwise a sampled Kraus map."""
    base_dims = tuple(layout.dims[q] for q in base)
    if base_max_k == 1:
        return partial(_unitary_branch, base, base_dims)
    return partial(_kraus_branch, base, base_dims, base_max_k, *layout.labels_of(base))


def _fold_keys(keys: Array, i: Array) -> Array:
    """Per-operation key(s) for operation index *i*: a scalar key folds once, a key vector row-wise."""
    if keys.ndim == 0:
        return jax.random.fold_in(keys, i)
    return jax.vmap(lambda k: jax.random.fold_in(k, i))(keys)


def _scan_body(
    branches: Sequence[_KrausBranch],
    keys: Array,
    carry: tuple[qx.StateVector, Array],
    xs: tuple[_KrausStack, Array, Array, Array],
) -> tuple[tuple[qx.StateVector, Array], Array]:
    """One ``lax.scan`` step: dispatch stack row *xs* to the branch for its base subsystem.

    *branches* is bound by the builder and *keys* by :func:`_run_trajectory` from its own trace.
    """
    op, block_size, branch_index, i = xs
    psi, labels = carry
    psi, labels, sampled = jax.lax.switch(branch_index, branches, op, block_size, psi, labels, _fold_keys(keys, i))
    return (psi, labels), sampled


def _run_trajectory(
    layout: _KrausStackLayout,
    branches: Sequence[_KrausBranch],
    op_stack: _KrausStack,
    psi: qx.StateVector,
    labels: Array,
    key: Array,
) -> tuple[qx.StateVector, Array, Array]:
    """Run the trajectory kernel body; :func:`_build_trajectory_kernel` states the contract.

    *layout* and *branches* are bound by the builder; ``op_stack``, ``psi``, ``labels`` and
    ``key`` are traced arguments.
    """
    ensemble_size = psi.ensemble_size
    if ensemble_size and key.ndim == 0:
        key = jax.random.split(key, ensemble_size[0])
    # Build-time constants stay NumPy: they are baked into the executable as literals, so there
    # is no reason to allocate a device array for them.
    xs = (
        op_stack,
        np.asarray(layout.block_sizes, dtype=np.int32),
        np.asarray(layout.branch_index, dtype=np.int32),
        np.arange(layout.n_ops, dtype=np.int32),
    )
    (psi, labels), sampled = jax.lax.scan(
        partial(_scan_body, branches, key), (psi, labels), xs, unroll=ProgramSimulator._SCAN_UNROLL
    )
    psi = _normalised(psi)
    divisors = layout.outcome_divisors
    if layout.measure_positions:
        outcomes = jnp.stack([sampled[p] // divisors[p] for p in layout.measure_positions], axis=-1)
    else:
        outcomes = jnp.empty((*ensemble_size, 0), dtype=jnp.int32)
    return psi, labels, outcomes


def _normalised(psi: qx.StateVector) -> qx.StateVector:
    """Scale each state to unit norm.

    The bound sampler lets a state's squared norm grow by ``p / b``, the probability of the operator
    it drew over its bound, until a step computes the probabilities and resets it.  That cannot
    overflow in practice: a run of draws from the bounds that multiplies the squared norm by ``G`` has, summed
    over all such runs, probability at most ``1 / G``.
    """
    norm = jnp.linalg.norm(psi.matrix, axis=-1, keepdims=True)
    return qx.StateVector.from_matrix(psi.matrix / norm, tuple(psi.dims))


def _run_empty(
    op_stack: _KrausStack, psi: qx.StateVector, labels: Array, key: Array
) -> tuple[qx.StateVector, Array, Array]:
    """Pass the state through unchanged: the kernel for a program with no operations."""
    return psi, labels, jnp.empty((*psi.ensemble_size, 0), dtype=jnp.int32)


def _reject_differentiation(primals: tuple[Any, ...], tangents: tuple[Any, ...]) -> tuple[Any, Any]:
    """Refuse to differentiate the kernel (its ``custom_jvp`` rule): an error, not a silent zero."""
    raise NotImplementedError(
        "Trajectory simulation is not differentiable: the sampled Kraus index is a discrete "
        "choice, so its gradient would be identically zero. Use DensityMatrixSimulator for gradients."
    )


def _build_trajectory_kernel(layout: _KrausStackLayout) -> _TrajectoryRun:
    """Build the jitted trajectory kernel for a layout.

    The returned ``run(op_stack, psi, labels, key)`` scans the padded Kraus stack with a
    :func:`jax.lax.switch` per operation dispatching on its base subsystem.  Because the stack
    is an *argument*, one compilation serves every parameter value (and every batch) with the
    same ``psi``/``key`` shapes.

    Measurements are handled uniformly by flattening a quantum instrument so that sampling a
    Kraus index also selects an outcome (``index // divisor``).  Per-operation keys are derived
    lazily via ``jax.random.fold_in`` so the key array is never materialised in full.

    **What the kernel closes over.**  Only *layout* and the switch branches derived from it,
    bound explicitly with :func:`functools.partial` (:func:`_build_branch`,
    :func:`_run_trajectory`) so the captured set is readable from the signatures.  A capture is
    read once at trace time and frozen into the executable, which sets two rules: anything that
    varies per call -- the stack, the state, the key -- is an argument, never a capture; and
    nothing outside the layout (``self``, a config read, a clock) is captured, so two kernels
    built from equal layouts are interchangeable.  Background: the JAX guides on
    `jit compilation <https://docs.jax.dev/en/latest/jit-compilation.html>`_ and
    `common gotchas <https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html>`_.

    The kernel carries a ``custom_jvp`` rule that raises, so ``jax.grad`` fails at trace time
    instead of returning a gradient that is silently zero.

    :return: ``run(op_stack, psi, labels, key) -> (final_state_vector, labels, measurement_outcomes)``
        where ``labels`` is ``(*ensemble, layout.label_width)`` and ``measurement_outcomes`` is
        ``(*ensemble, n_measurements)``, both int32.  ``key`` is a scalar PRNG key or a
        per-trajectory key vector.
    """
    if layout.n_ops == 0:
        return _run_empty
    branches = tuple(_build_branch(layout, base, k) for base, k in zip(layout.bases, layout.base_max_k, strict=True))
    run = jax.custom_jvp(partial(_run_trajectory, layout, branches))
    run.defjvp(_reject_differentiation)
    return cast(_TrajectoryRun, jax.jit(run))


def _batched_trajectory_kernel(
    kernel: _TrajectoryRun,
    layout: _KrausStackLayout,
    per_device: int,
    *,
    dtype: Any,
    devices: Sequence[Any],
) -> Callable[[_KrausStack, Array], Array]:
    """Wrap a trajectory kernel in a data-parallel :func:`jax.pmap` over *devices*.

    Each device runs an independent replica of the kernel on ``per_device`` trajectories.
    Trajectories are statistically independent, so no cross-device communication is required:
    per-device memory equals a single-device run.  The zero state is built *inside* the mapped
    function so the full ``(n_devices, per_device, hilbert)`` array is never allocated on one
    device, and only the outcomes are returned, so the final state vectors are freeable
    intermediates that are never gathered back to the host.

    :param kernel: The compiled single-batch kernel to replicate.
    :param layout: The layout the kernel was built from; supplies the evolved dims.
    :param per_device: Trajectories each device runs per call.
    :param dtype: Complex dtype to allocate the per-device zero state in.
    :param devices: The devices to map over.
    :return: ``pkernel(op_stack, device_keys)`` taking the Kraus stack (broadcast to every
        device) and a ``(n_devices, per_device)`` key array, returning outcomes only.
    """

    def run_replica(op_stack: _KrausStack, device_keys: Array) -> Array:
        psi = _zero_state_vector(layout.dims, (per_device,), dtype)
        labels = jnp.zeros((per_device, layout.label_width), dtype=jnp.int32)
        return kernel(op_stack, psi, labels, device_keys)[-1]

    return cast(Callable[[_KrausStack, Array], Array], jax.pmap(run_replica, in_axes=(None, 0), devices=list(devices)))


def _run_batched_kernel(
    pkernel: Callable[[_KrausStack, Array], Array],
    op_stack: _KrausStack,
    num_trajectories: int,
    per_device: int,
    key: Array,
    n_devices: int,
) -> list[Array]:
    """Drive a pmapped kernel over ``num_trajectories`` in fixed-width calls.

    Every call runs at the same width (``n_devices * per_device``) so the compiled kernel is
    reused; the final short call is padded up to that width and its extra rows are sliced off.
    Keys come from :func:`_trajectory_keys` on the *global* trajectory index, so the outcomes
    do not depend on how the work was divided into calls or devices.

    :return: One outcome array per call, already trimmed to the trajectories asked for.
    """
    per_call = n_devices * per_device
    batches: list[Array] = []
    for start in range(0, num_trajectories, per_call):
        this_call = min(per_call, num_trajectories - start)
        batch_keys = _trajectory_keys(key, start, per_call).reshape(n_devices, per_device)
        # pmap re-adds the leading device axis: (n_devices, per_device, n_meas).  Flatten it
        # back to a 1-D ensemble to preserve the return contract.
        batches.append(pkernel(op_stack, batch_keys).reshape(per_call, -1)[:this_call])
    return batches


#: Device memory one ``sample`` batch may occupy, in bytes, when ``batch_size`` is derived.
_BATCH_MEMORY_BUDGET = 256 * 2**20

#: Working-set multiplier over a trajectory's state vector and Kraus set.
_BATCH_WORKING_SET_FACTOR = 4


def _default_batch_size(layout: _KrausStackLayout, dtype: Any, num_trajectories: int, n_devices: int) -> int:
    """Pick a per-device batch width for :meth:`TrajectorySimulator.sample`.

    A step samples its Kraus operator from the probability bounds or, failing that, the reduced
    density matrix of the subsystem, and applies only that one, so a trajectory's working set is its
    state vector plus, at most, its own copy of a ``max_k``-operator Kraus set (with leakage
    sectors, one gathered per trajectory), times a slack factor for the scan carry and the
    intermediates.  The width is what fits that
    into :data:`_BATCH_MEMORY_BUDGET`, never below one trajectory, and never above the
    ``ceil(num_trajectories / n_devices)`` the run needs -- so a small run does not pad itself
    out to a wide batch.  It is a heuristic: XLA's real footprint is not knowable from here, and
    ``batch_size`` stays available to override it.
    """
    itemsize = jnp.dtype(dtype).itemsize
    state = math.prod(layout.dims) * itemsize
    kraus = layout.max_k * layout.d_max**2 * itemsize
    per_trajectory = (state + kraus) * _BATCH_WORKING_SET_FACTOR
    fits = max(1, _BATCH_MEMORY_BUDGET // per_trajectory)
    needed = max(1, -(-num_trajectories // n_devices))
    return int(min(fits, needed))


# ══════════════════════════════════════════════════════════
# Leakage-sector trajectory simulation
# ══════════════════════════════════════════════════════════


class LeakageCoherenceError(ValueError):
    """A program's sector error bound exceeds the tolerance it was given."""


class LeakageSectorTrajectorySimulator(_SampledTrajectorySimulator):
    r"""Trajectory simulator for qutrit programs whose leakage is incoherent, carried by leakage sector.

    A trajectory carries each qutrit's *leakage sector* -- computational (levels 0 and 1) or leaked
    (level 2) -- as a classical label, and its state on **qubits**: a leaked qutrit's qubit is held
    in ``|0>``.  That is ``2**n`` amplitudes for ``n`` qutrits rather than ``3**n``, so a qutrit
    simulation costs about what a qubit one does.

    It simulates each operation followed by an unrecorded measurement of every qutrit's
    leakage sector, :math:`\Delta(\rho) = \sum_s P_s \rho P_s`.  A trajectory samples that
    measurement's outcome, so after each operation its sector is definite, never a superposition
    or a probability, which is why a label per qutrit describes it; leakage and seepage change it
    from one operation to the next.  Each merged operation is written per input sector with
    :func:`quax.sector_kraus`.

    This is exact when no operation leaves a superposition of computational and leaked states:
    incoherent leakage and seepage, relaxation, dephasing, gates on the computational levels, and
    action that depends on whether a partner qutrit is leaked.  When an operation does leave such
    a superposition, the simulator discards it.  :attr:`coherence` bounds the resulting error:
    every outcome distribution is within ``coherence / 2`` of the exact one in total variation
    distance.  The bound is conservative, since a discarded superposition changes outcome
    statistics only if a later operation turns it back into population.  A coherent 1–2 rotation
    makes it large, and thermal excitation through :math:`a^\dagger` small but non-zero.  It is
    computed for the program's operations one at a time, so it depends neither on the gate
    parameters nor on ``max_subsystem_size``.  A merged operation discards superpositions only at
    its end; in numerical checks its bound never exceeded the sum of its parts', so the bound
    still covers the merged simulation, though this is not proven in general.

    **Sectors.**  By default every qutrit is split by leakage, :meth:`quax.Sectors.leakage`, and
    any other qudit is left whole, so a register may mix qubits and qutrits.  Pass ``sectors`` to
    choose per qudit: for instance, leave whole, with :meth:`quax.Sectors.trivial`, a qutrit that
    a coherent 1–2 rotation acts on.  It is then carried on all three levels and keeps that
    coherence exactly, while the other qutrits stay at qubit cost.

    Parametric gates on a split qudit must act on levels that one of its sectors holds -- for
    leakage sectors, gates defined on qubits -- so that they never move a trajectory between
    sectors.

    Measurement outcomes are an instrument's outcome indices, as from :class:`TrajectorySimulator`.
    """

    def __init__(
        self,
        program: Program,
        qubits: Sequence[int] | None = None,
        *,
        noise_model: NoiseModelLike | None = None,
        max_subsystem_size: int = 2,
        evolution_dtype: Any | None = None,
        devices: Sequence[Any] | None = None,
        coherence_tolerance: float = 1e-3,
        sectors: Sequence[qx.Sectors] | None = None,
    ) -> None:
        """Prepare a leakage-sector trajectory simulator.

        :param program: Any Quil program, including measurements and resets, on qutrits and
            other qudits.
        :param qubits: Register order; see :meth:`ProgramSimulator.__init__`.
        :param noise_model: Optional noise model. Instructions with no channel are ideal.
        :param max_subsystem_size: Compressor merge budget; see :class:`TrajectorySimulator`.
        :param evolution_dtype: Complex dtype the sampling kernel evolves in; see
            :class:`TrajectorySimulator`.
        :param devices: Devices :meth:`sample` runs data-parallel across. Defaults to
            ``jax.devices()``.
        :param coherence_tolerance: Largest accepted :attr:`coherence`: twice the largest accepted
            total-variation error of any outcome distribution.
        :param sectors: Each register qudit's :class:`quax.Sectors`, in register order. Defaults to
            leakage sectors for every qutrit and the whole qudit for any other.
        :raises ValueError: If no qudit is split into sectors, *sectors* do not fit the register,
            a parametric gate spans more than one sector of a qudit, or ``evolution_dtype`` is not
            complex.
        :raises LeakageCoherenceError: If :attr:`coherence` exceeds ``coherence_tolerance``.
        """
        super().__init__(
            program,
            qubits,
            noise_model=noise_model,
            max_subsystem_size=max_subsystem_size,
            evolution_dtype=evolution_dtype,
            devices=devices,
            sectors=sectors,
        )
        if not self._layout.labelled_qudits:
            raise ValueError(
                f"No qudit of this register, of dimensions {self.dims}, is split into sectors: with every "
                "qudit whole there is nothing to carry by sector. Use TrajectorySimulator."
            )
        params = jnp.zeros(self.num_parameters)
        parametric = [isinstance(op, ParametricGate) for op in self._resolution.ops]
        for op, subsystem, is_parametric in zip(
            self._resolution.ops, self._resolution.subsystems, parametric, strict=True
        ):
            if is_parametric:
                _check_parametric_gate(op(params), subsystem, self._sectors)
        self.coherence_tolerance = float(coherence_tolerance)
        # The bound is summed over the program's operations before merging: a parametric gate,
        # held to one sector per qudit, contributes nothing, so the sum holds for every parameter
        # value.  The bound of a merged operation would depend on the parameters of the gates
        # merged into it.
        operations = self.resolve(params if self.num_parameters else None)
        contributions = np.array(
            [
                0.0
                if is_parametric or self._layout.unlabelled(tuple(subsystem))
                else float(
                    qx.sector_coherence(
                        _promote_to_register(op, tuple(subsystem), self.dims),
                        tuple(self._sectors[q] for q in subsystem),
                    )
                )
                for (op, subsystem), is_parametric in zip(operations, parametric, strict=True)
            ]
        )
        #: Bound on the diamond-norm distance between the evolution carried by sector and the exact
        #: one: the sum of :func:`quax.sector_coherence` over the program's operations, before
        #: merging.
        self.coherence = float(contributions.sum())
        if self.coherence > self.coherence_tolerance:
            worst = [int(i) for i in np.argsort(contributions)[::-1][:3] if contributions[i] > 0]
            largest = "; ".join(
                f"operation {i} on qudits {tuple(operations[i][1])}: {contributions[i]:.3g}" for i in worst
            )
            raise LeakageCoherenceError(
                f"The sector error bound for this program is {self.coherence:.3g}, above "
                f"coherence_tolerance {self.coherence_tolerance:.3g}. Largest contributions: {largest}. Leave "
                "those qudits whole with sectors=, use TrajectorySimulator, or raise coherence_tolerance if "
                "that error is acceptable."
            )

    def _default_sectors(self, dims: tuple[int, ...]) -> tuple[qx.Sectors, ...]:
        """Give leakage sectors to every qutrit, and leave any other qudit whole."""
        return tuple(qx.Sectors.leakage() if d == 3 else qx.Sectors.trivial(d) for d in dims)

    @property
    def sectors(self) -> tuple[qx.Sectors, ...]:
        """Each register qudit's sectors."""
        return self._sectors

    @property
    def carried_dims(self) -> tuple[int, ...]:
        """Dimensions of the state a trajectory carries: each qudit's carried dimension, a qubit per leakage qutrit."""
        return self._layout.dims

    @property
    def labelled_qudits(self) -> tuple[int, ...]:
        """The register qudits a trajectory keeps a sector label for, in the order of the label columns."""
        return self._layout.labelled_qudits

    def compute(  # type: ignore[override]
        self,
        params: Array | None = None,
        key: Array | None = None,
        initial_state: tuple[qx.StateVector, Array] | None = None,
    ) -> tuple[qx.StateVector, Array, Array]:
        """Run trajectories.

        :param params: Flat parameter vector from :meth:`linearize`; omit for a parameter-free
            program.
        :param key: JAX PRNG key (required): a scalar key runs one trajectory, a batch of keys one
            trajectory each.
        :param initial_state: ``(state, labels)`` to start from: a state on :attr:`carried_dims`,
            and the sector of each of :attr:`labelled_qudits` (for leakage sectors, 1 = leaked, its
            qubit in ``|0>``). Omit to start from the all-zero register.
        :return: ``(state, labels, outcomes)``: the final state on :attr:`carried_dims`, the final
            sector of each of :attr:`labelled_qudits`, ``(*ensemble, len(labelled_qudits))``, and
            the measurement outcomes, ``(*ensemble, n_measurements)``.
        :raises ValueError: If ``key`` is omitted, or ``initial_state`` labels a qudit with no
            sector of it, or has weight outside a qudit's labelled sector (a leaked qutrit's qubit
            not in ``|0>``).  The check is skipped for traced values, under :func:`jax.jit`.
        """
        state, labels = (None, None) if initial_state is None else initial_state
        return self._trajectories(params, key, state, labels)


def _check_parametric_gate(gate: qx.Unitary, subsystem: Sequence[int], sectors: Sequence[qx.Sectors]) -> None:
    """Refuse a parametric gate that could move a trajectory between the sectors of a qudit it acts on.

    A gate defined at a lower dimension than the register acts on each qudit's leading levels and
    as the identity above them.  It keeps the sectors apart, whatever its parameters, when those
    leading levels lie inside one sector of each split qudit -- for leakage sectors, a gate on
    qubits -- so the error bound computed at construction holds for every parameter value.

    :raises ValueError: If the gate's levels on a split qudit span more than one of its sectors.
    """
    for q, levels in zip(subsystem, gate.dims[0], strict=True):
        qudit = sectors[q]
        if qudit.num_sectors == 1:
            continue
        if not any(set(range(levels)) <= set(sector) for sector in qudit.levels):
            raise ValueError(
                f"A parametric gate acts on levels 0 to {levels - 1} of qudit {q}, which span more than one of its "
                "sectors, so its parameters could move a trajectory between sectors coherently. Define parametric "
                "gates on levels one sector holds (for leakage sectors, on qubits), or leave that qudit whole."
            )


__all__ = [
    "DensityMatrixSimulator",
    "LeakageCoherenceError",
    "LeakageSectorTrajectorySimulator",
    "ProgramSimulator",
    "PureStateVectorSimulator",
    "Resolution",
    "TrajectorySimulator",
]
