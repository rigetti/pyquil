.. meta::
   :ai-disclosure ai-provider=Anthropic ai-model=claude-opus-5-5: ai-assisted

.. _virtual_z:

Virtual Z gates
===============

On superconducting processors a rotation about the :math:`Z` axis is not implemented by a control
pulse. It is implemented by redefining the phase reference of every subsequent pulse, a construction
known as the *virtual Z gate* [McKay2017]_. The gate takes no time and introduces no control error,
and for these reasons it underlies the native gate sets of most transmon-based processors.

This page develops the construction in stages. We first introduce frames, the objects that carry
the phase reference in :ref:`Quil-T <quilt>`. We then derive the virtual Z gate from a commutation
identity and survey its generalisations to other sequences of phase-shifted pulses. Next we relate the phase of a frame to the rotation axis of a pulse, which fixes a sign that
the preceding steps leave open. Finally we show that, for the conventional calibration, this sign
makes the compiled ``RZ`` the complex conjugate of the matrix by which the gate is defined
[Smith2016]_, and we examine the consequences for experiments in which compiled gates are combined
with physical evolution.

Frames
------

In Quil-T a pulse is the product of a slowly varying complex envelope and a carrier supplied by a
*frame* [QuilSpec]_. A frame is an oscillator characterised by a frequency :math:`f` and a phase
:math:`\gamma`. The name is that of the rotating frame of reference: in the words of the specification, a
frame "encapsulates any rotating frame relative to which control/readout waveforms may be defined".
The oscillator defines the rotating coordinate system in which the envelope is specified and, when it
is resonant with a qubit, the one in which the state of that qubit is stationary between pulses. A pulse with envelope :math:`I(t) + iQ(t)` played on the frame produces the signal

.. math::
   :label: vz-signal

   s(t) = \mathrm{Re}\left[ \big( I(t) + iQ(t) \big)\, e^{i(2\pi f t + \gamma)} \right] .

The frame persists between pulses, and its oscillator advances whether or not a pulse is being played.
Two pulses on the same frame are therefore phase coherent, and their relative phase is determined
entirely by the state of the frame at the times they are played.

.. figure:: images/virtual_z_frame.png
   :align: center
   :width: 90%

   Top: a pulse is the product of an envelope and the carrier of a frame. Bottom: two pulses with the
   same envelope, played on one frame before and after a ``SHIFT-PHASE`` instruction. The carrier of
   the second pulse is displaced by :math:`\Delta` relative to the oscillator of the frame (grey).

The state of a frame is modified by four instructions. ``SET-PHASE`` and ``SHIFT-PHASE`` assign and
increment :math:`\gamma`; ``SET-FREQUENCY`` and ``SHIFT-FREQUENCY`` assign and increment :math:`f`.
None of them has a duration. It follows from :eq:`vz-signal` that frequency and phase advance the
carrier in the same sense: a frame whose frequency is raised by :math:`\delta` for a time :math:`T`
acquires an additional phase :math:`+2\pi\delta T`, and this is removed by a phase shift of
:math:`-2\pi\delta T`. The statement concerns the signal alone and is independent of any convention
adopted for the qubit.

When the frame is resonant with a qubit transition, a pulse rotates the qubit about an axis in the
equatorial plane of the Bloch sphere. We write

.. math::
   :label: vz-equatorial

   R_\beta(\alpha) = \exp\!\left[ -\frac{i\alpha}{2} \big( \cos\beta\, X + \sin\beta\, Y \big) \right]

for a rotation by an angle :math:`\alpha` about the axis at azimuth :math:`\beta`. The angle
:math:`\alpha` is set by the area of the envelope and the azimuth by the phase of the frame. For a
real envelope we write the azimuth as

.. math::
   :label: vz-sigma

   \beta = \sigma \gamma, \qquad \sigma = \pm 1 ,

and defer the determination of :math:`\sigma` to :ref:`a later section <virtual_z_axis>`. The
construction of the virtual Z gate does not depend on its value.

The virtual Z gate
------------------

Quil defines the rotation about :math:`Z` as [Smith2016]_

.. math::
   :label: vz-rz

   RZ(\theta) = e^{-i\theta Z/2}
   = \begin{pmatrix} e^{-i\theta/2} & 0 \\ 0 & e^{i\theta/2} \end{pmatrix} .

On the Bloch sphere :math:`RZ(\theta)` advances the azimuth of every state by :math:`\theta` and
leaves its polar angle unchanged. A state on the equator is carried along the equator, a general
state precesses on a cone about the :math:`Z` axis, and the poles :math:`\ket{0}` and :math:`\ket{1}`
acquire only a global phase.

.. figure:: images/virtual_z_bloch.png
   :align: center
   :width: 95%

   The action of :math:`RZ(\theta)` on a state on the equator, on a general state, and on the state
   :math:`\ket{0}`. The Bloch vector before the gate is shown dashed and its path in red.

No population is transferred, and the gate is therefore equivalent to a change of the azimuthal
reference against which later rotations are specified. Conjugation by :math:`RZ(\theta)` rotates the equatorial plane about :math:`Z` and so maps one
equatorial rotation to another. Explicitly,

.. math::
   :label: vz-identity

   R_\beta(\alpha)\, RZ(\theta) = RZ(\theta)\, R_{\beta - \theta}(\alpha) .

A Z rotation may therefore be moved past a later pulse at the cost of turning the axis of that pulse
by :math:`-\theta`.

Applying :eq:`vz-identity` repeatedly moves every Z rotation to the end of the program. There it
precedes a measurement in the computational basis, on whose outcome probabilities a diagonal unitary
has no effect, and it may be discarded. What remains is the original sequence of pulses with
modified axes.

.. figure:: images/virtual_z_commutation.png
   :align: center
   :width: 90%

   The virtual Z construction. A rotation :math:`RZ(\theta)` is commuted past all later pulses, each
   of which has its axis turned by :math:`-\theta`, and is discarded in front of the measurement.

By :eq:`vz-sigma`, turning the axes of all later pulses by :math:`-\theta` is achieved by a single
shift of the frame phase by :math:`-\sigma\theta`. The gate is thus a bookkeeping operation in the
control system. It has zero duration, and its accuracy is limited only by the phase resolution of
the oscillator.

Two properties make the construction sufficient for a complete gate set. The first is that a single
calibrated pulse suffices for all single-qubit gates. Following [McKay2017]_, an arbitrary
single-qubit unitary is parametrised, up to a global phase, by three angles,

.. math::
   :label: vz-euler

   U(\theta, \phi, \lambda) = RZ(\phi)\; RX(\theta)\; RZ(\lambda) ,

where, in this paragraph and in the table below only, :math:`\theta` denotes the angle of the
:math:`X` rotation and not the argument of a Z rotation. The identity
:math:`RX(\theta) = RZ(-\tfrac{\pi}{2})\, RX(\tfrac{\pi}{2})\, RZ(\pi - \theta)\, RX(\tfrac{\pi}{2})\,
RZ(-\tfrac{\pi}{2})` then gives

.. math::
   :label: vz-zxzxz

   U(\theta, \phi, \lambda) = RZ\!\left(\phi - \tfrac{\pi}{2}\right) RX\!\left(\tfrac{\pi}{2}\right)
   RZ(\pi - \theta)\; RX\!\left(\tfrac{\pi}{2}\right) RZ\!\left(\lambda - \tfrac{\pi}{2}\right) ,

so that :math:`RX(\pi/2)` is the only physical single-qubit operation required. Every single-qubit
gate costs two pulses, and all three angles are carried by virtual Z gates. On the processor the
sequence consists of two pulses with identical envelopes, separated and surrounded by shifts of the
frame phase.

.. figure:: images/virtual_z_zxzxz.png
   :align: center
   :width: 95%

   The decomposition :eq:`vz-zxzxz` as it is played. The three Z rotations are shifts of the frame
   phase and occupy no time; the two :math:`RX(\pi/2)` pulses share one calibrated envelope and
   differ only in the phase of their carrier. Time runs from left to right, the reverse of the order
   of the operator product.

The angles of some common gates are collected in the table. A compiler may shorten particular cases,
for example :math:`RX(\pi/2)` itself, but the general form applies uniformly.

.. list-table:: Common single-qubit gates in the form :eq:`vz-zxzxz`. Equalities hold up to a
   global phase.
   :header-rows: 1
   :widths: 14 8 8 8 62

   * - Gate
     - :math:`\theta`
     - :math:`\phi`
     - :math:`\lambda`
     - Decomposition
   * - :math:`I`
     - :math:`0`
     - :math:`0`
     - :math:`0`
     - :math:`RZ(-\tfrac{\pi}{2})\, RX(\tfrac{\pi}{2})\, RZ(\pi)\, RX(\tfrac{\pi}{2})\, RZ(-\tfrac{\pi}{2})`
   * - :math:`X`
     - :math:`\pi`
     - :math:`0`
     - :math:`0`
     - :math:`RZ(-\tfrac{\pi}{2})\, RX(\tfrac{\pi}{2})\, RZ(0)\, RX(\tfrac{\pi}{2})\, RZ(-\tfrac{\pi}{2})`
   * - :math:`Y`
     - :math:`\pi`
     - :math:`\tfrac{\pi}{2}`
     - :math:`-\tfrac{\pi}{2}`
     - :math:`RZ(0)\, RX(\tfrac{\pi}{2})\, RZ(0)\, RX(\tfrac{\pi}{2})\, RZ(-\pi)`
   * - :math:`RX(\tfrac{\pi}{2})`
     - :math:`\tfrac{\pi}{2}`
     - :math:`0`
     - :math:`0`
     - :math:`RZ(-\tfrac{\pi}{2})\, RX(\tfrac{\pi}{2})\, RZ(\tfrac{\pi}{2})\, RX(\tfrac{\pi}{2})\, RZ(-\tfrac{\pi}{2})`
   * - :math:`RX(-\tfrac{\pi}{2})`
     - :math:`-\tfrac{\pi}{2}`
     - :math:`0`
     - :math:`0`
     - :math:`RZ(-\tfrac{\pi}{2})\, RX(\tfrac{\pi}{2})\, RZ(\tfrac{3\pi}{2})\, RX(\tfrac{\pi}{2})\, RZ(-\tfrac{\pi}{2})`
   * - :math:`RY(\tfrac{\pi}{2})`
     - :math:`\tfrac{\pi}{2}`
     - :math:`\tfrac{\pi}{2}`
     - :math:`-\tfrac{\pi}{2}`
     - :math:`RZ(0)\, RX(\tfrac{\pi}{2})\, RZ(\tfrac{\pi}{2})\, RX(\tfrac{\pi}{2})\, RZ(-\pi)`
   * - :math:`RY(-\tfrac{\pi}{2})`
     - :math:`-\tfrac{\pi}{2}`
     - :math:`\tfrac{\pi}{2}`
     - :math:`-\tfrac{\pi}{2}`
     - :math:`RZ(0)\, RX(\tfrac{\pi}{2})\, RZ(\tfrac{3\pi}{2})\, RX(\tfrac{\pi}{2})\, RZ(-\pi)`
   * - :math:`H`
     - :math:`\tfrac{\pi}{2}`
     - :math:`\tfrac{\pi}{2}`
     - :math:`\tfrac{\pi}{2}`
     - :math:`RZ(0)\, RX(\tfrac{\pi}{2})\, RZ(\tfrac{\pi}{2})\, RX(\tfrac{\pi}{2})\, RZ(0)`

The second property is that :math:`RZ` commutes with entangling gates that are diagonal in the
computational basis, such as ``CZ``, and passes through them unchanged. For entangling gates that are
not diagonal the frame update must be propagated through the gate; the details depend on the
interaction and are discussed in [McKay2017]_.

The conventional calibration takes :math:`\sigma = +1`. In Quil-T it is a single instruction,

.. code-block:: text

   DEFCAL RZ(%theta) q:
       SHIFT-PHASE q "<drive frame>" -1*%theta

and the same form, a phase shift of :math:`-\theta`, is used by other pulse-level frameworks. With
this calibration the operation applied to the qubit is

.. math::
   :label: vz-compiled

   RZ_\text{compiled}(\theta) = RZ(\sigma\theta) ,

which is the defined gate if :math:`\sigma = +1` and its inverse if :math:`\sigma = -1`.

Phase-shifted pulses and other decompositions
---------------------------------------------

The virtual Z gate is one instance of a more general technique, analysed systematically in
[Chen2023]_. The primitive operation is the *phase-shifted pulse*: a calibrated rotation by a fixed
angle :math:`\alpha` whose axis is placed at an arbitrary azimuth by the phase of the frame,

.. math::
   :label: vz-pmw

   R_\beta(\alpha) = RZ(\beta)\; RX(\alpha)\; RZ(-\beta) .

One calibrated envelope thus provides a continuous one-parameter family of gates, and the azimuth is
set with the precision of the oscillator. A compilation scheme is a rule for writing an arbitrary
single-qubit unitary as a product of such pulses. In these terms the decomposition :eq:`vz-zxzxz` is

.. math::
   :label: vz-residual

   RZ(a)\, RX(\tfrac{\pi}{2})\, RZ(b)\, RX(\tfrac{\pi}{2})\, RZ(c)
   = RZ(a + b + c)\; R_{-(b+c)}(\tfrac{\pi}{2})\; R_{-c}(\tfrac{\pi}{2}) ,

that is, two phase-shifted pulses followed by a residual Z rotation. Two pulses carry only two
parameters, and the residual rotation supplies the third. It is never executed. It is absorbed into
the frame and so into the azimuths of all later pulses, which is the virtual Z construction viewed
from the other side.

The residual rotation must, however, be carried through every subsequent two-qubit gate. This is
possible when the gate :math:`V` is a *phase carrier*, meaning that for all :math:`\theta_0,
\theta_1` there exist :math:`\phi_0, \phi_1` such that

.. math::
   :label: vz-carrier

   V \big( RZ(\theta_0) \otimes RZ(\theta_1) \big) = \big( RZ(\phi_0) \otimes RZ(\phi_1) \big)\, V .

The phase carriers are the gates whose matrix elements have the moduli of a permutation matrix, the
permutation commuting with the simultaneous flip of both bits [Chen2023]_. ``CZ``, ``CPHASE``,
``ISWAP`` and ``SWAP`` are of this kind; for ``ISWAP`` and ``SWAP`` the two frames are exchanged as
they pass through the gate. ``CNOT``, :math:`\sqrt{\mathrm{iSWAP}}` and general members of the fSim
family are not, and for a gate set built on one of these the virtual Z scheme cannot be applied
directly.

Decompositions without a residual rotation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The restriction is removed by spending a third pulse. Write a general element of :math:`SU(2)` as

.. math::
   :label: vz-su2

   U(a, b, c) = \begin{pmatrix} e^{ia} \cos c & -e^{-ib} \sin c \\ e^{ib} \sin c & e^{-ia} \cos c
   \end{pmatrix} .

Then, up to a global phase,

.. math::
   :label: vz-pmw3

   U(a, b, c) = R_{\beta_1}(\tfrac{\pi}{2})\; R_{\beta_2}(\pi)\; R_{\beta_3}(\tfrac{\pi}{2}),
   \qquad \beta_1 = b - a, \quad \beta_2 = b - c + \pi, \quad \beta_3 = a + b .

The three parameters of the gate appear as three azimuths, no rotation remains to be carried, and the
scheme is therefore compatible with any two-qubit gate. Three is the minimum number of fixed-angle
pulses, since :math:`SU(2)` has three real dimensions. The price is a calibrated :math:`\pi` pulse in
addition to the :math:`\pi/2` pulse, and one more pulse per gate. Two variants trade these costs
differently. Splitting the :math:`\pi` pulse into two :math:`\pi/2` pulses at the same azimuth
:math:`\beta_2` gives a four-pulse scheme that requires only the :math:`\pi/2` calibration.
Alternatively, two pulses suffice if the rotation angle of one of them is allowed to vary,

.. math::
   :label: vz-pmw2

   U(a, b, c) = R_{\beta_1}(2c - \pi)\; R_{\beta_2}(\pi),
   \qquad \beta_1 = b - a - \tfrac{3\pi}{2}, \quad \beta_2 = b - \tfrac{3\pi}{2} ,

at the cost of calibrating a pulse for every rotation angle.

Virtual rotations about other axes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The residual rotation need not be about :math:`Z`. For any axis :math:`\hat{n}` and any single-qubit
unitary :math:`U` there exist an angle :math:`\theta` and azimuths :math:`\beta_1, \beta_2` such
that [Chen2023]_

.. math::
   :label: vz-virtual-r

   U = R_{\hat{n}}(\theta)\; R_{\beta_1}(\tfrac{\pi}{2})\; R_{\beta_2}(\tfrac{\pi}{2}) ,

where :math:`R_{\hat{n}}(\theta)` is a rotation by :math:`\theta` about :math:`\hat{n}`. A processor
that supports virtual Z gates therefore supports virtual rotations about any axis. The axis is chosen
to suit the entangling gate: the two-pulse economy of the virtual Z scheme extends from phase
carriers to gates that carry rotations about some other axis through them, which include gates
locally equivalent to ``CZ`` such as ``CNOT``, the cross-resonance gate and the Mølmer–Sørensen gate.

.. list-table:: Compilation schemes for single-qubit gates built from phase-shifted pulses, after
   Table I of [Chen2023]_.
   :header-rows: 1
   :widths: 30 26 16 28

   * - Scheme
     - Pulses per gate
     - Residual rotation
     - Compatible two-qubit gates
   * - Virtual Z, :eq:`vz-residual`
     - two :math:`\pi/2`
     - about :math:`Z`
     - phase carriers
   * - Virtual Z, :eq:`vz-euler`
     - one of variable angle
     - about :math:`Z`
     - phase carriers
   * - Three pulses, :eq:`vz-pmw3`
     - :math:`\pi/2`, :math:`\pi`, :math:`\pi/2`
     - none
     - all
   * - Four pulses
     - four :math:`\pi/2`
     - none
     - all
   * - Two pulses, :eq:`vz-pmw2`
     - one of variable angle, one :math:`\pi`
     - none
     - all
   * - Virtual R, :eq:`vz-virtual-r`
     - two :math:`\pi/2`
     - about :math:`\hat{n}`
     - gates that carry rotations about :math:`\hat{n}`

The azimuths in this section are those of the rotation axes. Their relation to the phase of the
frame is the subject of the next section, and it affects every scheme in the same way.

.. _virtual_z_axis:

The rotation axis
-----------------

The value of :math:`\sigma` follows from the Hamiltonian of the driven qubit. By a convention that is
essentially universal, and that Quil assumes in naming :math:`\ket{0}` the ground state and
:math:`\ket{1}` the excited state [QuilSpec]_, the computational state :math:`\ket{0}` is the state of
lower energy. Together with :math:`Z\ket{0} = +\ket{0}`, this determines the Hamiltonian of a
transition of angular frequency :math:`\omega` completely (:math:`\hbar = 1`):

.. math::
   :label: vz-h0

   H_0 = -\frac{\omega}{2} Z .

The coefficient of :math:`Z` is negative because the excited state has the higher energy. Free
evolution is :math:`e^{-iH_0 t} = RZ(-\omega t)`, and the Bloch vector precesses clockwise when viewed
from the :math:`+Z` axis.

Consider a resonant frame with :math:`\gamma = 0`, coupled to the qubit through :math:`X`. From
:eq:`vz-signal`,

.. math::

   H_\text{lab} = -\frac{\omega}{2} Z + \big[ I(t) \cos\omega t - Q(t) \sin\omega t \big]\, X .

In the interaction picture defined by :math:`H_0`, the operator :math:`X` becomes
:math:`X\cos\omega t + Y\sin\omega t`. Discarding the terms that oscillate at :math:`2\omega` (the
rotating-wave approximation; see [Krantz2019]_) gives

.. math::
   :label: vz-hrot

   H_\text{rot} = \frac{I(t)}{2}\, X - \frac{Q(t)}{2}\, Y .

A frame phase :math:`\gamma` multiplies the envelope by :math:`e^{i\gamma}`. For a real envelope
:math:`I(t)` this yields

.. math::

   H_\text{rot} = \frac{I(t)}{2} \big( \cos\gamma\, X - \sin\gamma\, Y \big) ,

a rotation about the axis at azimuth :math:`-\gamma`. The same result is obtained in [Chen2023]_. Hence

.. math::
   :label: vz-sigma-physical

   \sigma = -1 \quad \text{for} \quad H_0 = -\frac{\omega}{2} Z .

Had the Hamiltonian been :math:`H_0 = +\tfrac{\omega}{2} Z`, the operator :math:`X` would become
:math:`X\cos\omega t - Y\sin\omega t`, the sign of the :math:`Y` term in :eq:`vz-hrot` would be
reversed, and one would find :math:`\sigma = +1`.

.. figure:: images/virtual_z_conventions.png
   :align: center
   :width: 90%

   The rotation axis of a resonant pulse (coloured arrow) and the sense of free precession (dark
   arrow). Left: a qubit whose ground state is :math:`\ket{0}`. A frame phase :math:`\gamma` places
   the axis at azimuth :math:`-\gamma`, measured from :math:`+X` towards :math:`+Y`. Right: the
   mirror image, described by :math:`H_0 = +\tfrac{\omega}{2} Z`, in which the axis lies at
   :math:`+\gamma`.

The two descriptions are related by complex conjugation, and each is internally consistent. The
second has a definite lineage. It is the form of the Jaynes–Cummings Hamiltonian of quantum optics,
in which the excited state of the atom is the eigenstate of :math:`\sigma_z` with eigenvalue
:math:`+1`, and it entered the literature of superconducting circuits with the founding papers of
circuit quantum electrodynamics. The qubit term of Eq. (1) of [Blais2004]_ is
:math:`+\tfrac{\hbar\Omega}{2}\sigma_z`, and [Wallraff2004]_ denotes the ground and excited states
:math:`\ket{\downarrow}` and :math:`\ket{\uparrow}` and writes the qubit term as
:math:`+\tfrac{\hbar\omega_a}{2}\sigma_z`. Within that literature the sign is consistent with the
labelling of the states. The mirror image appears when its results are transcribed into the notation
of quantum computation by identifying :math:`\sigma_z` with :math:`Z` while retaining
:math:`\ket{0}`, the eigenstate of :math:`Z` with eigenvalue :math:`+1`, as the ground state.

Derivations of the virtual Z gate that begin from :math:`H_0 = -\tfrac{\omega}{2} Z` can arrive at
the same assignment of axes by writing the drive with the opposite sense of phase. In Eq. (7) of
[McKay2017]_ the drive is :math:`\Omega(t)\cos(\omega_D t - \gamma)`, which rotates the qubit about
the axis at :math:`+\gamma`, whereas the carrier of :eq:`vz-signal` is
:math:`\cos(2\pi f t + \gamma)`. The need to keep track of such signs is long established in magnetic
resonance [Levitt1997]_.

The sign of the compiled gate
-----------------------------

Combining :eq:`vz-compiled` with :eq:`vz-sigma-physical`, a processor whose frames obey
:eq:`vz-signal` and whose calibration is ``SHIFT-PHASE -θ`` applies

.. math::
   :label: vz-conjugate

   RZ_\text{compiled}(\theta) = RZ(-\theta) = e^{+i\theta Z/2} = RZ(\theta)^{*}

in the basis in which :math:`\ket{0}` is the ground state. The compiled gate is the complex conjugate
of the matrix :eq:`vz-rz`. Equivalently, :math:`RZ(\theta)` is defined to advance the phase of
:math:`\ket{1}` relative to :math:`\ket{0}` by :math:`+\theta`, and the compiled gate advances it by
:math:`-\theta`, where :math:`\ket{1}` is the state that readout reports as 1.

This reversal is not an error in a single gate, because it acts coherently on the entire gate set.
The pulse :math:`RX(\pi/2)` is calibrated directly and is unaffected. Negating the argument of every :math:`RZ` in
:eq:`vz-zxzxz`, and using :math:`RZ(-\theta) = RZ(\theta)^{*}` together with
:math:`RX(\pi/2)^{*} = Z\, RX(\pi/2)\, Z`, one finds that every single-qubit gate is transformed as

.. math::
   :label: vz-mirror-1q

   U \;\longmapsto\; Z\, U^{*} Z ,

where the asterisk denotes complex conjugation and not the adjoint. ``CZ`` is real and diagonal; it
is equal to its own conjugate and commutes with :math:`Z \otimes Z`. A circuit :math:`C` on :math:`n`
qubits is therefore executed as

.. math::
   :label: vz-mirror

   C \;\longmapsto\; \mathcal{M}(C) = Z^{\otimes n}\, C^{*}\, Z^{\otimes n} .

The same transformation applies to every scheme built from phase-shifted pulses, since reversing the
azimuth of a pulse gives :math:`R_{-\beta}(\alpha) = Z\, R_\beta(\alpha)^{*} Z`.

We refer to :math:`\mathcal{M}` as the *mirror map* and to the transformed gates as the mirrored gate
set. It is the gate set that the definitions of Quil would yield for a qubit with
:math:`H_0 = +\tfrac{\omega}{2} Z`.

The mirror map leaves the statistics of every circuit unchanged. For a circuit applied to
:math:`\ket{0 \dots 0}` and measured in the computational basis,

.. math::
   :label: vz-invariance

   \left| \bra{x} Z^{\otimes n} C^{*} Z^{\otimes n} \ket{0} \right|^2
   = \left| \bra{x} C^{*} \ket{0} \right|^2
   = \left| \bra{x} C \ket{0} \right|^2 ,

since the operators :math:`Z` contribute only signs and conjugation preserves moduli. The value of
:math:`\sigma` is consequently unobservable in any experiment composed solely of compiled gates and
measurements, and in that sense :eq:`vz-conjugate` expresses a convention rather than a defect.
The convention acquires observable content only when compiled gates are combined with an operation
whose sign is fixed independently.

Experimental determination
--------------------------

The sign :math:`\sigma` can be measured by comparing a compiled ``RZ`` with a physical rotation about
:math:`Z` of known sign. A deliberately detuned frame provides one. Let the frame frequency exceed the
qubit frequency by :math:`\delta`. In the frame rotating with the drive, the qubit Hamiltonian is
:math:`-\tfrac{\omega}{2} Z + \tfrac{\omega + 2\pi\delta}{2} Z = \pi\delta\, Z`, so that an interval
:math:`T` applies

.. math::
   :label: vz-detuned

   e^{-i(2\pi\delta T) Z/2} = RZ(+2\pi\delta T) .

The result rests on two premises: that :math:`\ket{1}` is the excited state, and that a larger frame
frequency corresponds to a higher radio frequency.

A Ramsey sequence with a compiled ``RZ`` inserted before the second pulse compares the two rotations:

.. code-block:: text

   DECLARE ro BIT[1]
   DECLARE theta REAL[1]
   SHIFT-FREQUENCY q "<drive frame>" δ     # detune the frame
   RX(pi/2) q
   DELAY q "<drive frame>" t               # precession relative to the frame
   RZ(theta[0]) q                          # the compiled gate under test
   RX(pi/2) q
   SHIFT-FREQUENCY q "<drive frame>" -δ    # restore the frame
   MEASURE q ro[0]

By :eq:`vz-compiled` and :eq:`vz-detuned` the excited-state population is

.. math::
   :label: vz-fringe

   P(1) = \cos^2\!\left( \frac{2\pi\delta T + \sigma\theta}{2} \right) ,

a fringe in :math:`\theta` whose maximum lies at :math:`\theta^{*} = -\sigma \cdot 2\pi\delta T`,
the angle at which the compiled gate cancels the precession.

.. figure:: images/virtual_z_ramsey.png
   :align: center
   :width: 100%

   The fringe :eq:`vz-fringe` for :math:`2\pi\delta T = 45°` and three frame detunings. Markers
   indicate the maxima. Left: :math:`\sigma = +1`. Right: :math:`\sigma = -1`. The maxima for
   :math:`+\delta` and :math:`-\delta` are interchanged.

The position of a single maximum depends on the accuracy of the calibrated qubit frequency and on any
constant phase contributed by the pulses. Both contributions cancel in the difference between the
maxima for :math:`+\delta` and :math:`-\delta`, which gives the estimator

.. math::
   :label: vz-estimator

   \hat{\sigma} = - \frac{\theta^{*}(+\delta) - \theta^{*}(-\delta)}{4\pi\delta T} ,

where :math:`T` is the interval between the centres of the two pulses, the frame being detuned for
the duration of the pulses as well.

That a positive angle cancels the precession can be anticipated from the frame alone, without
reference to the qubit. A frame detuned by :math:`+\delta` for a time :math:`T` acquires the phase :math:`+2\pi\delta T`,
which is removed by ``SHIFT-PHASE`` :math:`-2\pi\delta T`, and this is by definition the calibrated
``RZ(+2πδT)``. The convention enters only in the name given to the rotation that has been undone.

The second premise can be verified separately. The anharmonicity of a transmon is negative, so the
:math:`\ket{1} \to \ket{2}` transition must be found below the qubit frequency on the
frame-frequency axis.

Interaction with physical parameters
------------------------------------

Experiments that are composed of compiled gates alone are insensitive to :math:`\sigma`, by
:eq:`vz-invariance`. The situation changes when a program contains evolution that is not a compiled
gate, such as an idle period during which the qubits evolve under a detuning or a residual coupling.
That evolution is physical and is not subject to the mirror map, whereas the gates surrounding it
are.

.. figure:: images/virtual_z_gates_vs_physics.png
   :align: center
   :width: 100%

   Simulated outcome distributions of a random three-qubit circuit for :math:`\sigma = +1` (blue) and
   :math:`\sigma = -1` (red). Left: compiled gates only; the distributions coincide. Right: the same
   circuit with a 300 ns idle period during which one qubit is detuned by 400 kHz and two qubits are
   coupled by 200 kHz of :math:`ZZ`. The idle evolution is identical in the two cases, and the
   distributions differ.

The transformation of physical parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The mirror map is multiplicative, :math:`\mathcal{M}(AB) = \mathcal{M}(A)\,\mathcal{M}(B)`, and an
involution, :math:`\mathcal{M}(\mathcal{M}(A)) = A`. Consider physical evolution
:math:`V = e^{-iHt}` placed between gates :math:`G_1` and :math:`G_2`. The gates are executed as
their mirror images and the evolution as itself, so the operation performed is

.. math::

   \mathcal{M}(G_2)\; V\; \mathcal{M}(G_1) = \mathcal{M}\big( G_2\; \mathcal{M}(V)\; G_1 \big) .

By :eq:`vz-invariance` its outcome probabilities are those of the defined gates acting around
:math:`\mathcal{M}(V)`. An analysis that assumes the defined matrices therefore infers the evolution

.. math::
   :label: vz-hseen

   \mathcal{M}\big( e^{-iHt} \big) = e^{-i H' t},
   \qquad H' = - Z^{\otimes n} H^{*} Z^{\otimes n} .

We call :math:`H` the physical Hamiltonian and :math:`H'` the gate-referred Hamiltonian. For a Pauli
string :math:`P`, complex conjugation contributes a factor :math:`-1` for each :math:`Y`, and
conjugation by :math:`Z^{\otimes n}` a factor :math:`-1` for each :math:`X` and each :math:`Y`.
Including the overall sign in :eq:`vz-hseen`,

.. math::
   :label: vz-pauli-rule

   P \;\longmapsto\; -(-1)^{n_X(P)}\, P ,

where :math:`n_X(P)` is the number of :math:`X` operators in :math:`P`. A term of the Hamiltonian
retains its sign if and only if its Pauli string contains an odd number of :math:`X` operators.

.. figure:: images/virtual_z_pauli_rule.png
   :align: center
   :width: 85%

   Coefficients of an example two-qubit Hamiltonian (blue) and of the corresponding gate-referred
   Hamiltonian :math:`H'` (red), computed from :eq:`vz-hseen`.

Thus a detuning (:math:`Z`), a coherent :math:`Y` error, and couplings of the form :math:`ZZ`,
:math:`XX` and :math:`YY` change sign between the two descriptions, whereas an :math:`X` over-rotation
and terms such as :math:`XZ` and :math:`XY` do not. The rule presupposes the gauge in which the
calibrated ``RX`` defines the :math:`X` axis. Dissipative dynamics are unaffected: a jump operator
:math:`L` is mapped to :math:`Z L^{*} Z`, which leaves the rates of relaxation, dephasing and
stochastic Pauli errors unchanged. Magnitudes, and hence fidelities and error rates, are likewise
invariant.

The rule :eq:`vz-pauli-rule` is its own inverse, so the same prescription converts a Hamiltonian in
either direction.

Implications
~~~~~~~~~~~~

Quantities that remain within the gate-referred description require no correction. A coherent
:math:`Z` error inferred from compiled gates is correctly compensated by a compiled ``RZ``, and a
noise model learned through compiled gates correctly predicts the outcomes of compiled circuits. A
correction by :eq:`vz-pauli-rule` is required whenever a signed quantity passes between the two
descriptions. This occurs when a learned Hamiltonian is interpreted physically, for instance as the
direction of a frequency offset or the sign of a coupling; when physical parameters are supplied to a
gate-level simulation that is compared with measured data; and when an inferred error is converted
into an update of a frame frequency, a flux bias or a pulse detuning.

At the pulse level the ambiguity is avoided by reasoning in terms of the frame. The statement that a
positive frequency offset of the drive is cancelled by a negative phase shift of the drive holds in
every convention, and ``RZ(θ)`` may always be read as ``SHIFT-PHASE -θ``. Where signed physical
quantities are reported, it is sufficient to state the convention explicitly: that the compiled
``RZ(θ)`` is :math:`e^{+i\theta Z/2}` in the basis in which :math:`\ket{0}` is the ground state, or
equivalently that the gate set is that of :math:`H_0 = +\tfrac{\omega}{2} Z`.

References
----------

.. [McKay2017] D. C. McKay, C. J. Wood, S. Sheldon, J. M. Chow and J. M. Gambetta, "Efficient Z gates
   for quantum computing", `Phys. Rev. A 96, 022330 (2017) <https://arxiv.org/abs/1612.00858>`_.

.. [Levitt1997] M. H. Levitt, "The signs of frequencies and phases in NMR", `J. Magn. Reson. 126,
   164 (1997) <https://doi.org/10.1006/jmre.1997.1161>`_.

.. [Krantz2019] P. Krantz, M. Kjaergaard, F. Yan, T. P. Orlando, S. Gustavsson and W. D. Oliver, "A
   quantum engineer's guide to superconducting qubits", `Appl. Phys. Rev. 6, 021318 (2019)
   <https://arxiv.org/abs/1904.06560>`_.

.. [Smith2016] R. S. Smith, M. J. Curtis and W. J. Zeng, "A practical quantum instruction set
   architecture", `arXiv:1608.03355 <https://arxiv.org/abs/1608.03355>`_.

.. [Chen2023] J. Chen, D. Ding, C. Huang and Q. Ye, "Compiling arbitrary single-qubit gates via the
   phase-shifts of microwave pulses", `Phys. Rev. Research 5, L022031 (2023)
   <https://arxiv.org/abs/2105.02398>`_.

.. [QuilSpec] "Quil: a portable quantum instruction language", language specification including
   Quil-T, `quil-lang.github.io <https://quil-lang.github.io/>`_.

.. [Blais2004] A. Blais, R.-S. Huang, A. Wallraff, S. M. Girvin and R. J. Schoelkopf, "Cavity quantum
   electrodynamics for superconducting electrical circuits: an architecture for quantum computation",
   `Phys. Rev. A 69, 062320 (2004) <https://arxiv.org/abs/cond-mat/0402216>`_.

.. [Wallraff2004] A. Wallraff, D. I. Schuster, A. Blais, L. Frunzio, R.-S. Huang, J. Majer, S. Kumar,
   S. M. Girvin and R. J. Schoelkopf, "Strong coupling of a single photon to a superconducting qubit
   using circuit quantum electrodynamics", `Nature 431, 162 (2004)
   <https://arxiv.org/abs/cond-mat/0407325>`_.
