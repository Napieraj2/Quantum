"""Sample the proposal's two-pass exchange and exact Eve likelihood.

Phase scrambling, encoding, and decoding follow Papadopoulos and Linvill,
§4.1, Eqs. (1)–(3). Each block uses the hidden-check variant in §6.1.
https://arxiv.org/abs/2404.12507v2

Proposal §2 uses the source error rates from Erven et al., §4, as inputs to
its simulated per-leg Pauli channel. The focused notebook draws a fresh
independent basis at every interception (λ=1). The paired sweep also uses
persistent bases with a per-signal redraw probability of λ=0.1.
https://arxiv.org/abs/0901.0960v2
"""

from functools import cache

import numpy as np
from scipy.special import logsumexp

from .alarm_statistics import check_error_weights


# Proposal §2 (Napieraj and Chuang, 2026) uses a four-bit secret, half-block
# checks, and 99% confidence for a guess. See validation/MODEL_NOTES.md.
CHECKS_PER_ATTEMPT = 4
RECOVERY_CONFIDENCE = 0.99
# Numerical safeguards for probabilities in the project implementation below.
_TINY = np.finfo(float).tiny
_NEAR_ONE = 1 - 16 * np.finfo(float).eps
# Proposal §2 specifies X/Z measurements. Here 0/1 are Z outcomes, 2/3 are X
# outcomes, and -1 means no record.
_EIGENSTATES = np.array([[1, 0], [0, 1], [1, 1], [1, -1]], dtype=complex)
_EIGENSTATES[2:] /= np.sqrt(2)


def _validate_recovery_confidence(value):
    confidence = np.asarray(value, dtype=float)
    if confidence.ndim != 0 or not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("recovery_confidence must be a finite scalar between zero and one")
    return float(confidence)


# Project bit ordering for the integer block word in Papadopoulos and Linvill, §4.1.
def _bits(width):
    return (np.arange(2**width)[:, None] >> np.arange(width - 1, -1, -1)) & 1


# Alice's local phase rotations follow Papadopoulos and Linvill, §4.1, Eq. (2).
def _rotations(qubits):
    dimension = 2**qubits
    weights = 2 ** np.arange(qubits - 1, -1, -1)
    if qubits == 16:
        # Reduce the angle before taking the exponential to keep precision.
        periods = 2 ** np.arange(1, qubits + 1)
        return np.exp(2j * np.pi * (np.arange(dimension)[:, None] % periods) / periods)
    return np.exp(2j * np.pi * np.outer(np.arange(dimension), weights) / dimension)


# Proposal §2 puts Pauli X, Z, or identity before Eve on each leg.
def _sample_paulis(states, rng, q_z, q_x):
    draws = rng.random(states.shape[:-1])
    flip = draws < q_z
    states[flip] = states[flip, ::-1]
    phase_flip = (draws >= q_z) & (draws < q_z + q_x)
    states[phase_flip, 1] *= -1


# Proposal §2 specifies independent hits by sequential X/Z intercept-resend
# devices. The record selection supports the likelihood reduction below.
def _measure_resend(states, records, hit, x_basis, rng, *, keep_first):
    """Replace selected signals with measured eigenstates and retain the record."""
    measured = states[hit]
    p_zero = np.where(x_basis, abs(measured.sum(axis=1))**2 / 2, abs(measured[:, 0])**2)
    outcome = rng.random(len(p_zero)) >= p_zero.clip(0, 1)
    codes = 2 * x_basis + outcome
    states[hit] = _EIGENSTATES[codes]
    if keep_first:
        current = records[hit]
        codes = np.where(current == -1, codes, current)
    records[hit] = codes


def _intercept_leg(states, rng, rate, eve_z_probabilities, keep_first):
    """Sample every Eve, retaining the first or last record on each signal."""
    records = np.full(states.shape[:-1], -1, dtype=np.int8)
    if not np.any(rate):
        return records
    for p_z in eve_z_probabilities:
        hit = rng.random(records.shape) < rate
        x_basis = rng.random(hit.sum()) >= p_z
        _measure_resend(states, records, hit, x_basis, rng, keep_first=keep_first)
    return records


def _init_basis_state(rng, trials, eve_z_probabilities):
    """Draw each persistent Eve basis from its stationary distribution."""
    p_z = np.asarray(eve_z_probabilities, dtype=float)
    return (rng.random((trials, len(p_z))) >= p_z).astype(np.int8)


def _intercept_leg_sticky(
    states, rng, rate, eve_z_probabilities, redraw_probability,
    basis_state, keep_first,
):
    """Apply one chronological leg while carrying Eve bases between signals."""
    trials, signals, _ = states.shape
    records = np.full((trials, signals), -1, dtype=np.int8)
    for signal in range(signals):
        for eve, p_z in enumerate(eve_z_probabilities):
            hit = rng.random(trials) < rate
            if hit.any():
                basis = basis_state[hit, eve]
                _measure_resend(
                    states[:, signal], records[:, signal], hit, basis, rng,
                    keep_first=keep_first,
                )

            # Proposal §2 redraws after each passing signal, including a skip.
            redraw = rng.random(trials) < redraw_probability
            if redraw.any():
                basis_state[redraw, eve] = (
                    rng.random(redraw.sum()) >= p_z
                ).astype(np.int8)
    return records


# Periodic expansion of the Fourier projection in Papadopoulos and Linvill, §4.1, Eq. (3).
def _null_decoding_probabilities_8(coherence, rotations):
    """Expand the periodic local factors without an outcome×qubit tensor."""
    payload_count = coherence.shape[-2]
    batch_count = int(np.prod(coherence.shape[:-2]))
    # Bound the largest recurrence array near 16 MiB of float64.
    payload_chunk = max(1, (1 << 21) // (batch_count * len(rotations)))
    payload_chunk = min(payload_count, payload_chunk)
    averaged = np.zeros(coherence.shape[:-2] + (len(rotations),))
    for start in range(0, payload_count, payload_chunk):
        selected = coherence[..., start:start + payload_chunk, :]
        probabilities = np.ones(selected.shape[:-1] + (1,))
        for signal in range(8):
            span = 1 << signal
            factor = (
                selected[..., signal, None]
                * rotations[:span, signal].conj()
            ).real
            factor += 0.5
            expanded = np.empty(selected.shape[:-1] + (2 * span,))
            np.multiply(probabilities, factor, out=expanded[..., :span])
            # The second half-period flips the local contribution's sign.
            np.subtract(1, factor, out=factor)
            np.multiply(probabilities, factor, out=expanded[..., span:])
            probabilities = expanded
        averaged += probabilities.sum(axis=-2) / payload_count
    return averaged


# Project density-matrix calculation using the proposal §2 Pauli channel and
# the decoder from Papadopoulos and Linvill, §4.1, Eq. (3).
def _null_coherence(phases, candidates, rotations, q_z, q_x):
    # A local Pauli channel leaves equatorial states with diagonals (1/2, 1/2).
    # Its only changing entry is the coherence rho[1, 0]. Rates may vary over
    # the batch dimensions but are shared across a block's local signals.
    scale = 1 - q_z - 2 * q_x
    first_scale = second_scale = scale
    first_flip = second_flip = q_z
    if np.ndim(scale):
        first_scale = np.asarray(scale)[..., None]
        first_flip = np.asarray(q_z)[..., None]
        second_scale = first_scale[..., None, :]
        second_flip = first_flip[..., None, :]
    coherence = phases / 2
    coherence = first_scale * coherence + first_flip * coherence.conj()
    coherence = coherence[..., None, :] * rotations[candidates]
    coherence = second_scale * coherence + second_flip * coherence.conj()
    coherence *= phases.conj()[..., None, :]
    return coherence


def _null_decoding_probabilities(phases, candidates, rotations, q_z, q_x):
    """Average Bob's null outcome probabilities over unknown payload values."""
    coherence = _null_coherence(phases, candidates, rotations, q_z, q_x)
    if phases.shape[-1] == 8:
        return _null_decoding_probabilities_8(coherence, rotations)
    # A Fourier basis vector factors into local phase states. Projection of the
    # product density onto that vector is the product of local probabilities.
    probabilities = (0.5 + (coherence[..., None, :] * rotations.conj()).real).prod(axis=-1)
    return probabilities.mean(axis=-2)


# Apply the Z-control assignment probabilities from Gate_Baseline.ipynb.
def _readout_distribution(probabilities, readout_errors):
    """Apply an independent 0↔1 measurement error to each decoded bit."""
    p01, p10 = readout_errors
    assignment = np.array([[1 - p01, p01], [p10, 1 - p10]])
    stride = 1
    while stride < probabilities.shape[-1]:
        pairs = probabilities.reshape(probabilities.shape[:-1] + (-1, 2, stride))
        probabilities = np.einsum("...bs,bt->...ts", pairs, assignment).reshape(probabilities.shape)
        stride *= 2
    return probabilities


# Use the periodic Fourier factors in Papadopoulos and Linvill, §4.1, Eq. (3).
def _decode_wide_block(states, rotations, rng):
    """Sample the Fourier measurement from its least significant bit upward."""
    coherence = states[..., 1] * states[..., 0].conj()
    outcomes = np.zeros(coherence.shape[:-1], dtype=int)
    draws = rng.random(coherence.shape)
    for signal in range(coherence.shape[-1]):
        # Only the lowest signal + 1 bits affect this local factor. Summing
        # over later bits leaves a normalized conditional on the known suffix.
        rotation = rotations[outcomes, signal]
        p_zero = 0.5 + (coherence[..., signal] * rotation.conj()).real
        bit = draws[..., signal] >= p_zero.clip(0.0, 1.0)
        outcomes |= bit.astype(int) << signal
    return outcomes


# Proposal §2's joint score needs only the outcomes consistent with the
# observed checks. Each summand is a Fourier projection as in §4.1, Eq. (3).
def _fourier_pattern_probability(coherence, rotations, outcomes):
    """Sum over output completions and average over possible encoded payloads."""
    output_phases = rotations[outcomes].conj()
    probabilities = np.ones(coherence.shape[:-1] + (outcomes.shape[-1],))
    for signal in range(coherence.shape[-1]):
        local = coherence[..., signal, None]
        rotation = output_phases[..., None, :, signal]
        probabilities *= 0.5 + (local * rotation).real
    return probabilities.sum(axis=-1).mean(axis=-1)


# Characteristic functions of the centered suffix have even real parts and
# odd imaginary parts. Interpolate Re F(f) and Im F(f)/f in f² on [0, 1].
@cache
def _half_frequency_transfer():
    # For a centered suffix x in [-1/2, 1/2], the cosine Taylor remainder
    # after 14 terms is at most pi**28 / 28! before interpolation.
    angles = np.pi * (np.arange(14) + 0.5) / 14
    nodes = (1 - np.cos(angles)) / 2
    grid = np.sqrt(nodes)
    shifts = np.stack((grid / 2, (1 + grid) / 2, (1 - grid) / 2), axis=-1)
    frequencies = np.append(shifts.ravel(), 0.5)
    weights = np.sin(angles)
    weights[1::2] *= -1
    interpolation = weights / (frequencies[:, None]**2 - nodes)
    interpolation /= interpolation.sum(axis=1, keepdims=True)
    real_transfer = interpolation[:-1].T.copy()
    imag_transfer = (interpolation[:-1] * frequencies[:-1, None]).T.copy()
    cosine = np.cos(np.pi * grid / 2)
    sine = np.sin(np.pi * grid / 2)
    return grid, cosine, sine, real_transfer, imag_transfer, interpolation[-1]


def _frequency_shifts(values, transfer):
    """Interpolate a characteristic function at the three shifted frequencies."""
    return np.moveaxis((values @ transfer).reshape(values.shape + (3,)), -1, 0)


# Check-bit marginals from the same Fourier factors, §4.1, Eq. (3).
def _fourier_bit_one_probabilities(coherence):
    """Approximate marginal probabilities in decoded word order (MSB first)."""
    grid, cosine, sine, real_transfer, imag_transfer, at_half = _half_frequency_transfer()
    marginal = np.empty(coherence.shape[:-2] + (coherence.shape[-1],))
    shape = coherence.shape[:-1] + (len(grid),)
    real = np.ones(shape)
    imag_scaled = np.zeros(shape)
    for signal in range(coherence.shape[-1]):
        # x = (suffix + 1/2)/2**signal - 1/2 centers the suffix. The next
        # bit has P(1 | x) = 1/2 - Re(aligned * exp(-i*pi*x)).
        rotation = np.exp(-1j * np.pi * (0.5 - 0.5**(signal + 1)))
        aligned = coherence[..., signal] * rotation
        a, b = aligned.real[..., None], aligned.imag[..., None]
        weighted = (a * real - 0.5 * b * imag_scaled).mean(axis=-2)
        marginal[..., signal] = 0.5 - weighted @ at_half
        if signal + 1 == coherence.shape[-1]:
            break

        # Appending bit d sends x to (x + d - 1/2)/2. Its two conditional
        # probabilities shift F(f/2) to F((f+1)/2) and F((f-1)/2); the
        # negative frequency is the conjugate of the positive one.
        r_half, r_plus, r_minus = _frequency_shifts(real, real_transfer)
        i_half, i_plus, i_minus = _frequency_shifts(imag_scaled, imag_transfer)
        real = cosine * r_half - sine * (a * (i_plus - i_minus) + b * (r_plus - r_minus))
        imag = cosine * i_half + sine * (a * (r_plus + r_minus) - b * (i_plus + i_minus))
        imag_scaled = imag / grid
    return marginal[..., ::-1]


def _fourier_readout_pattern_probability(
    coherence, observed, checks, readout_errors
):
    """Likelihood of an observed check pattern after asymmetric readout."""
    p01, p10 = readout_errors
    grid, cosine, sine, real_transfer, imag_transfer, at_half = _half_frequency_transfer()
    shape = coherence.shape[:-1] + (len(grid),)
    real = np.ones(shape)
    imag_scaled = np.zeros(shape)
    likelihood = np.ones(coherence.shape[:-1])

    for signal in range(coherence.shape[-1]):
        position = coherence.shape[-1] - 1 - signal
        selected = checks == position
        is_check = selected.any(axis=-1)
        value = (observed * selected).sum(axis=-1)
        m0 = np.where(is_check, np.where(value == 0, 1 - p01, p01), 1.0)
        m1 = np.where(is_check, np.where(value == 0, p10, 1 - p10), 1.0)

        rotation = np.exp(-1j * np.pi * (0.5 - 0.5**(signal + 1)))
        aligned = coherence[..., signal] * rotation
        a, b = aligned.real[..., None], aligned.imag[..., None]
        weighted = a * real - 0.5 * b * imag_scaled
        h = (0.5 + weighted @ at_half).clip(0.0, 1.0)
        step = m0[..., None] * h + m1[..., None] * (1 - h)
        likelihood *= step
        if signal + 1 == coherence.shape[-1]:
            break

        r_half, r_plus, r_minus = _frequency_shifts(real, real_transfer)
        i_half, i_plus, i_minus = _frequency_shifts(imag_scaled, imag_transfer)
        half = r_half + 1j * i_half
        plus = r_plus + 1j * i_plus
        minus = r_minus - 1j * i_minus
        total = m0 + m1
        difference = m0 - m1
        c = 0.5 * (
            total[..., None] * cosine
            + 1j * difference[..., None] * sine
        )
        d = 0.5 * (
            difference[..., None] * cosine
            + 1j * total[..., None] * sine
        )
        updated = (
            c[..., None, :] * half
            + d[..., None, :] * (
                aligned[..., None] * plus
                + aligned[..., None].conj() * minus
            )
        )
        nonzero = step > 0
        np.divide(
            updated, step[..., None], out=updated,
            where=nonzero[..., None],
        )
        updated[~nonzero] = 1.0
        real = updated.real
        imag_scaled = updated.imag / grid
    return likelihood.mean(axis=-1)


# Adapt the weighted error score in proposal §2 to QFT's prepared phases and
# announced checks. Use the marginal error probability for each retained bit.
def _prepared_state_increments(null, candidate_checks, values, mismatches):
    possible_errors = candidate_checks != values[..., None, :]
    rates = (null[..., None] * possible_errors).sum(axis=-2)
    return _weighted_check_error_increments(rates, mismatches)


def _weighted_check_error_increments(rates, mismatches):
    """Return the prepared-state contribution of each retained check."""
    rates = rates.clip(0.0, 1.0)
    variable = (rates > 1 - _NEAR_ONE) & (rates < _NEAR_ONE)
    weights = check_error_weights(rates, out=np.zeros_like(rates), where=variable)
    increments = (mismatches - rates) * weights
    impossible = ~variable & (mismatches != (rates >= 0.5))
    increments[impossible] = np.inf
    return increments


def _joint_check_increments(null, candidate_checks, observed):
    """Return chronological surprisal increments and the full-pattern probability."""
    prefix_match = np.ones(null.shape, dtype=bool)
    previous = np.zeros(null.shape[:-1])
    increments = np.empty(observed.shape, dtype=float)
    for index in range(observed.shape[-1]):
        prefix_match &= (
            candidate_checks[..., index] == observed[..., None, index]
        )
        probability = (null * prefix_match).sum(axis=-1)
        probability[probability >= _NEAR_ONE] = 1.0
        score = -np.log(np.maximum(probability, _TINY))
        increments[..., index] = score - previous
        previous = score
    return increments, probability


# Project derivation for proposal §2's pooled Eve records. The full-density
# reference values are checked in validation/test_qft_study.py.
def _payload_likelihoods(encodings, last_forward, first_return, q_x):
    """Exact likelihoods up to a factor common to all candidate messages."""
    # Uniform phases give I/2 per signal. Without a forward record the signal
    # stays mixed. A last-forward Z or first-return Z also gives no information
    # about phase encoding. Records after the first return collapse contribute
    # factors common to all messages. Only an X-to-X pair affects the posterior.
    informative = (last_forward >= 2) & (first_return >= 2)
    sign = np.where(last_forward == first_return, 1, -1)
    paired = (1 + sign[..., None, :] * (1 - 2 * q_x) * encodings.real) / 2
    return np.where(informative[..., None, :], paired, 1).prod(axis=-1)


# Proposal §2 uses 2- and 4-qubit blocks. The block-size comparison also
# uses dedicated one-qubit blocks and single eight- or sixteen-qubit blocks.
def _checks_per_attempt(qubits):
    return max(CHECKS_PER_ATTEMPT, qubits - 4)


def _validate_path_settings(trials, attempts, qubits, intercept_probability):
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be a positive integer")
    if type(attempts) is not int or attempts < 1:
        raise ValueError("attempts must be a positive integer")
    if type(qubits) is not int or qubits not in (1, 2, 4, 8, 16):
        raise ValueError("qubits must be 1, 2, 4, 8, or 16")
    if not 0 <= intercept_probability <= 1:
        raise ValueError("intercept_probability must be between zero and one")


# Project input checks for the Z-basis probabilities defined in proposal §2.
def _eve_biases(probabilities):
    biases = tuple(probabilities)
    if any(not 0 <= probability <= 1 for probability in biases):
        raise ValueError("eve_z_probabilities must lie between zero and one")
    return biases


# Combine Papadopoulos and Linvill's §4.1 circuit with proposal §2's repeated-secret model.
def _simulate_paths(
    rng, *, trials, qubits, q_z, q_x, attempts, endpoint_modes, endpoint_rngs,
    intercept_probability=0.0, eve_z_probabilities=(), include_posterior=True,
    include_prepared_state=False, include_check_increments=False,
    balanced_secrets=False, redraw_probability=1.0, include_bit_posterior=True,
    score_rates=None, recovery_confidence=RECOVERY_CONFIDENCE,
):
    _validate_path_settings(trials, attempts, qubits, intercept_probability)
    if not (q_z >= 0 and q_x >= 0 and q_z + q_x <= 1):
        raise ValueError("q_z and q_x must be nonnegative and sum to at most one")
    if include_check_increments and qubits not in (2, 4):
        raise ValueError("per-check increments support proposal block sizes 2 and 4")
    eve_z_probabilities = _eve_biases(eve_z_probabilities)
    if type(balanced_secrets) is not bool:
        raise ValueError("balanced_secrets must be true or false")
    if balanced_secrets and trials % 16:
        raise ValueError("balanced secrets require trials to be divisible by 16")
    redraw = np.asarray(redraw_probability, dtype=float)
    if redraw.ndim != 0 or not 0 <= float(redraw) <= 1:
        raise ValueError("redraw_probability must be a probability scalar")
    redraw_probability = float(redraw)
    recovery_confidence = _validate_recovery_confidence(recovery_confidence)

    readout_by_mode = {}
    for name, errors in endpoint_modes.items():
        errors = np.asarray(errors, dtype=float)
        if errors.shape != (2,) or not np.all((0 <= errors) & (errors <= 1)):
            raise ValueError(
                f"endpoint mode {name!r} must contain P(1|0) and P(0|1) in [0, 1]"
            )
        readout_by_mode[name] = errors, bool(errors.any())
    if score_rates is None:
        score_rates = {name: (float(q_z), float(q_x)) for name in endpoint_modes}
    else:
        score_rates = dict(score_rates)
        if score_rates.keys() != endpoint_modes.keys():
            raise ValueError("score_rates and endpoint_modes must have matching names")
        for name, rates in score_rates.items():
            rates = np.asarray(rates, dtype=float)
            if (rates.shape != (2,) or not np.all(np.isfinite(rates))
                    or np.any(rates < 0) or rates.sum() > 1):
                raise ValueError(
                    f"score rates for endpoint mode {name!r} must be nonnegative and sum to at most one"
                )
            score_rates[name] = tuple(map(float, rates))
    model_rate_pairs = tuple(dict.fromkeys(score_rates.values()))

    # Proposal §2 uses the same secret in each attempt and fresh checks in each block.
    single_qubit = qubits == 1
    wide_block = qubits == 16
    checks_per_attempt = _checks_per_attempt(qubits)
    check_axis = 1 if single_qubit else -1
    width = min(4, max(1, qubits // 2))
    checks_per_block = qubits - width
    payload_blocks = 4 // width
    blocks = (4 + checks_per_attempt) // qubits
    rotations = _rotations(qubits)
    block_bits = _bits(qubits)
    payload_bits = _bits(width)
    secret_bits = _bits(4)
    weights = 2 ** np.arange(qubits - 1, -1, -1)
    payload_weights = 2 ** np.arange(width - 1, -1, -1)
    payload_index = secret_bits.reshape(16, payload_blocks, width) @ payload_weights
    if balanced_secrets:
        secret = np.repeat(np.arange(16), trials // 16)
        rng.shuffle(secret)
    else:
        secret = rng.integers(16, size=trials)
    interception_rates = np.full(trials, intercept_probability, dtype=float)
    log_posterior = np.full((trials, 16), -np.log(16))
    if include_posterior:
        posterior = np.empty((trials, attempts, 16))
    attempt_shape = (trials, attempts)
    increment_shape = (trials, attempts * checks_per_attempt)
    mode_paths = {}
    for name in endpoint_modes:
        paths = {
            "secret": secret,
            "check_errors": np.empty(attempt_shape, dtype=int),
            "joint_score": np.empty(attempt_shape),
            "final_key_agrees": None,
        }
        if include_prepared_state:
            paths["prepared_state_score"] = np.empty(attempt_shape)
        if include_check_increments:
            paths["check_error_increments"] = np.empty(increment_shape, dtype=np.int8)
            paths["joint_score_increments"] = np.empty(increment_shape)
            if include_prepared_state:
                paths["prepared_state_score_increments"] = np.empty(increment_shape)
        mode_paths[name] = paths
    signal_shape = (trials, blocks, qubits)
    basis_state = None
    if redraw_probability != 1.0:
        basis_state = _init_basis_state(rng, trials, eve_z_probabilities)

    for attempt in range(attempts):
        # Hide the check positions until after measurement as in Papadopoulos
        # and Linvill, §6.1. The 16-qubit extension keeps four payload bits.
        order = rng.random(signal_shape).argsort(axis=check_axis)
        if single_qubit:
            # Randomly assign whole blocks to checks when a block is one bit.
            checks = np.sort(order[:, :CHECKS_PER_ATTEMPT], axis=1)
            payload = np.sort(order[:, CHECKS_PER_ATTEMPT:], axis=1)
            values = rng.integers(2, size=checks.shape)
            message = np.empty(signal_shape, dtype=int)
            np.put_along_axis(message, checks, values, axis=1)
            np.put_along_axis(message, payload, secret_bits[secret, :, None], axis=1)
            message = message[..., 0]
        else:
            checks = np.sort(order[..., :checks_per_block], axis=-1)
            payload = np.sort(order[..., checks_per_block:], axis=-1)
            values = rng.integers(2, size=checks.shape)
            check_message = (values * weights[checks]).sum(axis=-1)
            candidates = check_message[..., None] + weights[payload] @ payload_bits.T
            message = np.take_along_axis(
                candidates, payload_index[secret, :, None], axis=-1,
            )[..., 0]

        # Follow the phase sequence in Papadopoulos and Linvill, §4.1, Eqs. (1)–(3).
        # Proposal §2 adds channel noise and the Eve chain on both legs.
        # Both legs traverse Eves in the same configured order.
        phases = np.exp(1j * rng.uniform(0, 2 * np.pi, size=signal_shape))
        states = np.stack((np.ones_like(phases), phases), axis=-1) / np.sqrt(2)
        if redraw_probability == 1.0:
            # Preserve the original vectorized RNG order and seeded outputs.
            leg_records = []
            for keep_first in (False, True):
                _sample_paulis(states, rng, q_z, q_x)
                leg_records.append(_intercept_leg(
                    states, rng, interception_rates[:, None, None],
                    eve_z_probabilities, keep_first=keep_first,
                ))
                if not keep_first:
                    states[..., 1] *= rotations[message]
            forward, returned = leg_records
            states[..., 1] *= phases.conj()
        else:
            # Basis memory follows physical block order across both legs.
            forward = np.empty(signal_shape, dtype=np.int8)
            returned = np.empty(signal_shape, dtype=np.int8)
            for block in range(blocks):
                block_states = states[:, block]
                for records, keep_first in ((forward, False), (returned, True)):
                    _sample_paulis(block_states, rng, q_z, q_x)
                    records[:, block] = _intercept_leg_sticky(
                        block_states, rng, interception_rates,
                        eve_z_probabilities, redraw_probability, basis_state,
                        keep_first=keep_first,
                    )
                    if not keep_first:
                        block_states[..., 1] *= rotations[message[:, block]]
                block_states[..., 1] *= phases[:, block].conj()

        # Sample the inverse-QFT measurement in Papadopoulos and Linvill, Eq. (3).
        if wide_block:
            outcomes = _decode_wide_block(states, rotations, rng)
        else:
            amplitudes = states[..., None, :, 0] + states[..., None, :, 1] * rotations.conj()
            output_probabilities = (abs(amplitudes)**2 / 2).prod(axis=-1)
            cumulative = output_probabilities.cumsum(axis=-1)
            cumulative /= cumulative[..., -1:]
            outcomes = (rng.random((trials, blocks, 1)) > cumulative).sum(axis=-1)
        decoded_blocks = block_bits[outcomes]

        # Bob may score shared physical outcomes with independently estimated
        # link rates. The physical channel and Eve posterior retain q_z and q_x.
        null_models = {}
        if wide_block:
            for rates in model_rate_pairs:
                coherence = _null_coherence(phases, candidates, rotations, *rates)
                p_one = (
                    _fourier_bit_one_probabilities(coherence)
                    if include_prepared_state else None
                )
                null_models[rates] = coherence, p_one
        else:
            if single_qubit:
                check_phases = np.take_along_axis(phases, checks, axis=1)
                candidate_checks = block_bits
            else:
                candidate_checks = block_bits[:, checks].transpose(1, 2, 0, 3)
            for rates in model_rate_pairs:
                null_models[rates] = _null_decoding_probabilities(
                    check_phases if single_qubit else phases,
                    values if single_qubit else candidates,
                    rotations, *rates,
                )

        for name, (readout_errors, has_readout) in readout_by_mode.items():
            paths = mode_paths[name]
            model_rates = score_rates[name]
            reported = decoded_blocks
            if has_readout:
                reported = decoded_blocks.copy()
                reported ^= (
                    endpoint_rngs[name].random(reported.shape)
                    < readout_errors[reported]
                )
            if attempt + 1 == attempts:
                final_key = np.take_along_axis(
                    reported, payload, axis=check_axis,
                ).reshape(trials, 4)
                # Measure agreement against the simulator's true secret.
                paths["final_key_agrees"] = (final_key == secret_bits[secret]).all(axis=1)
            observed = np.take_along_axis(reported, checks, axis=check_axis)
            mismatches = observed != values
            paths["check_errors"][:, attempt] = mismatches.sum(axis=(1, 2))

            # Proposal §2 uses the sum of each block's joint surprisal.
            if wide_block:
                coherence, p_one = null_models[model_rates]
                if has_readout:
                    likelihood = _fourier_readout_pattern_probability(
                        coherence, observed, checks, readout_errors,
                    )
                else:
                    check_offset = (
                        (observed - values) * weights[checks]
                    ).sum(axis=-1)
                    output_words = candidates + check_offset[..., None]
                    likelihood = _fourier_pattern_probability(
                        coherence, rotations, output_words,
                    )
                if include_prepared_state:
                    check_ones = np.take_along_axis(p_one, checks, axis=-1)
                    if has_readout:
                        p01, p10 = readout_errors
                        check_ones = p01 + (1 - p01 - p10) * check_ones
                    rates = np.where(values != 0, 1 - check_ones, check_ones)
                    prepared_increment = _weighted_check_error_increments(rates, mismatches)
            else:
                null = null_models[model_rates]
                if has_readout:
                    null = _readout_distribution(null, readout_errors)
                if include_check_increments:
                    joint_increment, likelihood = _joint_check_increments(
                        null, candidate_checks, observed,
                    )
                else:
                    same_pattern = (
                        candidate_checks == observed[..., None, :]
                    ).all(axis=-1)
                    likelihood = (null * same_pattern).sum(axis=-1)
                if include_prepared_state:
                    prepared_increment = _prepared_state_increments(
                        null, candidate_checks, values, mismatches,
                    )
            if include_prepared_state:
                paths["prepared_state_score"][:, attempt] = prepared_increment.sum(
                    axis=(1, 2),
                )

            likelihood[likelihood >= _NEAR_ONE] = 1.0
            paths["joint_score"][:, attempt] = -np.log(
                np.maximum(likelihood, _TINY)
            ).sum(axis=-1)
            if include_check_increments:
                start = attempt * checks_per_attempt
                stop = start + checks_per_attempt
                paths["check_error_increments"][:, start:stop] = (
                    mismatches.reshape(trials, checks_per_attempt)
                )
                paths["joint_score_increments"][:, start:stop] = (
                    joint_increment.reshape(trials, checks_per_attempt)
                )
                if include_prepared_state:
                    paths["prepared_state_score_increments"][:, start:stop] = (
                        prepared_increment.reshape(trials, checks_per_attempt)
                    )

        # Proposal §2 updates Eve's probabilities over the 16 secrets. The
        # project stops Eve's interception after she makes a guess.
        attacking = interception_rates > 0
        if attacking.any():
            forward_records, return_records = forward[attacking], returned[attacking]
            if single_qubit:
                # A dedicated check's disclosed value gives no evidence about the key.
                forward_records = np.take_along_axis(forward_records, payload[attacking], axis=1)
                return_records = np.take_along_axis(return_records, payload[attacking], axis=1)
                encodings = rotations
            else:
                encodings = rotations[candidates[attacking]]
            record_likelihood = _payload_likelihoods(
                encodings, forward_records, return_records, q_x,
            )
            active_log_posterior = log_posterior[attacking]
            for block in range(payload_blocks):
                hypothesis_likelihood = record_likelihood[:, block, payload_index[:, block]]
                active_log_posterior += np.log(np.maximum(hypothesis_likelihood, _TINY))
            active_log_posterior -= logsumexp(active_log_posterior, axis=-1, keepdims=True)
            log_posterior[attacking] = active_log_posterior
            declared = np.exp(log_posterior.max(axis=1)) >= recovery_confidence
            interception_rates[declared] = 0.0
        if include_posterior:
            posterior[:, attempt] = np.exp(log_posterior)

    # Finalize each endpoint mode while sharing Eve's common posterior arrays.
    if include_posterior and include_bit_posterior:
        bit_posterior = posterior @ secret_bits
    for paths in mode_paths.values():
        if include_posterior:
            paths["posterior"] = posterior
            if include_bit_posterior:
                paths["bit_posterior"] = bit_posterior
    return mode_paths


def simulate_paths(
    rng, *, trials, qubits, q_z, q_x, attempts,
    intercept_probability=0.0, eve_z_probabilities=(), include_posterior=True,
    include_prepared_state=False, readout_errors=(0.0, 0.0),
    endpoint_rng=None, include_check_increments=False,
    balanced_secrets=False, redraw_probability=1.0,
    include_bit_posterior=True, recovery_confidence=RECOVERY_CONFIDENCE,
):
    """Sample one endpoint mode through the attempt cap.

    Defaults retain the focused notebook's seeded behavior. Supply a separate
    ``endpoint_rng`` to keep readout draws out of the physical/Eve RNG stream.
    """
    name = "_single"
    modes = _simulate_paths(
        rng, trials=trials, qubits=qubits, q_z=q_z, q_x=q_x,
        attempts=attempts, intercept_probability=intercept_probability,
        eve_z_probabilities=eve_z_probabilities,
        include_posterior=include_posterior,
        include_prepared_state=include_prepared_state,
        include_check_increments=include_check_increments,
        balanced_secrets=balanced_secrets,
        redraw_probability=redraw_probability,
        include_bit_posterior=include_bit_posterior,
        recovery_confidence=recovery_confidence,
        endpoint_modes={name: readout_errors},
        endpoint_rngs={name: rng if endpoint_rng is None else endpoint_rng},
    )
    return modes[name]


def simulate_paired_paths(
    rng, *, endpoint_modes, endpoint_rngs, trials, qubits, q_z, q_x,
    attempts, intercept_probability=0.0, eve_z_probabilities=(),
    include_posterior=True, include_prepared_state=False,
    include_check_increments=False, balanced_secrets=False,
    redraw_probability=1.0, include_bit_posterior=False, score_rates=None,
    recovery_confidence=RECOVERY_CONFIDENCE,
):
    """Share the exchange through decoding, then sample each mode's readout.

    The modes share pre-readout outcomes and Eve's posterior. Use separate
    RNG streams for the exchange and each mode's readout. Optional
    ``score_rates`` gives each mode Bob's assumed ``(q_z, q_x)`` for scoring.
    Physical draws and Eve's posterior still use the supplied link rates.
    """
    endpoint_modes = dict(endpoint_modes)
    endpoint_rngs = dict(endpoint_rngs)
    if endpoint_modes.keys() != endpoint_rngs.keys() or not endpoint_modes:
        raise ValueError("endpoint_modes and endpoint_rngs must have matching names")
    generators = (rng, *endpoint_rngs.values())
    rng_ids = {id(getattr(generator, "bit_generator", generator)) for generator in generators}
    if len(rng_ids) != len(generators):
        raise ValueError("physical and named endpoint RNGs must use separate bit generators")
    return _simulate_paths(
        rng, trials=trials, qubits=qubits, q_z=q_z, q_x=q_x,
        attempts=attempts, intercept_probability=intercept_probability,
        eve_z_probabilities=eve_z_probabilities,
        include_posterior=include_posterior,
        include_prepared_state=include_prepared_state,
        include_check_increments=include_check_increments,
        balanced_secrets=balanced_secrets,
        redraw_probability=redraw_probability,
        include_bit_posterior=include_bit_posterior,
        score_rates=score_rates,
        recovery_confidence=recovery_confidence,
        endpoint_modes=endpoint_modes, endpoint_rngs=endpoint_rngs,
    )
