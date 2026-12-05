"""Small Qiskit benchmark for the known-word inverse-QFT decoder."""

from collections.abc import Mapping
from math import tau
from numbers import Integral


_CASE_NAMES = ("Control", "Inverse QFT")


def _validate_width(width):
    if type(width) is not int or width not in (2, 4):
        raise ValueError("width must be 2 or 4")


def decoder_circuits(width):
    """Return matched controls and inverse-QFT circuits for every input word."""
    _validate_width(width)
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import QFTGate

    circuits, cases = [], []
    for case in _CASE_NAMES:
        for word in range(2**width):
            name = f"qft_decoder_{case.lower().replace(' ', '_')}_{word:0{width}b}"
            circuit = QuantumCircuit(width, width, name=name)
            if case == "Control":
                one_bits = [qubit for qubit in range(width) if (word >> qubit) & 1]
                if one_bits:
                    circuit.x(one_bits)
                circuit.barrier()
            else:
                # Qiskit's full QFT gate includes the output swaps. In its
                # little-endian qubit order, qubit q has this phase period.
                for qubit in range(width):
                    period = 2 ** (width - qubit)
                    circuit.h(qubit)
                    circuit.p(tau * (word % period) / period, qubit)
                # Keep transpilation from absorbing known-word preparation
                # into the decoder being benchmarked.
                circuit.barrier()
                circuit.append(QFTGate(width).inverse(), range(width))
            circuit.measure(range(width), range(width))
            circuits.append(circuit)
            cases.append((case, word))
    return circuits, cases


def decoder_summary(width, cases, counts_by_circuit):
    """Aggregate word and bit errors from Qiskit single-register bitstrings."""
    _validate_width(width)
    totals = {
        case: {"shots": 0, "word_errors": 0, "bit_errors": [0] * width}
        for case in _CASE_NAMES
    }
    for (case, expected), counts in zip(cases, counts_by_circuit, strict=True):
        if not isinstance(case, str) or case not in totals:
            raise ValueError("each case must specify a decoder circuit type")
        if isinstance(expected, bool) or not isinstance(expected, Integral):
            raise ValueError("each case must specify an integer word")
        if not 0 <= expected < 2**width:
            raise ValueError(f"expected word must fit in {width} bits")
        if not isinstance(counts, Mapping):
            raise ValueError("each circuit result must map bitstrings to counts")
        total = totals[case]
        shots = 0
        for outcome, count in counts.items():
            bits = outcome.replace(" ", "") if isinstance(outcome, str) else ""
            if len(bits) != width or any(bit not in "01" for bit in bits):
                raise ValueError(f"each outcome must be a {width}-bit binary string")
            if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
                raise ValueError("shot counts must be nonnegative integers")
            count = int(count)
            shots += count
            wrong_bits = int(bits, 2) ^ int(expected)
            total["word_errors"] += count * (wrong_bits != 0)
            for bit in range(width):
                total["bit_errors"][bit] += count * ((wrong_bits >> bit) & 1)
        if shots < 1:
            raise ValueError("each circuit result must contain at least one shot")
        total["shots"] += shots

    rows = []
    for case, total in totals.items():
        shots = total["shots"]
        if shots == 0:
            raise ValueError(f"no results for {case}")
        rows.append({
            "case": case,
            "shots": shots,
            "word_errors": total["word_errors"],
            "word_error_rate": total["word_errors"] / shots,
            **{
                f"bit_{bit}_error_rate": total["bit_errors"][bit] / shots
                for bit in range(width)
            },
        })
    return rows
