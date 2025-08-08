from typing import Dict
from qiskit import QuantumCircuit

SINGLE_GATE_CYCLE = 1
LOCAL_CNOT_GATE_CYCLE = 2
LOCAL_SWAP_GATE_CYCLE = 6
REMOTE_CNOT_GATE_CYCLE = 60
REMOTE_SWAP_GATE_CYCLE = 120

CNOT_EPRS = 1
SWAP_EPRS = 2


def count_single_gates(quantum_circuit: QuantumCircuit) -> int:
    """Calculate the number of single-qubit quantum operations."""
    ops_info = quantum_circuit.count_ops()
    num_single_ops = 0

    for op in ops_info.keys():
        if (
            op != "measure"
            and op != "barrier"
            and op != "cx"
            and op != "cz"
            and op != "swap"
        ):
            num_single_ops += ops_info[op]

    return num_single_ops


def count_swaps(quantum_circuit: QuantumCircuit) -> int:
    """Calculate the number of swap operations."""
    num_swap_ops = 0

    ops_info = quantum_circuit.count_ops()
    if "swap" in ops_info.keys():
        num_swap_ops = ops_info["swap"]

    return num_swap_ops


def count_remote_swaps(
    quantum_circuit: QuantumCircuit, qubits_n_chips: Dict[int, int]
) -> int:
    """Calculate the number of remote swap operations."""
    num_remote_swaps = 0

    for insn in quantum_circuit:
        if insn[0].name == "swap":
            fst_qubit_idx, sec_qubit_idx = insn[1][0].index, insn[1][1].index
            # Judge if the physical qubit index in the communication physical qubit index list.
            if qubits_n_chips[fst_qubit_idx] != qubits_n_chips[sec_qubit_idx]:
                num_remote_swaps += 1

    return num_remote_swaps


def count_2q_ops(quantum_circuit: QuantumCircuit) -> Dict[str, int]:
    """Calculate the number of two-qubit quantum operations."""
    num_2q_ops = {}

    ops_info = quantum_circuit.count_ops()
    if "cx" in ops_info.keys():
        num_2q_ops["cx"] = ops_info["cx"]

    if "cz" in ops_info.keys():
        num_2q_ops["cz"] = ops_info["cz"]

    return num_2q_ops

def map_remote_2q_gates(quantum_circuit: QuantumCircuit, qubits_n_chips: Dict[int, int], mapping_res):
    tmp_mapping_res = {vq.index: pq for vq, pq in mapping_res.items()}

    num_remote_2q_ops = {}
    num_remote_cxs = 0
    num_remote_czs = 0
    for insn in quantum_circuit:
        if insn[0].name == "cx":
            fst_vqubit, snd_vqubit = insn[1][0], insn[1][1]
            fst_pqubit, snd_pqubit = tmp_mapping_res[fst_vqubit.index], tmp_mapping_res[snd_vqubit.index]
            if qubits_n_chips[fst_pqubit] != qubits_n_chips[snd_pqubit]:
                num_remote_cxs += 1
        elif insn[0].name == "cz":
            fst_vqubit, snd_vqubit = insn[1][0], insn[1][1]
            fst_pqubit, snd_pqubit = tmp_mapping_res[fst_vqubit.index], tmp_mapping_res[snd_vqubit.index]
            if qubits_n_chips[fst_pqubit] != qubits_n_chips[snd_pqubit]:
                num_remote_czs += 1

    num_remote_2q_ops["cx"] = num_remote_cxs
    num_remote_2q_ops["cz"] = num_remote_czs

    return num_remote_2q_ops

def count_remote_2q_ops(
    quantum_circuit: QuantumCircuit, qubits_n_chips: Dict[int, int]
) -> Dict[str, int]:
    """Calculate the number of remote two-qubit quantum operations."""
    num_remote_2q_ops = {}

    num_remote_cxs = 0
    num_remote_czs = 0
    num_remote_rzzs = 0
    for insn in quantum_circuit:
        if insn[0].name == "cx":
            fst_qubit_idx, sec_qubit_idx = insn[1][0].index, insn[1][1].index
            # Judge if the physical qubit index in the communication physical qubit index list.
            if qubits_n_chips[fst_qubit_idx] != qubits_n_chips[sec_qubit_idx]:
                num_remote_cxs += 1
        elif insn[0].name == "cz":
            fst_qubit_idx, sec_qubit_idx = insn[1][0].index, insn[1][1].index
            # Judge if the physical qubit index in the communication physical qubit index list.
            if qubits_n_chips[fst_qubit_idx] != qubits_n_chips[sec_qubit_idx]:
                num_remote_czs += 1
        elif insn[0].name == "rzz":
            fst_qubit_idx, sec_qubit_idx = insn[1][0].index, insn[1][1].index
            # Judge if the physical qubit index in the communication physical qubit index list.
            if qubits_n_chips[fst_qubit_idx] != qubits_n_chips[sec_qubit_idx]:
                num_remote_rzzs += 1

    num_remote_2q_ops["cx"] = num_remote_cxs
    num_remote_2q_ops["cz"] = num_remote_czs
    num_remote_2q_ops["rzz"] = num_remote_rzzs

    return num_remote_2q_ops


def count_circuit_depth(quantum_circuit: QuantumCircuit) -> int:
    """Calculate the depth of quantum circuit."""
    circ_depth = quantum_circuit.depth()

    return circ_depth


def estimate_circuit_eprs(
    quantum_circuit: QuantumCircuit, qubits_n_chips: Dict[int, int]
) -> int:
    """Estimate the number of EPR pairs consumption."""
    eprs_consumption = 0

    remote_2q_gates = count_remote_2q_ops(quantum_circuit, qubits_n_chips)
    num_remote_swaps = count_remote_swaps(quantum_circuit, qubits_n_chips)

    if "cx" in remote_2q_gates:
        eprs_consumption += remote_2q_gates["cx"] * CNOT_EPRS
    if "cz" in remote_2q_gates:
        eprs_consumption += remote_2q_gates["cz"] * CNOT_EPRS
    if "rzz" in remote_2q_gates:
        eprs_consumption += remote_2q_gates["rzz"] * CNOT_EPRS
    eprs_consumption += num_remote_swaps * SWAP_EPRS

    return eprs_consumption


def estimate_circuit_latency(
    quantum_circuit: QuantumCircuit, qubits_n_chips: Dict[int, int]
) -> int:
    """Estimate the latency of quantum circuit."""
    total_cycles = 0

    # The number of single-qubit quantum gates.
    num_single_gates = count_single_gates(quantum_circuit)
    total_cycles += num_single_gates * SINGLE_GATE_CYCLE

    # The number of local and remote two-qubit gates.
    num_remote_2q_gates = 0
    remote_2q_gates_info = count_remote_2q_ops(quantum_circuit, qubits_n_chips)
    if "cx" in remote_2q_gates_info:
        total_cycles += remote_2q_gates_info["cx"] * REMOTE_CNOT_GATE_CYCLE
        num_remote_2q_gates += remote_2q_gates_info["cx"]

    if "cz" in remote_2q_gates_info:
        total_cycles += remote_2q_gates_info["cz"] * REMOTE_CNOT_GATE_CYCLE
        num_remote_2q_gates += remote_2q_gates_info["cz"]

    num_2q_gates = 0
    two_qubit_gates_info = count_2q_ops(quantum_circuit)
    if "cx" in two_qubit_gates_info:
        num_2q_gates += two_qubit_gates_info["cx"]
    if "cz" in two_qubit_gates_info:
        num_2q_gates += two_qubit_gates_info["cz"]
    total_cycles += (num_2q_gates - num_remote_2q_gates) * LOCAL_CNOT_GATE_CYCLE

    # The number of local and remote swap gates.
    num_swap_gates = count_swaps(quantum_circuit)
    num_remote_swaps = count_remote_swaps(quantum_circuit, qubits_n_chips)
    total_cycles += num_remote_swaps * REMOTE_SWAP_GATE_CYCLE
    total_cycles += (num_swap_gates - num_remote_swaps) * LOCAL_SWAP_GATE_CYCLE

    return total_cycles
