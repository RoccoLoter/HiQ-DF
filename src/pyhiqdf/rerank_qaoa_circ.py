import json
import random
from pathlib import Path
from qiskit import QuantumCircuit
from qiskit.circuit import QuantumRegister


def rank_qaoa_circ(
    qasm_fp: Path,
    total_random_out_circ_dir: Path,
    lr_random_out_circ_dir: Path,
    rl_random_out_circ_dir: Path,
    lrl_random_out_circ_dir: Path,
    map_info_js_fp: Path,
    p: int = 10,
) -> QuantumCircuit:
    """
    Generate a new circuit which the size of quantum register is equal to the number of physical qubits.
    """
    qasm_name = qasm_fp.stem
    total_random_qasm_fps = {}
    lr_random_qasm_fps = {}
    rl_random_qasm_fps = {}
    lrl_random_qasm_fps = {}
    for i in range(1, 11):
        total_random_out_circ_fp = (
            total_random_out_circ_dir / f"{qasm_name}0_no{i}.qasm"
        )
        lr_random_out_circ_fp = lr_random_out_circ_dir / f"{qasm_name}0_no{i}.qasm"
        rl_random_out_circ_fp = rl_random_out_circ_dir / f"{qasm_name}0_no{i}.qasm"
        lrl_random_out_circ_fp = lrl_random_out_circ_dir / f"{qasm_name}0_no{i}.qasm"

        total_random_qasm_fps[i] = total_random_out_circ_fp
        lr_random_qasm_fps[i] = lr_random_out_circ_fp
        rl_random_qasm_fps[i] = rl_random_out_circ_fp
        lrl_random_qasm_fps[i] = lrl_random_out_circ_fp

    # Quantum Circuit
    ori_circ = QuantumCircuit.from_qasm_file(qasm_fp)

    # Mapping related information
    with open(map_info_js_fp, "r") as f:
        qaoa_map_info = json.load(f)
    qubit_alloc = {int(k): v for k, v in qaoa_map_info["alloc_res"].items()}

    # Various Hamiltonian
    preparation_hamiltonian = []
    mixer_hamiltonian = []
    remote_rzz_list = []
    local_rzz_list = []
    for insn in ori_circ:
        if insn[0].name == "h":
            preparation_hamiltonian.append(insn)
        elif insn[0].name == "rzz":
            qubits = insn.qubits
            fst_qubit_idx, snd_qubit_idx = qubits[0].index, qubits[1].index
            fst_chip, snd_chip = qubit_alloc[fst_qubit_idx], qubit_alloc[snd_qubit_idx]
            if fst_chip != snd_chip:
                remote_rzz_list.append(insn)
            else:
                local_rzz_list.append(insn)
        elif insn[0].name == "rx":
            mixer_hamiltonian.append(insn)

    cost_hamiltonian = remote_rzz_list + local_rzz_list
    for i in range(1, 11):
        total_random_out_circ_fp = total_random_qasm_fps[i]
        lr_random_out_circ_fp = lr_random_qasm_fps[i]
        rl_random_out_circ_fp = rl_random_qasm_fps[i]
        lrl_random_out_circ_fp = lrl_random_qasm_fps[i]

        shuffled_cost_hamiltonian = random.sample(
            cost_hamiltonian, len(cost_hamiltonian)
        )
        shuffled_remote_rzzs = random.sample(remote_rzz_list, len(remote_rzz_list))
        shuffled_local_rzzs = random.sample(local_rzz_list, len(local_rzz_list))

        ## Total Random
        total_random_circ = QuantumCircuit(
            name=ori_circ.name, global_phase=ori_circ.global_phase
        )
        canonical_register = QuantumRegister(name="q", size=ori_circ.num_qubits)
        total_random_circ.add_register(canonical_register)
        for creg in ori_circ.cregs:
            total_random_circ.add_register(creg)

        for ph_insn in preparation_hamiltonian:
            total_random_circ.append(ph_insn[0], ph_insn[1], ph_insn[2])

        for _ in range(p):
            for _insn in shuffled_cost_hamiltonian:
                total_random_circ.append(_insn[0], _insn[1], _insn[2])
            # total_random_circ.barrier()
            for mh_insn in mixer_hamiltonian:
                total_random_circ.append(mh_insn[0], mh_insn[1], mh_insn[2])

        with open(total_random_out_circ_fp, "w") as f:
            f.write(total_random_circ.qasm())

        ## LR Random
        lr_random_circ = QuantumCircuit(
            name=ori_circ.name, global_phase=ori_circ.global_phase
        )
        canonical_register = QuantumRegister(name="q", size=ori_circ.num_qubits)
        lr_random_circ.add_register(canonical_register)
        for creg in ori_circ.cregs:
            lr_random_circ.add_register(creg)

        for ph_insn in preparation_hamiltonian:
            lr_random_circ.append(ph_insn[0], ph_insn[1], ph_insn[2])

        for _ in range(p):
            for local_insn in shuffled_local_rzzs:
                lr_random_circ.append(local_insn[0], local_insn[1], local_insn[2])
            lr_random_circ.barrier()
            for remote_insn in shuffled_remote_rzzs:
                lr_random_circ.append(remote_insn[0], remote_insn[1], remote_insn[2])
            for mh_insn in mixer_hamiltonian:
                lr_random_circ.append(mh_insn[0], mh_insn[1], mh_insn[2])

        with open(lr_random_out_circ_fp, "w") as f:
            f.write(lr_random_circ.qasm())

        ## RL Random
        rl_random_circ = QuantumCircuit(
            name=ori_circ.name, global_phase=ori_circ.global_phase
        )
        canonical_register = QuantumRegister(name="q", size=ori_circ.num_qubits)
        rl_random_circ.add_register(canonical_register)
        for creg in ori_circ.cregs:
            rl_random_circ.add_register(creg)

        for ph_insn in preparation_hamiltonian:
            rl_random_circ.append(ph_insn[0], ph_insn[1], ph_insn[2])

        for _ in range(p):
            for remote_insn in shuffled_remote_rzzs:
                rl_random_circ.append(remote_insn[0], remote_insn[1], remote_insn[2])
            rl_random_circ.barrier()
            for local_insn in shuffled_local_rzzs:
                rl_random_circ.append(local_insn[0], local_insn[1], local_insn[2])
            for mh_insn in mixer_hamiltonian:
                rl_random_circ.append(mh_insn[0], mh_insn[1], mh_insn[2])

        with open(rl_random_out_circ_fp, "w") as f:
            f.write(rl_random_circ.qasm())

        ## LRL Random
        lrl_random_circ = QuantumCircuit(
            name=ori_circ.name, global_phase=ori_circ.global_phase
        )
        canonical_register = QuantumRegister(name="q", size=ori_circ.num_qubits)
        lrl_random_circ.add_register(canonical_register)
        for creg in ori_circ.cregs:
            lrl_random_circ.add_register(creg)

        for ph_insn in preparation_hamiltonian:
            lrl_random_circ.append(ph_insn[0], ph_insn[1], ph_insn[2])

        mid = len(shuffled_local_rzzs) // 2
        left_shuffled_local_rzzs = shuffled_local_rzzs[:mid]
        right_shuffled_local_rzzs = shuffled_local_rzzs[mid:]
        for _ in range(p):
            for left_local_insn in left_shuffled_local_rzzs:
                lrl_random_circ.append(
                    left_local_insn[0], left_local_insn[1], left_local_insn[2]
                )
            lrl_random_circ.barrier()
            for remote_insn in shuffled_remote_rzzs:
                lrl_random_circ.append(remote_insn[0], remote_insn[1], remote_insn[2])
            lrl_random_circ.barrier()
            for remote_insn in right_shuffled_local_rzzs:
                lrl_random_circ.append(remote_insn[0], remote_insn[1], remote_insn[2])
            for mh_insn in mixer_hamiltonian:
                lrl_random_circ.append(mh_insn[0], mh_insn[1], mh_insn[2])

        with open(lrl_random_out_circ_fp, "w") as f:
            f.write(lrl_random_circ.qasm())
