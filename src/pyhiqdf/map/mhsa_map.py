import json
from pathlib import Path
from multiprocessing import Pool
from qiskit import QuantumCircuit

from pyhiqdf.frontend.chips_info_reader import QuHardwareInfoReader
from pyhiqdf.frontend.create_matrix import create_chip_dist_matrix
from pyhiqdf.dis_compiler.mhsa.mhsa_mapper import MHSAMapper


def gen_mhsa_map(
    qasm_fp: Path, qcn_fp: Path, qcn_type: str, map_info_js_fp: Path, exper_iter: int
):
    """Generate the mapping information for MHSA."""
    qu_circ = QuantumCircuit.from_qasm_file(qasm_fp)

    qcn_obj = QuHardwareInfoReader(qcn_fp)
    _, qcn = qcn_obj.get_hardware_info(qcn_type)
    chips_topology = qcn.obtain_chip_network()
    chip_dist_matrix = create_chip_dist_matrix(chips_topology)
    pqubits_degree = qcn.obtain_qubit_degree()
    each_chip_qubits = qcn.get_each_chip_qubits_idx()

    pool_info = []
    for i in range(exper_iter):
        args = [i, qu_circ, each_chip_qubits, pqubits_degree, chip_dist_matrix, qcn]
        pool_info.append(args)
    pool = Pool()
    pool_res = pool.map(multi_process_mhsa_map, pool_info)

    tmp_alloc_res = pool_res[0][1]
    alloc_res = {
        qubit.index: chip for chip, qubits in tmp_alloc_res.items() for qubit in qubits
    }

    tmp_mapping_res = pool_res[0][2]
    mapping_res = {qubit.index: chip for qubit, chip in tmp_mapping_res.items()}
    used_chips = []
    for _, c in alloc_res.items():
        if c not in used_chips:
            used_chips.append(c)
    used_chips.sort()

    js_data = {"alloc_res": alloc_res, "map_res": mapping_res, "used_chips": used_chips}

    with open(map_info_js_fp, "w") as f:
        json.dump(js_data, f, indent=4)


def multi_process_mhsa_map(args: list):
    index, qu_circ, each_chip_qubits, pqubits_degree, chip_dist_matrix, qcn = args

    mapper = MHSAMapper(n_stage=50)
    alloc_res, mapping_res = mapper.run(
        quantum_circuit=qu_circ,
        each_chip_qubits=each_chip_qubits,
        pqubits_degree=pqubits_degree,
        chip_dist_matrix=chip_dist_matrix,
        qcn=qcn,
    )

    return index, alloc_res, mapping_res
