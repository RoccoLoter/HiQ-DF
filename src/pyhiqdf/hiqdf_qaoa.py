import json
import numpy as np
import networkx as nx
from pathlib import Path
from copy import deepcopy
from multiprocessing import Pool
from qiskit import QuantumCircuit
from collections import defaultdict
from typing import Dict, Tuple, List, Set
from qiskit.circuit import QuantumRegister, Qubit


from pyhiqdf.frontend.chips_info_reader import QuHardwareInfoReader
from pyhiqdf.dis_compiler.disar.multi_mode_routing import MultiModeRouting
from pyhiqdf.frontend.create_matrix import create_chip_dist_matrix, init_cost_matrix
from pyhiqdf.frontend.count_ops import (
    estimate_circuit_eprs,
    estimate_circuit_latency,
    count_circuit_depth,
)

MAX_LOOKAHEAD = 20
SINGLE_GATE_CYCLE = 1

class HiQDFQAOA:
    def __init__(
        self, qasm_fp: Path, mapping_info_fp: Path, qcn_fp: Path, chip_type: str = "ibm"
    ):
        # Quantum circuit
        self.qc = QuantumCircuit.from_qasm_file(qasm_fp)

        # Load mapping info
        with open(mapping_info_fp, "r") as f:
            qaoa_map_info = json.load(f)
        self.qubit_alloc = {int(k): v for k, v in qaoa_map_info["alloc_res"].items()}

        # Load the quantum chip network related information
        qcn_obj = QuHardwareInfoReader(qcn_fp)
        _, qcn = qcn_obj.get_hardware_info(chip_type)
        self.chip_topology = qcn.obtain_chip_network()
        self.chip_dist_matrix = create_chip_dist_matrix(self.chip_topology)

    def run(self, out_qasm_fp: Path, p: int = 1):
        hamiltonians_info = self._obtian_hamiltonians()
        local_rzzs_info = hamiltonians_info["local_rzz_info"]
        local_rzz_map_info = hamiltonians_info["local_rzz_map_info"]
        remote_rzzs_info = hamiltonians_info["remote_rzz_info"]
        remote_rzz_map_info = hamiltonians_info["remote_rzz_map_info"]

        # Ranking local RZZ gates
        local_rzz_ranker = LocalRZZRank(local_rzzs_info)
        local_rzz_layers = local_rzz_ranker.run()
        local_cost_hamiltonian = []
        for local_rzzs in local_rzz_layers:
            for qi, qj in local_rzzs:
                local_cost_hamiltonian.append(local_rzz_map_info[(qi, qj)])

        # Ranking remote RZZ blocks
        tmp_remote_rzz_blocks = self._clustering_remote_rzz_gates(remote_rzzs_info)
        # Sort blocks by sigma
        _, _, remote_rzz_blocks = self._sort_blocks_by_sigma(tmp_remote_rzz_blocks)
        remote_rzzs_ranker = RemoteRZZRank(remote_rzz_blocks)
        layer_rzzs = remote_rzzs_ranker.run()

        remote_cost_hamiltonian = []
        for _, rzzs_info in layer_rzzs.items():
            for _, (qi, qj), _, _ in rzzs_info:
                remote_cost_hamiltonian.append(remote_rzz_map_info[(qi, qj)])

        self._rerank_circ(
            input_circ=self.qc,
            out_circ_fp=out_qasm_fp,
            preparation_hamiltonian=hamiltonians_info["preparation_hamiltonian"],
            mixer_hamiltonian=hamiltonians_info["mixer_hamiltonian"],
            remote_cost_hamiltonian=remote_cost_hamiltonian,
            local_cost_hamiltonian=local_cost_hamiltonian,
            p=p,
        )

        return layer_rzzs

    def _rerank_circ(
        self,
        input_circ: QuantumCircuit,
        out_circ_fp: Path,
        preparation_hamiltonian: List,
        mixer_hamiltonian: List,
        remote_cost_hamiltonian: List,
        local_cost_hamiltonian: List,
        p: int = 1,
    ) -> QuantumCircuit:
        """
        Generate a new circuit which the size of quantum register is equal to the number of physical qubits.
        """
        circ = QuantumCircuit(
            name=input_circ.name, global_phase=input_circ.global_phase
        )

        canonical_register = QuantumRegister(name="q", size=input_circ.num_qubits)
        circ.add_register(canonical_register)
        for creg in input_circ.cregs:
            circ.add_register(creg)

        for ph_insn in preparation_hamiltonian:
            circ.append(ph_insn[0], ph_insn[1], ph_insn[2])

        for _ in range(p):
            for local_insn in local_cost_hamiltonian:
                circ.append(local_insn[0], local_insn[1], local_insn[2])

            circ.barrier()

            for remote_insn in remote_cost_hamiltonian:
                circ.append(remote_insn[0], remote_insn[1], remote_insn[2])

            for mh_insn in mixer_hamiltonian:
                circ.append(mh_insn[0], mh_insn[1], mh_insn[2])

        with open(out_circ_fp, "w") as f:
            f.write(circ.qasm())

    def _obtian_hamiltonians(self):
        hamiltonians = {}

        preparation_hamiltonian = []
        mixer_hamiltonian = []
        remote_rzz_info = []
        remote_rzz_list = []
        local_rzz_info = []
        local_rzz_list = []

        remote_rzz_map_info = {}
        local_rzz_map_info = {}

        for insn in self.qc:
            if insn[0].name == "h":
                preparation_hamiltonian.append(insn)
            elif insn[0].name == "rzz":
                qubits = insn.qubits
                fst_qubit_idx, snd_qubit_idx = qubits[0].index, qubits[1].index
                fst_chip, snd_chip = (
                    self.qubit_alloc[fst_qubit_idx],
                    self.qubit_alloc[snd_qubit_idx],
                )
                if fst_chip != snd_chip:
                    # print(f"RZZ({fst_qubit_idx}, {snd_qubit_idx})")
                    chip_dist = self.chip_dist_matrix[fst_chip][snd_chip]
                    remote_rzz_info.append((fst_qubit_idx, snd_qubit_idx, chip_dist))
                    remote_rzz_list.append(insn)

                    remote_rzz_map_info[(fst_qubit_idx, snd_qubit_idx)] = insn
                else:
                    local_rzz_info.append((fst_qubit_idx, snd_qubit_idx))
                    local_rzz_list.append(insn)

                    local_rzz_map_info[(fst_qubit_idx, snd_qubit_idx)] = insn
            elif insn[0].name == "rx":
                mixer_hamiltonian.append(insn)

        hamiltonians["preparation_hamiltonian"] = preparation_hamiltonian
        hamiltonians["mixer_hamiltonian"] = mixer_hamiltonian
        hamiltonians["remote_rzz_info"] = remote_rzz_info
        hamiltonians["remote_rzz_list"] = remote_rzz_list
        hamiltonians["remote_rzz_map_info"] = remote_rzz_map_info
        hamiltonians["local_rzz_info"] = local_rzz_info
        hamiltonians["local_rzz_list"] = local_rzz_list
        hamiltonians["local_rzz_map_info"] = local_rzz_map_info

        return hamiltonians

    def _sort_blocks_by_sigma(
        self,
        rzz_blocks: List[List[Tuple[int, int, int]]],
    ) -> List[Tuple[int, float]]:
        sigmas = []
        dict_rzz_blocks = dict(enumerate(rzz_blocks))
        for idx, block in dict_rzz_blocks.items():
            num_rzz = len(block)
            num_dist = 0
            for _, _, d in block:
                num_dist += d

            sigma = num_dist / num_rzz
            sigmas.append((idx, sigma))
        sorted_sigma = sorted(sigmas, key=lambda x: x[1], reverse=True)

        new_blocks = [dict_rzz_blocks[idx] for idx, _ in sorted_sigma]
        return sorted_sigma, dict_rzz_blocks, new_blocks

    def _clustering_remote_rzz_gates(self, rzz_gates: List[Tuple[int, int, int]]):
        # Step 1: Calculate interaction weight for each qubit
        qubit_degrees = defaultdict(int)
        qubit_gate_map = defaultdict(set)

        for idx, (q1, q2, hop) in enumerate(rzz_gates):
            qubit_degrees[q1] += hop
            qubit_degrees[q2] += hop

            qubit_gate_map[q1].add(idx)
            qubit_gate_map[q2].add(idx)

        # Step 2: Sort qubits by interaction weight in descending order
        sorted_qubits = sorted(
            qubit_degrees.keys(), key=lambda x: qubit_degrees[x], reverse=True
        )

        # Initialize data structures
        used_gates = set()  # Track indices of processed gates
        blocks = []  # Final list of generated blocks

        # Step 3: Generate blocks
        for current_q in sorted_qubits:
            current_block = []

            related_gate_indices = qubit_gate_map[current_q]
            for idx in related_gate_indices:
                if idx not in used_gates:
                    current_block.append(rzz_gates[idx])
                    used_gates.add(idx)

            if current_block:
                blocks.append(current_block)

        # Step 4: Sort gates within each block
        for block in blocks:
            # Calculate weight for each gate
            gate_weights = []
            for gate in block:
                q1, q2, hop = gate
                weight = qubit_degrees[q1] + qubit_degrees[q2]
                gate_weights.append((gate, weight))

            # Sort gates by weight in descending order
            sorted_gates = sorted(gate_weights, key=lambda x: x[1], reverse=True)

            # Update block with sorted gates
            block[:] = [gw[0] for gw in sorted_gates]

        return blocks

    def _rzz_blocks_coloring(
        self, rzz_blocks: List[List[Tuple[int, int, int]]]
    ) -> Tuple[Dict[int, int], Dict[int, Tuple[int, int, int, int]]]:
        """
        Perform vertex coloring on the conflict graph of RZZ gates.

        Args:
            rzz_blocks: List of blocks, each block is a list of tuples
                        (q1, q2, d) where q1, q2 are qubit indices and
                        d is the estimated communication distance.

        Returns:
            coloring: Dict mapping gate_id to color (layer lower bound).
            gate_info: Dict mapping gate_id to a tuple
                       (block_id, local_id, q1, q2, d) for reference.
        """
        # Assign unique IDs and record gate info
        gate_info = {}
        gid = 0
        for block_id, block in enumerate(rzz_blocks):
            for local_id, (q1, q2, d) in enumerate(block):
                gate_info[gid] = (block_id, local_id, q1, q2, d)
                gid += 1

        # Build conflict graph: nodes are gate_ids
        G = nx.Graph()
        G.add_nodes_from(gate_info.keys())

        # Add edges between gates sharing a qubit but from different blocks
        for i in gate_info:
            bi, _, qi1, qi2, di = gate_info[i]
            for j in gate_info:
                if j <= i:
                    continue
                bj, _, qj1, qj2, dj = gate_info[j]
                if bi != bj and ({qi1, qi2} & {qj1, qj2}):
                    G.add_edge(i, j)

        # Greedy vertex coloring
        coloring = nx.coloring.greedy_color(G, strategy="largest_first")

        return coloring, gate_info


class RemoteRZZRank:
    def __init__(
        self,
        rzz_blocks: List[List[Tuple[int, int, int]]],
        omega_1: float = 1.0,
        omega_2: float = 0.5,
    ):
        self.block_gate_ids = defaultdict(set)
        self.dict_rzz_blocks = dict(enumerate(rzz_blocks))
        rzz_gates = []
        for block_id, block in self.dict_rzz_blocks.items():
            for rzz in block:
                qi, qj, d = rzz
                rzz_gates.append((block_id, qi, qj, d))
        self.rzzs_info = dict(enumerate(rzz_gates))
        self.num_rzzs = len(self.rzzs_info)

        for rzz_id, (br, _, _, d) in self.rzzs_info.items():
            self.block_gate_ids[br].add(rzz_id)

        # Create a conflict graph for the RZZ gates
        self.conflict_graph = self._build_conflict_graph(self.rzzs_info)

        self.scheduled_blocks = set()
        self.scheduled_rzzs = set()
        self.unscheduled_blocks = set(self.dict_rzz_blocks.keys())
        self.layer_rzzs = defaultdict(set)
        self.layer_qubits = defaultdict(set)
        self.omega_1 = omega_1
        self.omega_2 = omega_2

    def run(
        self,
    ) -> Dict[int, List[Tuple[int, Tuple[int, int], int, int]]]:
        """
        Build the quantum circuit layer by layer using a heuristic-driven block selection strategy.

        Returns:
            A dictionary: layer index -> list of (gate_id, (qi, qj), d, block_id)
        """
        self._rank_intra_block(
            list(self.unscheduled_blocks)[0], self.unscheduled_blocks
        )
        while self.unscheduled_blocks:
            candidate_blocks = self._find_candidate_blocks(
                self.layer_qubits, self.unscheduled_blocks
            )

            best_block = None
            if len(candidate_blocks) > 1:
                score_info = []
                for block_id, layer_assignment in candidate_blocks:
                    lookahead_blocks = deepcopy(candidate_blocks)
                    lookahead_blocks.remove((block_id, layer_assignment))
                    score = self._cost_function(
                        block_id, layer_assignment, lookahead_blocks
                    )
                    score_info.append((block_id, score))

                # Sort by score (lower is better)
                score_info.sort(key=lambda x: x[1], reverse=True)
                best_block = score_info[0][0]
                self._rank_intra_block(best_block, self.unscheduled_blocks)
            elif len(candidate_blocks) == 1:
                best_block = candidate_blocks[0][0]
                self._rank_intra_block(best_block, self.unscheduled_blocks)
            else:
                # Fallback: pick the first unscheduled block
                best_block = list(self.unscheduled_blocks)[0]
                self._rank_intra_block(best_block, self.unscheduled_blocks)

        return self.layer_rzzs

    def _find_candidate_blocks(
        self, layer_qubits: Dict[int, Set[int]], unscheduled_blocks: Set[int]
    ):
        """
        Three-step candidate block selection:
        1. Blocks where every RZZ in the block can be assigned a unique existing layer with no conflict.
        2. Blocks where at least one RZZ in the block can be scheduled into any existing layer.
        3. If none, pick the first unscheduled block.

        Returns:
            (candidates: list, strategy_id: int)

            - candidates: For full-fit, list of (block_id, layer_assignment).
                          For partial-fit or fallback, list of block_id.
            - strategy_id: 1, 2 or 3 for reporting/debug.
        """
        candidate_blocks = []
        # candidate_full_blocks = []
        # candidate_partial_blocks = []
        # qubit_degrees = self._build_qubit_degrees(unscheduled_blocks)

        pool_res = None
        pool_args = []
        for block_id in unscheduled_blocks:
            rzz_gates = self.block_gate_ids[block_id]
            # args = [block_id, rzz_gates, layer_qubits, self.rzzs_info, qubit_degrees]
            args = [block_id, rzz_gates, layer_qubits, self.rzzs_info]
            pool_args.append(args)
        with Pool() as pool:
            pool_res = pool.map(self._multiprocess_finding_layers, pool_args)

        for block_id, layer_assignment, exist_one_placed in pool_res:
            rzz_gates = self.block_gate_ids[block_id]

            if exist_one_placed:
                candidate_blocks.append((block_id, layer_assignment))

        return candidate_blocks

    def _multiprocess_finding_layers(self, args):
        # block_id, rzz_gates, layer_qubits, rzzs_info, qubit_degrees = args
        # layer_assignment, exist_one_placed = self._find_layers_for_block(rzz_gates, layer_qubits, rzzs_info, qubit_degrees)
        block_id, rzz_gates, layer_qubits, rzzs_info = args
        layer_assignment, exist_one_placed = self._find_layers_for_block(
            rzz_gates, layer_qubits, rzzs_info
        )

        return block_id, layer_assignment, exist_one_placed

    def _find_layers_for_block(
        self, rzz_gates, layer_qubits: Dict[int, Set[int]], rzzs_info
    ):
        """
        Try to assign each RZZ gate in the block to a unique, non-conflicting layer.
        Returns: (fits: bool, layer_assignment: Dict[rzz_id, layer])
        """
        layer_assignment = {}
        copy_layer_qubits = deepcopy(layer_qubits)
        layers = list(copy_layer_qubits.keys())

        # # Sort: first by (qubit connectivity × communication distance) in descending order
        # sorted_rzz_gates = sorted(
        #     rzz_gates,
        #     key=lambda rzz: self._gate_connectivity_score(rzz, self.rzzs_info, qubit_degrees),
        #     reverse=True,
        # )

        exist_one_placed = False
        for rzz_id in rzz_gates:
            _, qi, qj, _ = rzzs_info[rzz_id]
            placed = False

            # Try to put the gate in an existing layer
            for lay in layers:
                if (
                    qi not in copy_layer_qubits[lay]
                    and qj not in copy_layer_qubits[lay]
                ):
                    layer_assignment[rzz_id] = lay
                    copy_layer_qubits[lay].add(qi)
                    copy_layer_qubits[lay].add(qj)
                    placed = True
                    break

                if lay in list(layer_qubits.keys()):
                    if qi not in layer_qubits[lay] and qj not in layer_qubits[lay]:
                        exist_one_placed = True

            if not placed:
                # Create a new layer
                new_lay = len(copy_layer_qubits.keys())
                copy_layer_qubits[new_lay].add(qi)
                copy_layer_qubits[new_lay].add(qj)
                layers = list(copy_layer_qubits.keys())
                layer_assignment[rzz_id] = new_lay

        return layer_assignment, exist_one_placed

    def _layer_matching_score(
        self,
        gid: int,
        layer: int,
        coloring: Dict[int, int],
        layer_colors: Dict[int, set],
    ) -> int:
        """Compute whether the gate's color matches any color used in this layer."""
        color = coloring[gid]
        if color in layer_colors[layer]:
            return 1
        return 0

    def _cost_function(
        self,
        block_id: int,
        layer_assignment: Dict[int, int],
        lookahead_blocks: List[Tuple],
    ) -> float:
        fst_score = 0
        lookahead_score = 0

        # Compute the first score based on layer assignment
        rzz_gates = self.block_gate_ids[block_id]
        for rzz_id in rzz_gates:
            assigned_layer = layer_assignment[rzz_id]
            _, _, _, d = self.rzzs_info[rzz_id]
            current_rzz_score = (self.num_rzzs - assigned_layer) / self.num_rzzs * d
            fst_score += current_rzz_score

        # # Compute the lookahead score
        # copy_layer_qubits = deepcopy(self.layer_qubits)
        # for rzz_id in rzz_gates:
        #     _, qi, qj, _ = self.rzzs_info[rzz_id]
        #     lay = layer_assignment[rzz_id]
        #     copy_layer_qubits[lay].add(qi)
        #     copy_layer_qubits[lay].add(qj)
        # copy_unscheduled_blocks = deepcopy(self.unscheduled_blocks)
        # copy_unscheduled_blocks.remove(block_id)
        # lookahead_score = self._lookahead_cost_function(copy_layer_qubits, copy_unscheduled_blocks)

        lookahead_score = self._lookahead_cost(lookahead_blocks)

        return self.omega_1 * fst_score + self.omega_2 * lookahead_score

    def _lookahead_cost(self, lookahead_candidate_blocks) -> float:
        if not lookahead_candidate_blocks:
            return 0.0

        lookahead_scores = 0.0
        for block_id, layer_assignment in lookahead_candidate_blocks:
            rzz_gates = self.block_gate_ids[block_id]
            for rzz_id in rzz_gates:
                assigned_layer = layer_assignment[rzz_id]
                _, _, _, d = self.rzzs_info[rzz_id]
                current_rzz_score = (self.num_rzzs - assigned_layer) / self.num_rzzs * d
                lookahead_scores += current_rzz_score

        return lookahead_scores / len(lookahead_candidate_blocks)

    # TODO: To be enhanced
    def _lookahead_cost_function(
        self, new_layer_qubits: Dict[int, List[int]], new_unscheduled_blocks: Set[int]
    ) -> float:
        candidate_blocks = self._find_candidate_blocks(
            new_layer_qubits, new_unscheduled_blocks
        )
        if not candidate_blocks:
            return 0.0

        lookahead_scores = 0.0
        for block_id, layer_assignment in candidate_blocks:
            rzz_gates = self.block_gate_ids[block_id]
            for rzz_id in rzz_gates:
                assigned_layer = layer_assignment[rzz_id]
                _, _, _, d = self.rzzs_info[rzz_id]
                current_rzz_score = (self.num_rzzs - assigned_layer) / self.num_rzzs * d
                lookahead_scores += current_rzz_score

        return lookahead_scores / len(candidate_blocks)

    def _build_conflict_graph(
        self, rzzs_info: Dict[int, Tuple[int, int, int, int]]
    ) -> nx.Graph:
        """
        Build a conflict graph: nodes are gate ids, edges indicate shared qubit usage.
        """
        conflict_graph = nx.Graph()
        conflict_graph.add_nodes_from(rzzs_info.keys())

        rzz_ids = list(rzzs_info.keys())
        for i in range(len(rzz_ids)):
            fst_rzz_id = rzz_ids[i]
            _, qi, qj, _ = rzzs_info[fst_rzz_id]
            fst_qubit_pair = {qi, qj}
            for j in range(i + 1, len(rzz_ids)):
                snd_rzz_id = rzz_ids[j]
                _, qi_2, qj_2, _ = rzzs_info[snd_rzz_id]
                snd_qubit_pair = {qi_2, qj_2}
                if fst_qubit_pair & snd_qubit_pair:  # If gates share at least one qubit
                    conflict_graph.add_edge(fst_rzz_id, snd_rzz_id)

        return conflict_graph

    def _build_qubit_degrees(self, unscheduled_blocks: Set[int]) -> nx.Graph:
        """
        Build a graph where nodes are qubits, and an edge exists if there is an RZZ gate
        (still in an unscheduled block) connecting those two qubits.

        Args:
            unscheduled_blocks: Set of block_ids that have not been scheduled yet.

        Returns:
            G: A NetworkX graph with qubits as nodes and edges for each unscheduled RZZ.
        """
        degree_dict = defaultdict(int)
        # Collect all qubits appearing in unscheduled blocks
        for _, (block_id, qi, qj, _) in self.rzzs_info.items():
            if block_id in unscheduled_blocks:
                degree_dict[qi] += 1
                degree_dict[qj] += 1

        return degree_dict

    def _rank_intra_block(
        self,
        block_id: int,
        unscheduled_blocks: Set[int],
    ) -> int:
        """
        Place all gates from the specified block into the earliest possible layers,
        with long-distance gates prioritized. Updates the layer_rzzs and layer_qubits in place.
        Returns the highest layer index used after scheduling this block.
        """
        qubit_degrees = self._build_qubit_degrees(unscheduled_blocks)

        # Retrieve all gate IDs belonging to this block
        rzz_gates = self.block_gate_ids[block_id]

        # Sort: first by (qubit connectivity × communication distance) in descending order
        sorted_rzz_gates = sorted(
            rzz_gates,
            key=lambda rzz: self._gate_connectivity_score(
                rzz, self.rzzs_info, qubit_degrees
            ),
            reverse=True,
        )

        for rzz_id in sorted_rzz_gates:
            _, qi, qj, d = self.rzzs_info[rzz_id]
            # Try to place the gate in the earliest possible layer within a continuous region
            # We aim to keep all gates of the block as close together as possible
            cur_lay = self._find_lowest_available_layer(qi, qj, self.layer_qubits)
            self.layer_rzzs[cur_lay].add((rzz_id, (qi, qj), d, block_id))
            self.layer_qubits[cur_lay].add(qi)
            self.layer_qubits[cur_lay].add(qj)

        # After scheduling this block, update the state
        self.scheduled_blocks.add(block_id)  # Mark block as scheduled
        self.scheduled_rzzs.update(
            sorted_rzz_gates
        )  # Add its gates to the scheduled gate set
        self.unscheduled_blocks.remove(block_id)  # Remove it from remaining blocks

    def _find_lowest_available_layer(
        self, qi: int, qj: int, layer_qubits: Dict[int, List[int]]
    ) -> int:
        """
        Find the lowest layer from current max_layer down to 0 where the RZZ gate (qi, qj) can be placed.

        Args:
            qi, qj: Qubits the RZZ gate acts on.
            layer_qubits: Mapping from layer index to set of used qubits.

        Returns:
            The lowest valid layer index where the gate can be placed.
            If none found, returns top_layer + 1 (i.e., a new layer is needed).
        """

        top_layer = len(layer_qubits) - 1
        for lay in range(top_layer + 1):
            if qi not in layer_qubits[lay] and qj not in layer_qubits[lay]:
                return lay

        return top_layer + 1

    def _gate_connectivity_score(self, rzz_id, rzzs_info, qubit_degrees):
        _, qi, qj, d = rzzs_info[rzz_id]
        connectivity = (qubit_degrees[qi] + qubit_degrees[qj]) / 2
        return connectivity * d


class LocalRZZRank:
    def __init__(self, rzz_list: List[Tuple[int, int]]):
        self.rzz_list = rzz_list
        self.G = self._build_graph()
        self.coloring = {}
        self.layered_gates = []

    def run(self):
        # Vertex coloring: assign colors (layers) so that adjacent RZZ gates do not share a layer
        self.coloring = nx.coloring.greedy_color(
            self.G, strategy="saturation_largest_first"
        )
        color_to_gate_indices = defaultdict(set)
        for gate_idx, color in self.coloring.items():
            color_to_gate_indices[color].add(gate_idx)
        # Sort the layers by number of RZZ gates (vertices) in descending order
        sorted_layers = sorted(
            color_to_gate_indices.values(), key=lambda x: len(x), reverse=True
        )
        # Map from indices to original RZZ gate tuples
        self.layered_gates = [
            [self.rzz_list[idx] for idx in layer] for layer in sorted_layers
        ]

        return self.layered_gates

    def _build_graph(self):
        G = nx.Graph()
        n = len(self.rzz_list)
        # Add each RZZ gate as a node
        for idx in range(n):
            G.add_node(idx)
        # Add an edge between nodes if the two RZZ gates share any qubit
        for i in range(n):
            for j in range(i + 1, n):
                if set(self.rzz_list[i]) & set(self.rzz_list[j]):
                    G.add_edge(i, j)
        return G
