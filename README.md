# HiQ-DF

**HiQ-DF** is a **QAOA circuit design framework** tailored for **near-term distributed quantum computing architectures**.

# ⚛️ Logo
![HiQ-DF Logo](HiQDF-logo.png)

## 📦 Installation
Clone the repository and install required dependencies:
```bash
git clone https://github.com/RoccoLoter/HiQ-DF.git
cd HiQ-DF
pip install -e .
```

## 🛠️ Usage
More usage tutorials can be found [here](tests/usage.ipynb).​

## 📂 Project Structure
```bash
HiQDF/                                 
├── src/                                
│   ├── pyhiqdf/                        # Core implementation
│   │   ├── dis_compiler/               # Quantum compilation algorithms for DQC
│   │   ├── frontend/                   # Config processing implementation
│   │   ├── map/                        # Core code of distributed qubit mapping algorithm (MHSA)
│   └── ├── hiqdf_qaoa.py               # Core code of HiQ-DF
│   └── ├── rerank_qaoa_circ.py         # Reranking QAOA circuits implementation
│   └── ├── hiqdf_global_config.py      # Relative path definition
├── tests/                              # Experimental files and usage tutorials​
│   ├── benchmarks/                     # Benchmark programs
│   ├── hardware_info/                  # Reconfiguration files for DQC architecture
│   ├── usage.ipynb                     # Usage tutorials​
│   ├── out_mhsa_map.json               # Mapping information 
│   ├── out_qaoa_circuit.qasm           # The output QAOA quantum circuit

```

## 📄 License
This project is licensed under the Apache 2.0.

## 📬 Contact 
- The code comments are still insufficient, and we will work on improving them.
- For questions, please contact listenwetnessluo@163.com or open an issue on GitHub.
