# All-Atom Flow Matching for MOF-Adsorbate Structure Prediction (AtomMOF)

[![arXiv](https://img.shields.io/badge/arXiv-2602.07351-b31b1b.svg)](https://www.arxiv.org/abs/2602.07351)

<!-- Add any additional badges here, e.g.: -->
<!-- [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) -->

<p align="center">
  <img src="assets/overview.png" width="60%" />
</p>

## News

- **2026-12-22 (v1.2.0):** Added **MOF generation**. You can now generate MOF structures from scratch! We use the building block generator from [MOFFlow-2](https://github.com/nayoung10/MOFFlow-2) and use AtomMOF to assemble them into MOFs. On unconditional generation, AtomMOF-M reaches up to 61.4% VNU (MOFFlow-2: 31.5%). See [MOF Generation](#mof-generation).

  <p align="center">
    <img src="assets/generation_vnu.png" width="60%" alt="VNU of MOFFlow-2 and AtomMOF-M variants on 10,000 unconditional samples" />
  </p>

- **2026-11-06 (v1.1.0):** Fixed the unit-cell orientation used in BWDB evaluation. BWDB match rates are higher than reported in arXiv v1 (e.g., AtomMOF-L 12.97% → 15.22% at stol 0.3). Evaluation scripts now require `--data`. Thanks to Tin Hadži Veljković ([@stases](https://github.com/stases)) for reporting it. See the [release notes](https://github.com/nayoung10/AtomMOF/releases/tag/v1.1.0).

## Table of Contents

- [News](#news)
- [Installation](#installation)
  - [Clone Repository](#clone-repository)
  - [Setup Environment](#setup-environment)
- [Preprocessing Data](#preprocessing-data)
- [Download Checkpoints](#download-checkpoints)
- [Training](#training)
  - [Pretraining](#pretraining)
  - [Fine-Tuning](#fine-tuning)
- [Generating Predictions](#generating-predictions)
- [MOF Generation](#mof-generation)
  - [Unconditional generation](#unconditional-generation)
  - [Conditional generation](#conditional-generation)
- [Evaluation](#evaluation)
  - [BWDB](#bwdb)
  - [ODAC25](#odac25)
- [📚 Citation](#-citation)

## Installation

### Clone Repository

```bash
git clone https://github.com/nayoung10/AtomMOF.git
cd AtomMOF
```

### Setup Environment

We use [`uv`](https://github.com/astral-sh/uv) for fast, reproducible dependency management.

**Install `uv`:**

```bash
wget -qO- https://astral.sh/uv/install.sh | sh
```

**Create and activate the environment:**

```bash
uv venv atommof  --python 3.10.12
source atommof /bin/activate
```

**Install dependencies:**

```bash
# Install PyTorch (CUDA 12.6)
uv pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu126

# Install remaining dependencies
uv pip install -r requirements.txt
```

<details>
<summary><b>Blackwell and newer GPU support (CUDA 12.8+)</b></summary>

Replace the PyTorch installation step with:

```bash
uv pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
```

</details>

<details>
<summary><b>Troubleshooting: <code>pyeqeq</code> build error</b></summary>

If you encounter a compilation error with the `pyeqeq` package, set the C++ standard header flag before installing:

```bash
CXXFLAGS="-include cstdint" uv pip install -r requirements.txt
```

</details>

<!-- Optional: mention any external tools needed -->
<!-- For **[feature name]**, we need to install `[tool]` from [here](https://link-to-tool). -->

## Preprocessing Data

There are two options for preparing the dataset:

1. Use our preprocessed dataset.
2. Preprocess the dataset yourself: first download the raw dataset from [source](https://link-to-raw-data), then run our scripts for further processing.

<!-- Optional note about building from scratch -->
<!-- **Note:** If you want to build your own dataset from raw files, start by processing them with the scripts provided in [dependency](https://link), then apply our preprocessing pipeline. -->

### Option 1: Use Preprocessed Data

Download the preprocessed dataset from [Hugging Face (`nayoung10/AtomMOF-data`)](https://huggingface.co/datasets/nayoung10/AtomMOF-data) into the `data/` directory:

```bash
mkdir -p data
hf download nayoung10/AtomMOF-data \
  --repo-type dataset \
  --include "bwdb/**" \
  --include "odac25/**" \
  --local-dir data
```

After download, the directory structure should look as follows:

```
data/
├── bwdb/
│   ├── metal/
│   │   └── metal_lib_csp.pkl
│   ├── bwdb_test_metadata.pkl
│   ├── bwdb_test.lmdb
│   ├── bwdb_train_metadata.pkl
│   ├── bwdb_train.lmdb
│   ├── bwdb_val_metadata.pkl
│   └── bwdb_val.lmdb
└── odac25/
    ├── metal/
    │   └── metal_dict_train.pkl
    ├── odac25_test_metadata.pkl
    ├── odac25_test.lmdb
    ├── odac25_train_metadata.pkl
    ├── odac25_train.lmdb
    ├── odac25_val_metadata.pkl
    ├── odac25_val.lmdb
    └── test_system_indices.pkl
```

### Option 2: Preprocess Data Yourself

<details>
<summary><b>Expand raw-data preprocessing steps (BWDB and ODAC25)</b></summary>

Preprocessing scripts are located in `src/preprocess/`. The overall pipeline is the same for both datasets—decompose MOFs into building blocks, build a metal library, extract features, and produce the final LMDB files—but the scripts differ because the raw source datasets are formatted differently. For example, the BWDB raw dataset is already decomposed with MOFid, whereas the ODAC25 raw dataset is already split and has been filtered with MOFChecker for validity.

> **Adapting to your own dataset:** If you want to apply this pipeline to a custom dataset, we recommend following the ODAC25 preprocessing as a reference, since it covers the MOFid extraction and could be more helpful.

#### BWDB

1. Download and extract raw BWDB dataset (`bw_db.tar.gz`) from [MOFDiff zenodo](https://zenodo.org/records/10806179).

2. **Filter and split** into train/val/test sets (filters MOFs by size):

```bash
python -m src.preprocess.bwdb.filter_and_split
```

3. **Check MOF validity** (filters out invalid MOFs using `MOFChecker`):

```bash
python -m src.preprocess.bwdb.valid_mofs
```

4. **Extract features:**

```bash
python -m src.preprocess.bwdb.extract_feats
```

5. **Build metal library** and produce the final LMDB files:

```bash
python -m src.preprocess.bwdb.metal_library
```

6. **Convert raw data to `Structure` format:**

```bash
python -m src.preprocess.bwdb.convert_data_to_structure \
  --lmdb_path <path/to/raw_lmdb> \
  --num_cpus <num_cpus>
```

Steps 2-5 use [Hydra](https://hydra.cc/) and read settings from `configs/preprocess.yaml`. You can override parameters from the command line (e.g., `preprocess.filter_and_split.num_cpus=32`).

#### ODAC25

1. Download and extract `odac25_filtered_train.tar.gz` and `odac25_filtered_val.tar.gz` from [ODAC25 Hugging Face](https://huggingface.co/facebook/ODAC25).

2. **Extract final frames** from each trajectory:

```bash
python -m src.preprocess.odac25.extract_final_frames -i data/odac25/train/mof_plus_adsorbate
python -m src.preprocess.odac25.extract_final_frames -i data/odac25/val/mof_plus_adsorbate
```

3. **Extract MOFid** (requires [`MOFid`](https://github.com/snurr-group/mofid)):

```bash
python -m src.preprocess.odac25.extract_mofid --dataset_dir data/odac25/train/mof_plus_adsorbate
python -m src.preprocess.odac25.extract_mofid --dataset_dir data/odac25/val/mof_plus_adsorbate
```

4. **Extract building blocks:**

```bash
python -m src.preprocess.odac25.extract_blocks --dataset_dir data/odac25/train/mof_plus_adsorbate --num_workers <num_workers>
python -m src.preprocess.odac25.extract_blocks --dataset_dir data/odac25/val/mof_plus_adsorbate --num_workers <num_workers>
```

5. **Construct metal library:**

```bash
python -m src.preprocess.odac25.metal_library --block_lmdb_dir data/odac25/train/mof_plus_adsorbate/blocks --num_workers <num_workers>
python -m src.preprocess.odac25.metal_library --block_lmdb_dir data/odac25/val/mof_plus_adsorbate/blocks --num_workers <num_workers>
```

6. **Reconstruct MOF** (extract features):

```bash
python -m src.preprocess.odac25.extract_feats --dataset_dir data/odac25/train/mof_plus_adsorbate --num_workers <num_workers>
python -m src.preprocess.odac25.extract_feats --dataset_dir data/odac25/val/mof_plus_adsorbate --num_workers <num_workers>
```

7. **Create train/val split:**

```bash
python -m src.preprocess.odac25.split_dataset_random --dataset_dir data/odac25 --val_split 0.02
```

Alternatively, if you have specific keys for the validation split:

```bash
python -m src.preprocess.odac25.split_dataset --dataset_dir data/odac25 --val_keys_path <path/to/val_keys>
```

8. **Replace nodes for test set** (substitute template metal structures):

```bash
python -m src.preprocess.odac25.replace_nodes
```

</details>

## Download Checkpoints

Download released model checkpoints from [Hugging Face (`nayoung10/AtomMOF-ckpt`)](https://huggingface.co/nayoung10/AtomMOF-ckpt).

Published checkpoint layout:

```text
├── bwdb/
│   ├── small.ckpt
│   ├── medium.ckpt
│   └── large.ckpt
├── odac25/
│   └── large.ckpt
└── generation/
    ├── seq_unconditional.ckpt
    ├── seq_conditional.ckpt
    └── metal_lib_csp.pkl
```

`generation/` is only needed for [MOF Generation](#mof-generation). It holds the building block generators of [MOFFlow-2](https://github.com/nayoung10/MOFFlow-2) (weights from [`nayoung10/mofflow2-ckpt`](https://huggingface.co/nayoung10/mofflow2-ckpt)) and the metal node templates.

Download all checkpoints:

```bash
mkdir -p logs
hf download nayoung10/AtomMOF-ckpt \
  --repo-type model \
  --include "bwdb/*.ckpt" \
  --include "odac25/*.ckpt" \
  --include "generation/*" \
  --local-dir logs
```

Download a single checkpoint (example: BWDB medium):

```bash
hf download nayoung10/AtomMOF-ckpt \
  --repo-type model \
  --include "bwdb/medium.ckpt" \
  --local-dir logs
```

Python example:

```python
from huggingface_hub import hf_hub_download

ckpt_path = hf_hub_download(
    repo_id="nayoung10/AtomMOF-ckpt",
    filename="bwdb/medium.ckpt",
    repo_type="model",
)
print(ckpt_path)
```

## Training

To run curriculum training, use `scripts/bwdb_train.sh` or `scripts/odac25_train.sh`. You must set the model dimensions (`TOKEN_S`, `TOKEN_Z`, `TOKEN_HEAD`) and the batch limit `MAX_ATOMS_SQUARE` (= $N_{\max}^2$) based on the model size. The values below are tuned for **8× B200 (~180 GB)** and **8× NVIDIA RTX Pro 6000 Blackwell Max-Q (96 GB)** GPUs.

| Parameter                                   | AtomMOF-S (Small) |                     AtomMOF-M (Medium) | AtomMOF-L (Large) |
| ------------------------------------------- | ----------------: | -------------------------------------: | ----------------: |
| `TOKEN_S`                                   |               256 |                                    512 |              1024 |
| `TOKEN_Z`                                   |               128 |                                    256 |               512 |
| `TOKEN_HEAD`                                |                 8 |                                      8 |                16 |
| `MAX_ATOMS_SQUARE` (Stage 1: Pretraining)   |         3,000,000 |                              1,000,000 |         1,000,000 |
| `MAX_ATOMS_SQUARE` (Stage 2: Fine-tuning 1) |         3,000,000 |                              1,000,000 |         1,000,000 |
| `MAX_ATOMS_SQUARE` (Stage 3: Fine-tuning 2) |         2,500,000 |                                800,000 |           800,000 |
| **GPU setup used**                          |  8× B200 (~180 GB) | 8× RTX Pro 6000 Blackwell Max-Q (96 GB) |  8× B200 (~180 GB) |

**Notes:**

- `MAX_ATOMS_SQUARE` controls the dynamic batch cap via $N_{\max}^2$. Decrease it if you hit OOM; increase it if you have memory headroom.
- **AtomMOF-M on B200:** a higher `MAX_ATOMS_SQUARE` of **(2,000,000; 2,000,000; 1,800,000)** for **(Stage 1; Stage 2; Stage 3)** may work. *So far, this has only been tested for Stage 1.*

If you'd like to design your own curriculum learning schedule or run each stage separately, the underlying commands are provided below:

<details>
<summary><b>Standalone pretraining and fine-tuning commands</b></summary>

### Pretraining

```bash
python src/train.py \
  data=<data_name> \
  trainer.devices=<num_gpus> \
  task_name=<task_name> \
  logger=wandb \
  +trainer.num_sanity_val_steps=0 \
  data.max_num_atoms=<max_atoms> \
  data.dynamic.max_num_atoms_square=<max_atoms_square> \
  model.training_args.lr_scheduler=af3
```

### Fine-Tuning

```bash
python src/train.py \
  data=<data_name> \
  trainer.devices=<num_gpus> \
  task_name=<task_name> \
  logger=wandb \
  +trainer.num_sanity_val_steps=0 \
  pretrained_ckpt_path=<ckpt_path> \
  data.max_num_atoms=<max_atoms> \
  data.dynamic.max_num_atoms_square=<max_atoms_square> \
  model.training_args.lr_scheduler=af3
```

</details>

## Generating Predictions

Generate samples and collate predictions. This pipeline is shared across both datasets:

```bash
# Generate samples
python src/predict.py \
  data=<data_name> \
  ckpt_path=<path/to/ckpt.pt> \
  trainer.devices=<num_devices> \
  predict_args.num_samples=<num_samples> \
  predict_args.sampling_steps=<num_sampling_steps> \
  data.predict_split=<data_split> \
  data.max_num_atoms=<max_num_atoms>

# Collate predictions
python src/evaluation/collate_predictions.py --pred_dir <path/to/pred_dir>
```

## MOF Generation

### Unconditional generation

| Model                                 | Valid (%) ↑ | VNU (%) ↑ | NBB (%) ↑ | Structure prediction cost ↓ |
| :------------------------------------ | ----------: | --------: | --------: | --------------------------: |
| MOFFlow-2                             |       39.04 |     31.45 |      9.97 |                      0.95 s |
| AtomMOF-M                             |       34.42 |     27.25 |      8.95 |                 **0.030 s** |
| AtomMOF-M + hydrogen reset            |       57.09 |     47.53 |     17.94 |                 **0.030 s** |
| AtomMOF-M + steering                  |       45.83 |     37.19 |     12.57 |                ≈ 12.5 GPU-s |
| AtomMOF-M + steering + hydrogen reset |   **72.28** | **61.39** | **24.62** |                ≈ 12.5 GPU-s |

Structure prediction cost is per structure on one NVIDIA H200 and excludes building block generation.

We add MOF generation to AtomMOF by placing a building block generator before the structure predictor. With steering (with `uma-s-1p2`) and hydrogen post-processing, AtomMOF-M reaches 61.39% VNU, whereas MOFFlow-2 reaches 31.45%.

Bare AtomMOF-M has a lower VNU than MOFFlow-2 (27.25% vs. 31.45%) because it often misplaces hydrogen atoms. MOFFlow-2 is relatively free of this issue because it keeps the given RDKit 3D conformers rigid. To mitigate this, we add a cheap post-processing step that moves each hydrogen along its predicted bond to match the bond length of the input conformer:

```text
predicted:     C ───────── H     1.31 Å
after reset:   C ────── H        1.09 Å  (bond length of the input conformer; direction unchanged)
```

This raises validity from 34.42% to 57.09% and VNU to 47.53%, while structure prediction stays about 30× faster than MOFFlow-2 (0.030 s vs. 0.95 s per structure). Adding MLIP-guided steering on top improves VNU further to 61.39%, but at a high inference cost (≈12.5 GPU-s per structure).

```bash
# reset_hydrogens and steering are optional (default: false)
python src/generate.py \
  ckpt_path=logs/bwdb/medium.ckpt \
  num_samples=<num_samples> \
  output_dir=<path/to/output_dir> \
  reset_hydrogens=true \
  steering=true
```

This samples the building blocks, predicts the structures and writes one CIF file per MOF to `<output_dir>/cif/`. Building block samples that cannot be converted to 3D inputs (about 4%) are skipped and listed in `<output_dir>/skipped.json`. Without the two options, the command gives the bare AtomMOF-M output.

**Note:** The command needs the files in `generation/` (see [Download Checkpoints](#download-checkpoints)). Note that steering runs with the default MLIP (eSEN). If steering runs out of GPU memory, lower `steering_max_batch_size` (default: 16). To use several GPUs, add `trainer.devices=<num_devices>`.

### Conditional generation

<p align="center">
  <img src="assets/generation_co2_wc.png" width="60%" alt="CO2 working-capacity distributions of MOFs generated by AtomMOF-M for targets of 2, 3 and 4 mmol/g" />
</p>

AtomMOF can also generate MOFs for a target property. We swap in the conditional building block generator of MOFFlow-2, which conditions on CO2 working capacity, and keep the structure predictor unchanged. This is a simplification: in a full model, structure prediction would also depend on the target. Still, raising the target from 2 to 4 mmol/g shifts the working capacity of the generated MOFs upward (mean 1.36 → 2.52 mmol/g), similar to MOFFlow-2 (1.50 → 2.29 mmol/g).

```bash
python src/generate.py \
  ckpt_path=logs/bwdb/medium.ckpt \
  num_samples=<num_samples> \
  target_property=<co2_working_capacity> \
  output_dir=<path/to/output_dir>
```

## Evaluation

### BWDB

#### Match Rate & RMSD

```bash
python -m src.evaluation.rmsd \
  --pred_dir <path/to/pred_dir> \
  --data bwdb \
  --num_cpus <num_cpus> \
  --stol <stol> \
  --ltol <ltol> \
  --angle_tol <angle_tol>
```

**Arguments:**

- `--pred_dir`: Path to the prediction directory containing `collated_predictions.pt` (output of `collate_predictions.py`).
- `--data`: Dataset the predictions come from (`bwdb` or `odac25`); sets the unit-cell orientation of the stored coordinates. Required by every evaluation script below; output files are named with it (e.g., `rmsd_results_bwdb_stol-0.5_ltol-0.3_angle-10.csv`).
- `--num_cpus`: Number of CPUs for parallel computation (default: 1).
- `--stol`: Site tolerance for structure matching (default: 0.5).
- `--ltol`: Length tolerance for structure matching (default: 0.3).
- `--angle_tol`: Angle tolerance in degrees for structure matching (default: 10).

#### Property Evaluation

Property evaluation requires [`zeo++`](https://www.zeoplusplus.org/download.html). After installing, set the `ZEO_PATH` environment variable to the `network` binary:

```bash
export ZEO_PATH=<path/to/zeo++/network>
python -m src.evaluation.property \
  --pred_dir <path/to/pred_dir> \
  --data bwdb \
  --num_cpus <num_cpus>
```

#### Feynman-Kac Steering

Feynman-Kac steering requires a pretrained MLIP checkpoint. Download `esen_sm_odac25_full.pt` from [Hugging Face (facebook/ODAC25)](https://huggingface.co/facebook/ODAC25) and place it in the `logs/` directory. To use a different MLIP, see `src/models/energy/mlip.py`.

To generate structures with Feynman-Kac steering, run the prediction script with steering arguments enabled:

```bash
python src/predict.py \
  data=bwdb \
  ckpt_path=<path/to/ckpt.pt> \
  trainer.devices=<num_devices> \
  predict_args.num_samples=1 \
  predict_args.sampling_steps=200 \
  data.predict_split=test \
  predict_args.use_sde_coords=true \
  # Steering arguments (default settings)
  predict_args.steering_args.fk_steering=true \
  predict_args.steering_args.num_particles=16 \
  predict_args.steering_args.fk_lambda=2.0 \
  predict_args.steering_args.fk_resampling_interval=5 \
  predict_args.steering_args.fk_start_time=0.80 \
  predict_args.steering_args.potential_mode=immediate
```

**Note:** Adjust `data.dynamic.max_num_atoms_square` based on GPU memory (e.g., `5e5` for medium, `2e5` for large models).

After generating steered structures, evaluate them with the following metrics:

##### Validity (with `MOFChecker`)

An MOF is considered valid if it passes all `MOFChecker` checks, including the presence of key elements (e.g., C/H and a metal), no atomic overlaps, chemically reasonable coordination environments, sufficient porosity, and no isolated molecules. Generates `validity_results_<data>.csv` in the prediction directory. Requires `zeo++` on your `PATH`.

```bash
export PATH="<path/to/zeo++>:$PATH"
python -m src.evaluation.validity --pred_dir <path/to/pred_dir> --data bwdb --num_cpus <num_cpus>
```

##### Structure Validity

A predicted crystal structure is considered valid if (i) all pairwise interatomic distances are at least 0.5 Å, and (ii) the unit-cell volume is at least 0.1 Å³. Generates `structure_validity_results_<data>.csv` in the prediction directory.

```bash
python -m src.evaluation.structure_validity --pred_dir <path/to/pred_dir> --data bwdb --num_cpus <num_cpus>
```

##### Energy Evaluation

Computes the MLIP energy levels for both predicted and ground-truth structures, which can then be used to compute the formation energy error (eV/atom). Generates `energy_results.csv` in `<pred_dir>/mlip_energy_<model_name>_<data>/`.

```bash
python -m src.evaluation.mlip_energy \
  --pred_dir <path/to/pred_dir> \
  --data bwdb \
  --mlip_model esen \
  --mlip_ckpt_dir <path/to/mlip_ckpt_dir>
```

### ODAC25

#### Coverage

Computes per-system RMSD between predicted and ground-truth structures. The primary metric reported in the paper is **coverage recall** (`cov_recall`).

```bash
python -m src.evaluation.odac25.system_rmsd \
  --system_index_path data/odac25/test_system_indices.pkl \
  --model_pred_path <path/to/collated_predictions.pt> \
  --num_cpus <num_cpus>
```

## 📚 Citation

If you find our work useful, please consider citing the following:

```bibtex
@article{kim2026atommof,
  title={AtomMOF: All-Atom Flow Matching for MOF-Adsorbate Structure Prediction},
  author={Kim, Nayoung and Kim, Honghui and Yu, Sihyun and Kim, Minkyu and Kim, Seongsu and Ahn, Sungsoo},
  journal={arXiv preprint arXiv:2602.07351},
  year={2026}
}
```
