"""
Generate MOFs: sample building blocks, predict the structures with AtomMOF, write CIF files.

    python src/generate.py ckpt_path=logs/bwdb/medium.ckpt num_samples=100 output_dir=<dir>

Stages:
    1. The sequence generator (ported from MOFFlow-2) samples one building-block sequence per MOF.
       `target_property=<value>` selects the generator conditioned on CO2 working capacity.
    2. The sequences become AtomMOF inputs (metal node templates and RDKit linker conformers).
    3. AtomMOF predicts the structures. `steering=true` turns on Feynman-Kac steering.
    4. The structures are written as CIF files. `reset_hydrogens=true` resets hydrogen bond lengths first.

Outputs in `output_dir`:
    sequences.json                        sampled sequences
    inputs/                               model inputs (LMDB)
    skipped.json                          sequences that could not be converted, with the reason
    predictions/collated_predictions.pt   predicted structures (before the hydrogen reset)
    cif/pred_<index>.cif                  <index> = position of the sequence in sequences.json
    summary.json                          counts and options
"""
import os
import json
from argparse import Namespace
from pathlib import Path
from typing import Optional

import hydra
import numpy as np
import rootutils
import torch
import lightning as L
from joblib import Parallel, delayed
from omegaconf import DictConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.evaluation import collate_predictions
from src.generation.cif import write_cif
from src.generation.convert import convert_sequences
from src.generation.hydrogen import reset_hydrogens
from src.generation.sequence import SequenceGenerator
from src.models.simplemof_module import SimpleMOFModule
from src.predict import set_callbacks
from src.utils import RankedLogger, extras
from src.utils.lmdb_utils import get_data, read_lmdb

log = RankedLogger(__name__, rank_zero_only=True)


def sample_sequences(cfg: DictConfig) -> list:
    """Stage 1: sample building-block sequences, or read them from `seqs_json`."""
    if cfg.seqs_json is not None:
        with open(cfg.seqs_json) as f:
            return json.load(f)[: cfg.num_samples]

    conditional = cfg.target_property is not None
    ckpt_path = cfg.seq_ckpt_conditional if conditional else cfg.seq_ckpt_unconditional
    log.info(f"Sampling {cfg.num_samples} building-block sequences with <{ckpt_path}>")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = SequenceGenerator.from_checkpoint(ckpt_path, device=device)
    seqs = generator.sample(
        num_samples=cfg.num_samples,
        batch_size=cfg.seq_batch_size,
        temperature=cfg.temperature,
        target_property=cfg.target_property,
    )
    del generator
    torch.cuda.empty_cache()
    return seqs


def predict_structures(cfg: DictConfig, pred_dir: Path) -> Optional[list]:
    """Stage 3: same procedure as `src/predict.py`.

    Returns the sequence index of each predicted input, in dataset order, on the main process
    and None on the other processes.
    """
    datamodule = hydra.utils.instantiate(cfg.data)
    log.info(f"Loading model from checkpoint <{cfg.ckpt_path}>")
    model = SimpleMOFModule.load_from_checkpoint(str(cfg.ckpt_path), predict_args=cfg.predict_args)
    model.eval()

    trainer = hydra.utils.instantiate(
        cfg.trainer,
        logger=False,
        callbacks=set_callbacks(cfg, pred_dir),
        inference_mode=cfg.predict_args.steering_args.energy_fn != "mlip",
    )
    trainer.predict(model, datamodule=datamodule, return_predictions=False)
    trainer.strategy.barrier()  # with several devices: wait until every process has written its predictions
    if not trainer.is_global_zero:
        return None
    return [int(k) for k in datamodule._datasets["predict"].keys]


def write_structures(cfg: DictConfig, pred_dir: Path, lmdb_path: Path, keys: list, cif_dir: Path) -> dict:
    """Stage 4: collate the predictions, optionally reset hydrogens, write CIF files.

    `keys[i]` is the sequence index of the i-th prediction.
    """
    collate_predictions.main(Namespace(pred_dir=str(pred_dir), keep_raw_outputs=False))
    preds = torch.load(pred_dir / "collated_predictions.pt", map_location="cpu", weights_only=False)
    assert len(preds) == len(keys), f"{len(preds)} predictions for {len(keys)} inputs"

    txn = read_lmdb(lmdb_path).begin() if cfg.reset_hydrogens else None
    jobs, failed = [], {}
    for key, entry in zip(keys, preds):
        if entry is None:
            failed[key] = "prediction_failed"
            continue
        coords = entry["generated_coords"].numpy().astype(np.float64)  # (M, N, 3)
        lattices = entry["generated_lattice"].numpy().astype(np.float64)  # (M, 6)
        atom_types = entry["atom_types"].numpy()
        structure = get_data(txn, str(key)) if cfg.reset_hydrogens else None
        if structure is not None:
            input_types = np.concatenate([np.asarray(block.atomic_numbers) for block in structure.blocks])
            assert np.array_equal(input_types, atom_types), f"Atoms of prediction {key} do not match its input"
        for m in range(coords.shape[0]):
            xyz = reset_hydrogens(structure, coords[m]) if cfg.reset_hydrogens else coords[m]
            name = f"pred_{key}.cif" if coords.shape[0] == 1 else f"pred_{key}_{m}.cif"
            jobs.append((key, delayed(write_cif)(xyz, lattices[m], atom_types, cif_dir / name)))

    cif_dir.mkdir(parents=True, exist_ok=True)
    written = Parallel(n_jobs=cfg.num_cpus)(job for _, job in jobs)
    for (key, _), ok in zip(jobs, written):
        if not ok:
            failed[key] = "non_finite_values"
    return {"num_cif_files": int(sum(written)), "failed_predictions": failed}


def generate(cfg: DictConfig) -> None:
    out_dir = Path(cfg.output_dir)
    seq_file = out_dir / "sequences.json"
    lmdb_path = Path(cfg.data.lmdb_dir) / f"{cfg.data.lmdb_suffix}_{cfg.data.predict_split}.lmdb"
    pred_dir = out_dir / "predictions"

    if cfg.steering:
        cfg.predict_args.use_sde_coords = True
        cfg.predict_args.steering_args.fk_steering = True
        # The MLIP evaluates every particle of every structure in a batch: smaller batches limit GPU memory.
        cfg.data.dynamic.max_batch_size = min(cfg.data.dynamic.max_batch_size, cfg.steering_max_batch_size)
    if cfg.predict_args.sampling_steps is None:
        cfg.predict_args.sampling_steps = 200 if cfg.steering else 10

    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)

    # With several devices, Lightning starts this script once more per extra device.
    # Those processes only predict; the main process has already written the inputs.
    is_main_process = int(os.environ.get("LOCAL_RANK", 0)) == 0
    summary = {}
    if is_main_process:
        if seq_file.exists():
            raise FileExistsError(f"{out_dir} already holds a generation run. Choose a new `output_dir`.")
        if not Path(cfg.ckpt_path).exists():
            raise FileNotFoundError(f"AtomMOF checkpoint not found: {cfg.ckpt_path}")
        seqs = sample_sequences(cfg)
        seq_file.write_text(json.dumps(seqs, indent=2))

        log.info(f"Building model inputs for {len(seqs)} sequences")
        conversion = convert_sequences(seqs, str(lmdb_path), cfg.metal_lib, seed=cfg.seed, num_cpus=cfg.num_cpus)
        (out_dir / "skipped.json").write_text(json.dumps(conversion["skipped"], indent=2))
        log.info(f"Converted {conversion['num_converted']} / {len(seqs)} sequences. Skipped: {conversion['failures']}")
        if conversion["num_converted"] == 0:
            raise RuntimeError("No sequence could be converted to a model input.")
        summary = {
            "num_sequences": len(seqs),
            "num_converted": conversion["num_converted"],
            "skipped": conversion["failures"],
        }

    keys = predict_structures(cfg, pred_dir)
    if keys is None:
        return

    summary.update(write_structures(cfg, pred_dir, lmdb_path, keys, out_dir / "cif"))
    summary.update({
        "target_property": cfg.target_property,
        "reset_hydrogens": cfg.reset_hydrogens,
        "steering": cfg.steering,
        "sampling_steps": cfg.predict_args.sampling_steps,
    })
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info(f"Wrote {summary['num_cif_files']} CIF files to {out_dir / 'cif'}")


@hydra.main(version_base="1.3", config_path="../configs", config_name="generate.yaml")
def main(cfg: DictConfig) -> None:
    extras(cfg)
    generate(cfg)


if __name__ == "__main__":
    main()
