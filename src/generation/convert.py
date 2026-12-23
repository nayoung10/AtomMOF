"""
Convert building-block sequences to AtomMOF inputs (Structure objects in an LMDB).

One sequence, "<BOS> metal.metal <SEP> linker.linker <EOS>", becomes one Structure with NODE blocks
(templates from the metal library) and LINKER blocks (RDKit ETKDG conformers with hydrogens).
There is no ground truth: coordinates are zero and the lattice is a placeholder.

The block construction mirrors the BWDB test set: a building block is built from its SMILES, stored
as a MolBlock, and gets a fresh ETKDG conformer as the input conformation.

The LMDB key is the index of the sequence in the input list. Sequences that cannot be built are
skipped and reported.
"""

import re
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from tqdm import tqdm
from joblib import Parallel, delayed

from src.data.types import Structure
from src.utils.lmdb_utils import write_lmdb
from src.preprocess.bwdb.convert_data_to_structure import rdkit_mol_to_block

# Placeholder cell for inputs without ground truth (never used by sampling).
DUMMY_LATTICE = np.array([10.0, 10.0, 10.0, 90.0, 90.0, 90.0], dtype=np.float32)
BRACKET_ATOM = re.compile(r"\[[^\]]+\]")


def parse_sequence(seq: str):
    """Split a generated sequence into metal and organic building-block SMILES.

    Same parsing as MOFFlow-2 (`MOFGenDataset._parse_gen_seqs`): metal blocks are written
    without dots between atoms, e.g. "[Cu+][Cu+]", and are restored to "[Cu+].[Cu+]".
    """
    if "<SEP>" not in seq:
        return None, None
    metal_part, organic_part = seq.split("<SEP>", maxsplit=1)
    metal_part = metal_part.replace("<BOS>", "").replace("<EOS>", "").replace("<PAD>", "").strip()
    organic_part = organic_part.replace("<EOS>", "").replace("<PAD>", "").strip()
    metals = [".".join(BRACKET_ATOM.findall(s)) for s in metal_part.split(".") if s]
    organics = [s for s in organic_part.split(".") if s]
    return metals, organics


def build_linker(smiles: str, seed: int):
    """SMILES -> RDKit Mol with explicit hydrogens and an ETKDG conformer, or None."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)

    # MOFFlow-2 step: embed and store as a MolBlock.
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) < 0:
        return None
    mol = Chem.MolFromMolBlock(Chem.MolToMolBlock(mol), removeHs=False)
    if mol is None:
        return None

    # BWDB test-set step: fresh ETKDG conformer, relaxed with UFF, as the model's reference coordinates.
    # Same procedure as `src.utils.mol_utils.compute_3d_conformer`, with a seed.
    mol.RemoveAllConformers()
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    try:
        conf_id = AllChem.EmbedMolecule(mol, params)
        if conf_id == -1:
            params.useRandomCoords = True
            conf_id = AllChem.EmbedMolecule(mol, params)
        if conf_id == -1:
            return None
        AllChem.UFFOptimizeMolecule(mol, confId=conf_id, maxIters=1000)
    except (RuntimeError, ValueError):  # force field or sanitization problem: keep the embedded conformer
        pass
    return mol if mol.GetNumConformers() > 0 else None


def convert_sequence(idx: int, seq: str, metal_library: dict, seed: int):
    """Return (idx, pickled Structure or None, failure reason or None)."""
    RDLogger.DisableLog("rdApp.*")  # here, because this function runs in worker processes
    try:
        metals, organics = parse_sequence(seq)
        if metals is None:
            return idx, None, "no_sep"
        if len(metals) == 0 or len(organics) == 0:
            return idx, None, "empty_metal_or_organic"

        metal_mols = []
        for smi in metals:
            if smi not in metal_library:
                return idx, None, "metal_not_in_library"
            metal_mols.append(metal_library[smi])

        organic_mols = []
        for j, smi in enumerate(organics):
            mol = build_linker(smi, seed=seed + 1000 * idx + j)
            if mol is None:
                return idx, None, "linker_build_failed"
            organic_mols.append(mol)

        # Order as in MOFFlow-2: metals, then organics, each by increasing molecular weight.
        metal_mols = sorted(metal_mols, key=Descriptors.ExactMolWt)
        organic_mols = sorted(organic_mols, key=Descriptors.ExactMolWt)
        blocks = [rdkit_mol_to_block(m, "NODE") for m in metal_mols]
        blocks += [rdkit_mol_to_block(m, "LINKER") for m in organic_mols]

        num_atoms = sum(b.atomic_numbers.shape[0] for b in blocks)
        structure = Structure(
            blocks=blocks,
            cart_coords=np.zeros((num_atoms, 3), dtype=np.float32),
            frac_coords=np.zeros((num_atoms, 3), dtype=np.float32),
            lattice=DUMMY_LATTICE.copy(),
            cell=np.eye(3, dtype=np.float32) * 10.0,
            info={"sequence": seq, "num_metal": len(metal_mols), "num_organic": len(organic_mols)},
        )
        return idx, pickle.dumps(structure), None
    except Exception as e:  # e.g. RDKit sanitization errors
        return idx, None, f"exception:{type(e).__name__}: {e}"


def convert_sequences(seqs: list, out_lmdb: str, metal_lib: str, seed: int = 42, num_cpus: int = 1) -> dict:
    """Write the LMDB and its metadata index. Return a summary with the skipped sequences."""
    seed = 0 if seed is None else int(seed)

    if not Path(metal_lib).exists():
        raise FileNotFoundError(
            f"Metal library not found: {metal_lib}. "
            "Download `generation/` from https://huggingface.co/nayoung10/AtomMOF-ckpt (see README)."
        )
    with open(metal_lib, "rb") as f:
        metal_library = pickle.load(f)

    results = Parallel(n_jobs=num_cpus)(
        delayed(convert_sequence)(i, seq, metal_library, seed)
        for i, seq in enumerate(tqdm(seqs, desc="Building inputs"))
    )

    out_path = Path(out_lmdb)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    skipped = {}
    metadata = {}
    env = write_lmdb(out_path)
    with env.begin(write=True) as txn:
        for idx, data, reason in results:
            if data is None:
                skipped[idx] = reason
                continue
            key = str(idx).encode("ascii")
            txn.put(key, data)
            metadata[key] = {"num_atoms": pickle.loads(data).cart_coords.shape[0]}
    env.close()

    # Index read by BWDBDataset; its order defines the dataset index of each key.
    with open(out_path.parent / f"{out_path.stem}_metadata.pkl", "wb") as f:
        pickle.dump(metadata, f)

    return {
        "num_sequences": len(seqs),
        "num_converted": len(metadata),
        "failures": dict(Counter(reason.split(": ")[0] for reason in skipped.values())),
        "skipped": skipped,
        "keys": [int(k) for k in metadata],
    }
