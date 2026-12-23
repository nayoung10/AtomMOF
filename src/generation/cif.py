"""Write predicted structures as CIF files."""
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.cif import CifWriter


def write_cif(coords: np.ndarray, lattice: np.ndarray, atom_types: np.ndarray, path: Path) -> bool:
    """
    Args:
        coords: Cartesian coordinates (N, 3).
        lattice: cell lengths and angles (6,). `Lattice.from_parameters` is the BWDB cell convention.
        atom_types: atomic numbers (N,).
    Returns:
        True if the file was written, False for a structure with non-finite values or an invalid cell.
    """
    coords = np.asarray(coords, dtype=np.float64)
    lattice = np.asarray(lattice, dtype=np.float64)
    if not (np.all(np.isfinite(coords)) and np.all(np.isfinite(lattice))):
        return False
    try:
        structure = Structure(
            lattice=Lattice.from_parameters(*lattice),
            species=np.asarray(atom_types).tolist(),
            coords=coords,
            coords_are_cartesian=True,
        )
        CifWriter(structure).write_file(path)
    except Exception:  # e.g. cell parameters that do not form a valid cell
        return False
    return True
