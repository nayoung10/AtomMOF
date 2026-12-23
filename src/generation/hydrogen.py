"""
Hydrogen reset: post-processing of a predicted structure.

Each hydrogen atom moves along its predicted bond direction until the bond has the length it has
in the input building-block conformer. No other atom moves and the unit cell does not change.
"""
import numpy as np


def reset_hydrogens(structure, coords: np.ndarray) -> np.ndarray:
    """
    Args:
        structure: input Structure (building blocks with their conformers and bonds).
        coords: predicted Cartesian coordinates (N, 3), atoms ordered as the concatenated blocks.
    Returns:
        coordinates (N, 3) with reset hydrogen positions.
    """
    coords = coords.copy()
    offset = 0
    for block in structure.blocks:
        z = np.asarray(block.atomic_numbers)
        ref = np.asarray(block.cart_coords)
        for a, b in np.asarray(block.bond_indices).T:
            for i, j in ((a, b), (b, a)):  # a bond is stored in one direction only
                if not (z[i] == 1 and z[j] != 1):  # hydrogen i bonded to heavy atom j
                    continue
                ref_len = np.linalg.norm(ref[i] - ref[j])
                vec = coords[offset + i] - coords[offset + j]
                cur_len = np.linalg.norm(vec)
                if cur_len > 1e-6:
                    coords[offset + i] = coords[offset + j] + vec * (ref_len / cur_len)
        offset += len(z)
    return coords
