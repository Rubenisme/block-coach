"""Shape catalogue for the dealer.

Recognition does not depend on this list: any shape seen on screen is
accepted. The catalogue only defines what the simulator can deal. It is a
starting guess (common shapes of this genre, all orientations) and should be
refined with shapes and frequencies observed in recordings
(see ``blockcoach.engine.dealer``).
"""
from __future__ import annotations

from .board import Piece


def _rotations(p: Piece) -> list[Piece]:
    out, cur = [], p
    for _ in range(4):
        if cur not in out:
            out.append(cur)
        cur = Piece.from_cells((c, -r) for r, c in cur.cells)
    return out


def _mirror(p: Piece) -> Piece:
    return Piece.from_cells((r, -c) for r, c in p.cells)


def _family(art: str, mirror: bool = False) -> list[Piece]:
    base = Piece.from_ascii(art)
    shapes = _rotations(base)
    if mirror:
        for s in _rotations(_mirror(base)):
            if s not in shapes:
                shapes.append(s)
    return shapes


FAMILIES: dict[str, list[Piece]] = {
    "dot": _family("#"),
    "I2": _family("##"),
    "I3": _family("###"),
    "I4": _family("####"),
    "I5": _family("#####"),
    "O2": _family("##\n##"),
    "O3": _family("###\n###\n###"),
    "R23": _family("###\n###"),           # 2x3 and 3x2 rectangles
    "V3": _family("##\n#."),             # 3-cell corner
    "L4": _family("#.\n#.\n##", mirror=True),
    "T4": _family("###\n.#."),
    "S4": _family(".##\n##.", mirror=True),
    "V5": _family("#..\n#..\n###"),      # big 3x3 corner
}

# NewWoodBlock recordings contain only one handedness of L and zigzag.
WOOD_FAMILIES = [
    FAMILIES["dot"], FAMILIES["I2"], FAMILIES["I3"], FAMILIES["I4"],
    FAMILIES["O2"], FAMILIES["V3"], _family("#.\n#.\n##"),
    FAMILIES["T4"], _family("##.\n.##"), FAMILIES["V5"],
]

CATALOGUE: list[Piece] = []
FAMILY_OF: dict[Piece, str] = {}
for _name, _shapes in FAMILIES.items():
    for _s in _shapes:
        if _s not in FAMILY_OF:
            CATALOGUE.append(_s)
            FAMILY_OF[_s] = _name

# Shapes whose placeability says most about how healthy a board is.
HARD_SHAPES: list[Piece] = [
    Piece.from_ascii("###\n###\n###"),
    Piece.from_ascii("#####"),
    Piece.from_ascii("#\n#\n#\n#\n#"),
    Piece.from_ascii("###\n###"),
    Piece.from_ascii("##\n##\n##"),
    *FAMILIES["V5"],
]
