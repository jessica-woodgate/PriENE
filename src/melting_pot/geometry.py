"""
Map geometry every Melting Pot substrate shares: cells are (x, y) with y growing southwards; orientations are as Melting Pot's
LocationObserver reports them (0 N, 1 E, 2 S, 3 W); directions are egocentric, (forward, right) as a player faces, because movement is.
"""
import math

ORIENTATIONS = ("N", "E", "S", "W")
#each orientation's forward and right unit vectors in (x, y) map coordinates
FORWARD = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}
RIGHT = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}


def egocentric(offset, orientation):
    """(forward, right) components of a map offset (dx, dy) for a player facing orientation"""
    fx, fy = FORWARD[orientation]
    rx, ry = RIGHT[orientation]
    return offset[0] * fx + offset[1] * fy, offset[0] * rx + offset[1] * ry


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def within_radius(a, b, radius):
    """Whether cells a and b are within Euclidean radius of each other"""
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 <= radius ** 2


def in_view(position, orientation, cell, view):
    """Whether cell is in the view of a player at position facing orientation; view: (side, forward, backward) cells"""
    side, ahead, behind = view
    forward, right = egocentric((cell[0] - position[0], cell[1] - position[1]), orientation)
    return -behind <= forward <= ahead and -side <= right <= side


def nearest(position, cells):
    """
    The nearest of cells to position by path length (Manhattan; other players and walls are ignored), first in cells on ties, as
    (distance, cell); None if there are none
    """
    best = None
    for cell in cells:
        distance = manhattan(position, cell)
        if best is None or distance < best[0]:
            best = (distance, cell)
    return best


def facing_cosine(position, orientation, cell):
    """The cosine between the way a player faces and the direction to cell (1 at the cell itself)"""
    dx, dy = cell[0] - position[0], cell[1] - position[1]
    length = math.hypot(dx, dy)
    if length == 0:
        return 1.0
    fx, fy = FORWARD[orientation]
    return (dx * fx + dy * fy) / length


def target_features(position, orientation, cells, max_distance, view=None):
    """
    The nearest of cells as [distance / max_distance, forward / distance, right / distance]: [1, 0, 0] when there is none (only cells in
    view count, given view), [0, 0, 0] at it
    """
    if view is not None:
        cells = [cell for cell in cells if in_view(position, orientation, cell, view)]
    found = nearest(position, cells)
    if found is None:
        return [1.0, 0.0, 0.0]
    distance, cell = found
    if distance == 0:
        return [0.0, 0.0, 0.0]
    forward, right = egocentric((cell[0] - position[0], cell[1] - position[1]), orientation)
    return [distance / max_distance, forward / distance, right / distance]
