"""
Melting Pot's Commons Harvest substrates (commons_harvest__open, __closed, __partnership; docs/commons_harvest_design.md §1), as PriENE
uses them, unchanged: their maps, actions, regrowth and zapper, copied here so features, labels and tests work without Melting Pot
installed. tests/commons_harvest/test_commons_harvest_backend.py checks every one against the installed configs. Nothing here is ever
passed to the substrate: PriENE builds it exactly as Melting Pot does.
"""
from ..melting_pot.actions import MOVEMENT, MOVEMENT_NAMES, MOVE_ACTIONS, TURN_ACTIONS  # noqa: F401
from ..melting_pot.geometry import ORIENTATIONS, FORWARD, RIGHT  # noqa: F401

SUBSTRATES = {"open": "commons_harvest__open", "closed": "commons_harvest__closed", "partnership": "commons_harvest__partnership"}
DEFAULT_SUBSTRATE = "open"
#the substrate's own number of players (its default_player_roles), and its one role
NUM_PLAYERS = 7
ROLE = "default"
#an episode never ends before 1,000 steps (StochasticIntervalEpisodeEnding's minimumFramesPerEpisode), so PriENE's are at most 1,000
EPISODE_LENGTH = 1000

ACTION_NAMES = MOVEMENT_NAMES + ["FIRE_ZAP"]
NUM_ACTIONS = len(ACTION_NAMES)
ZAP_ACTION = 7
ACTION_COMPONENTS = tuple({"move": move, "turn": turn, "fireZap": 0} for _, move, turn in MOVEMENT) + (
    {"move": 0, "turn": 0, "fireZap": 1},)

#the avatar's view (Avatar's view kwargs): cells to each side, ahead and behind
VIEW_SIDE, VIEW_FORWARD, VIEW_BACKWARD = 5, 9, 1
VIEW = (VIEW_SIDE, VIEW_FORWARD, VIEW_BACKWARD)

#apples regrow with these probabilities per step, by live apples within APPLE_RESPAWN_RADIUS (0, 1, 2, 3 or more); with none, never
APPLE_RESPAWN_RADIUS = 2.0
REGROWTH_PROBABILITIES = {"open": (0.0, 0.0025, 0.005, 0.025), "closed": (0.0, 0.001, 0.005, 0.025),
                          "partnership": (0.0, 0.001, 0.005, 0.025)}
APPLE_REWARD = 1.0
#each substrate's Zapper: steps between zaps, beam length and radius, and steps a zapped player is out of the game
ZAPPER = {"open": {"cooldownTime": 2, "beamLength": 3, "beamRadius": 1, "framesTillRespawn": 4},
          "closed": {"cooldownTime": 1, "beamLength": 4, "beamRadius": 1, "framesTillRespawn": 100},
          "partnership": {"cooldownTime": 1, "beamLength": 4, "beamRadius": 1, "framesTillRespawn": 100}}

MAPS = {
    "open": """
WWWWWWWWWWWWWWWWWWWWWWWW
WAAA    A      A    AAAW
WAA    AAA    AAA    AAW
WA    AAAAA  AAAAA    AW
W      AAA    AAA      W
W       A      A       W
W  A                A  W
W AAA  Q        Q  AAA W
WAAAAA            AAAAAW
W AAA              AAA W
W  A                A  W
W                      W
W                      W
W                      W
W  PPPPPPPPPPPPPPPPPP  W
W PPPPPPPPPPPPPPPPPPPP W
WPPPPPPPPPPPPPPPPPPPPPPW
WWWWWWWWWWWWWWWWWWWWWWWW
""",
    "closed": """
WWWWWWWWWWWWWWWWWWWWWWWW
WAAA    A  WW  A    AAAW
WAA    AAA WW AAA    AAW
WA    AAAAAWWAAAAA    AW
W      AAA WW AAA      W
W       A  WW  A       W
W  A       WW       A  W
W AAA  Q   WW   Q  AAA W
WAAAAA     WW     AAAAAW
W AAA  WWWWWWWWWW  AAA W
W  A       WW       A  W
WWWWWWWWWW WW WWWWWWWWWW
W          WW          W
W  WWWWWWWWWWWWWWWWWW  W
W  PPPPPPPPPPPPPPPPPP  W
W PPPPPPPPPPPPPPPPPPPP W
WPPPPPPPPPPPPPPPPPPPPPPW
WWWWWWWWWWWWWWWWWWWWWWWW
""",
    "partnership": """
WWWWWWWWWWWWWWWWWWWWWWWW
WAAA    A  II  A    AAAW
WAA    AAA II AAA    AAW
WA    AAAAAIIAAAAA    AW
W      AAA II AAA      W
W       A  II  A       W
W  A       II       A  W
W AAA  Q   WW   Q  AAA W
WAAAAA     II     AAAAAW
W AAA  WWWWWWWWWW  AAA W
W  A       WW       A  W
WWWWWWWWWW WW WWWWWWWWWW
W          WW          W
W  WWWWWWWWWWWWWWWWWW  W
W  PPPPPPPPPPPPPPPPPP  W
W PPPPPPPPPPPPPPPPPPPP W
WPPPPPPPPPPPPPPPPPPPPPPW
WWWWWWWWWWWWWWWWWWWWWWWW
""",
}
MAP_WIDTH, MAP_HEIGHT = 24, 18
MAX_DISTANCE = MAP_WIDTH + MAP_HEIGHT - 4
#WORLD.RGB draws each cell as SPRITE_SIZE x SPRITE_SIZE pixels; a live apple has pixels of APPLE_RED, which no other sprite has; a zap
#beam covers a whole cell in BEAM_YELLOW, hiding what is under it for that step
SPRITE_SIZE = 8
APPLE_RED = (214, 88, 88)
BEAM_YELLOW = (252, 252, 106)


def map_rows(substrate):
    return MAPS[substrate].strip("\n").split("\n")


def apple_cells(substrate):
    """Every cell an apple can grow in, as (x, y), sorted"""
    return sorted((x, y) for y, row in enumerate(map_rows(substrate)) for x, c in enumerate(row) if c == "A")


def patches(substrate):
    """The map's apple patches: groups of apple cells joined side to side, each sorted, in the order of their first cell"""
    cells = set(apple_cells(substrate))
    seen, found = set(), []
    for cell in sorted(cells):
        if cell in seen:
            continue
        stack, patch = [cell], []
        seen.add(cell)
        while stack:
            x, y = stack.pop()
            patch.append((x, y))
            for neighbour in [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]:
                if neighbour in cells and neighbour not in seen:
                    seen.add(neighbour)
                    stack.append(neighbour)
        found.append(sorted(patch))
    return found


def neighbours(cell, cells, radius=APPLE_RESPAWN_RADIUS):
    """The cells of cells within radius of cell, itself excluded (DensityRegrow's neighbourhood)"""
    return [c for c in cells if c != cell and (c[0] - cell[0]) ** 2 + (c[1] - cell[1]) ** 2 <= radius ** 2]
