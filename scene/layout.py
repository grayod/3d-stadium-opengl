"""Single source of truth for world dimensions, in metres.

The site runs west to east:

    sea  |  stadium island  |  footbridge  |  esplanade  |  land

The stadium stands on its own pier in the water, wrapped in a twisted glass
shell, and is reached by a footbridge from the waterfront.
"""

# ---------------------------------------------------------------- water
SEA_LEVEL = -1.8
SHORE_X = 165.0                # land begins here; water lies to the west
WATERFRONT_LENGTH = 3000.0     # how far the sea wall runs along Z

# ---------------------------------------------------------------- heights
# A few centimetres of separation keep coplanar surfaces from z-fighting.
Y_LAND = -0.30                 # asphalt yard inland
Y_DECK = -0.16                 # island paving and waterfront paving
Y_RUNOFF = -0.06
Y_PITCH = -0.02
Y_MARKING = 0.02

# ---------------------------------------------------------------- pitch
# The long axis runs along Z, so the goals sit at +/-Z and the four stands are
# the side stands on +/-X and the end stands on +/-Z.
PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
PITCH_HALF_LENGTH = PITCH_LENGTH * 0.5
PITCH_HALF_WIDTH = PITCH_WIDTH * 0.5
RUNOFF_MARGIN = 3.0

LINE_WIDTH = 0.12
PENALTY_DEPTH = 16.5
PENALTY_HALF_WIDTH = 20.16
GOAL_AREA_DEPTH = 5.5
GOAL_AREA_HALF_WIDTH = 9.16
PENALTY_SPOT_DISTANCE = 11.0
PENALTY_ARC_RADIUS = 9.15       # the "D" outside the box
CENTRE_CIRCLE_RADIUS = 9.15

# ---------------------------------------------------------------- the bowl
STAND_ROWS = 29
ROW_DEPTH = 0.85
ROW_RISE = 0.48
FRONT_BARRIER = 2.0

STAND_FRONT_X = PITCH_HALF_WIDTH + RUNOFF_MARGIN + 0.5         # 37.5, sides
STAND_FRONT_Z = PITCH_HALF_LENGTH + RUNOFF_MARGIN + 0.5        # 56.0, ends
STAND_BACK_DIST = STAND_ROWS * ROW_DEPTH                       # 24.65
STAND_BACK_X = STAND_FRONT_X + STAND_BACK_DIST                 # 62.15
STAND_BACK_Z = STAND_FRONT_Z + STAND_BACK_DIST                 # 80.65
STAND_BASE_Y = Y_DECK

SEAT_PITCH = 0.60
SEAT_WIDTH = 0.46              # footprint of one chair, for the tunnel cut

# ---------------------------------------------------------------- island
DECK_HALF_X = 106.0
DECK_HALF_Z = 122.0
DECK_ROUNDNESS = 6.0           # superellipse exponent: big = square
DECK_SEGMENTS = 360
DECK_WALL_BOTTOM = -6.0        # the pier wall disappears under the sea
DECK_EDGE_INSET = 0.8          # railing sits this far inside the paving edge

# ---------------------------------------------------------------- railings
RAIL_HEIGHT = 1.10
RAIL_POST_SPACING = 2.40
RAIL_POST = 0.09
RAIL_HANDRAIL = 0.16

# ---------------------------------------------------------------- glass shell
# A frustum: wide at the deck, narrower at the top, twisted as it rises, with
# a rounded lip instead of a cut edge.
SHELL_BASE_HALF_X = 88.0
SHELL_BASE_HALF_Z = 104.0
SHELL_TOP_HALF_X = 76.0
SHELL_TOP_HALF_Z = 90.0
SHELL_HEIGHT = 30.0
SHELL_TWIST_DEGREES = 6.0
SHELL_ROUNDNESS = 3.2
SHELL_SEGMENTS = 384

# Straight part of the wall, bottom to the start of the rounded lip.
SHELL_STRAIGHT_LEVELS = (0.0, 4.0, 8.0, 12.0, 16.0, 19.0, 21.5, 23.5,
                         25.5, 27.0, 28.4)
SHELL_RIM_HEIGHT = 1.6
SHELL_RIM_INSET = 1.5
SHELL_RIM_STEPS = 4

MULLION_SPACING = 4.0          # metres along the perimeter
MULLION_WIDTH = 0.22
MULLION_DEPTH = 0.26
TRANSOM_HEIGHT = 0.20
TRANSOM_DEPTH = 0.14
PLINTH_HEIGHT = 1.00
PLINTH_DEPTH = 0.18

GATE_HALF_WIDTH = 9.0
GATE_HEIGHT = 8.0
GATE_POST = 0.55
GATE_POST_DEPTH = 0.45
GATE_LINTEL = 0.45

CANOPY_DEPTH = 7.0
CANOPY_HEIGHT = 9.6
CANOPY_THICKNESS = 0.45

# ---------------------------------------------------------------- roof
ROOF_INNER_HALF_X = 35.0
ROOF_INNER_HALF_Z = 53.5
ROOF_INNER_Y = 19.5
ROOF_OUTER_Y = 23.5
ROOF_THICKNESS = 0.6
ROOF_INSET = 0.25              # roof edge stops this far inside the glass

# ---------------------------------------------------------------- bridge
BRIDGE_HALF_WIDTH = 14.0
BRIDGE_LENGTH = SHORE_X - DECK_HALF_X        # 43 m
BRIDGE_THICKNESS = 1.20
BRIDGE_PIER_COUNT = 3
BRIDGE_PIER_TOP = Y_DECK - BRIDGE_THICKNESS

# ---------------------------------------------------------------- waterfront
ESPLANADE_DEPTH = 20.0
ESPLANADE_LENGTH = 340.0

KERB_HEIGHT = 0.14
KERB_WIDTH = 0.30

LAMP_HEIGHT = 4.6
LAMP_SPACING = 10.0
FLAGPOLE_HEIGHT = 11.0

# ---------------------------------------------------------------- floodlights
# Four masts on the north and south aprons, clear of the bridge approach. Each
# one faces the centre of the pitch.
FLOODLIGHT_X = 40.0
FLOODLIGHT_Z = 112.0
FLOODLIGHT_HEIGHT = 40.0

# ---------------------------------------------------------------- goals, boards
GOAL_WIDTH = 7.32
GOAL_HEIGHT = 2.44
GOAL_DEPTH = 2.0
GOAL_POST = 0.12
NET_SPACING = 0.32
NET_THICKNESS = 0.025

BOARD_HEIGHT = 1.10
BOARD_THICKNESS = 0.18

# ---------------------------------------------------------------- land
APRON_MIN_X = SHORE_X
APRON_MAX_X = 3000.0
APRON_MIN_Z = -1500.0
APRON_MAX_Z = 1500.0

# ---------------------------------------------------------------- parking
# A paved lot on the inland apron, east of the esplanade kerb. Two straight
# rows share a central aisle; dimensions are metres. Parking raises 1 cm
# above the asphalt to avoid z-fighting while staying flush enough to walk.
PARKING_SPACE_LENGTH = 6.0       # bay length, along Z
PARKING_SPACE_WIDTH = 3.0        # bay width, along X
PARKING_AISLE_WIDTH = 8.0        # central drive aisle, along Z between rows
PARKING_BAYS = 24                # bays per row; 48 total, all cars fit
PARKING_BORDER = 2.0             # outer edge / lane margin
PARKING_LINE_WIDTH = 0.12
PARKING_RAISE = 0.01
PARKING_KERB_HEIGHT = 0.12
PARKING_KERB_WIDTH = 0.16
PARKING_BUMPER_HEIGHT = 0.10
PARKING_BUMPER_DEPTH = 0.16
PARKING_LAMP_SPACING = 24.0      # streetlights along the lot edges
PARKING_MARGIN = 45.0            # moved inland east of the esplanade
PARKING_Z_OFFSET = 160.0         # moved off the halfway line, south-east land

PARKING_WIDTH = (2.0 * PARKING_SPACE_WIDTH + PARKING_AISLE_WIDTH
                 + 2.0 * PARKING_BORDER)
PARKING_DEPTH = (PARKING_BAYS * PARKING_SPACE_LENGTH
                 + 2.0 * PARKING_BORDER)
PARKING_X0 = SHORE_X + ESPLANADE_DEPTH + KERB_WIDTH + PARKING_MARGIN
PARKING_X1 = PARKING_X0 + PARKING_WIDTH
PARKING_Z0 = PARKING_Z_OFFSET - PARKING_DEPTH * 0.5
PARKING_Z1 = PARKING_Z0 + PARKING_DEPTH

# ---------------------------------------------------------------- tunnel
# The corridor breaches a side stand and runs inward, so it faces the bridge
# on +X. It sits on the halfway line, not behind a goal.
TUNNEL_SIDE = "east"
TUNNEL_CENTER = 0.0            # along the stand, at the halfway line
TUNNEL_HALF_WIDTH = 4.0        # half width across the corridor
TUNNEL_FLOOR_Y = Y_PITCH       # floor of the tunnel

# Clear height: whole terrace rows, stopping one centimetre under the tread
# above, so the cut removes risers cleanly and never eats the row it becomes.
TUNNEL_CLEAR_ROWS = 4
TUNNEL_HEIGHT = (Y_DECK + FRONT_BARRIER + TUNNEL_CLEAR_ROWS * ROW_RISE
                 - TUNNEL_FLOOR_Y) - 0.01

# ---------------------------------------------------------------- texture scale
TILE_GRASS = 8.75
TILE_PAVING = 5.0
TILE_CONCRETE = 4.0
TILE_ASPHALT = 10.0
