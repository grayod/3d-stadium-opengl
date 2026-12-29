"""The scene, listed in the order it is built.

Read this file top to bottom to trace what exists and why. The order follows
the geography west to east — sea, island, bridge, waterfront, land — and then
builds the stadium from the ground up.
"""

from render.batch import merge_static
from scene.furniture import (build_flagpoles, build_lamp_columns,
                             build_lamp_heads)
from scene.ground import (build_land_apron, build_pitch,
                          build_pitch_markings, build_pitch_runoff)
from scene.island import (build_bridge_deck, build_bridge_piers,
                          build_bridge_railings, build_deck_fence,
                          build_island_deck)
from scene.loadcars import load_cars
from scene.parking import build_parking_spaces, build_parking_streetlights
from scene.promenade import (build_esplanade, build_kerb, build_seawall,
                             build_waterfront_railing)
from scene.sea import build_sea, build_sea_floor
from scene.shell import (build_gate_canopy, build_gate_frame,
                         build_glass_shell, build_shell_mullions)
from scene.tunnel import build_tunnel_floor, build_tunnel_lining
from scene.stadium import (build_advertising_boards, build_floodlights,
                           build_goals, build_ground_emblems, build_roof,
                           build_seats, build_stand_bowl)
from scene.vegetation import build_sakura_trees
from scene.world_base import build_world_base


def build_world():
    """Return every object in the scene, in build order."""
    objects = [
        *build_world_base(),           # 0  finite block; nothing below it
        *build_sea_floor(),            # 1  generated sea floor / bathymetry
        *build_sea(),                 # 1  water west of the shore
        *build_island_deck(),         # 2  the pier the stadium stands on
        *build_deck_fence(),          # 3  railing around the pier edge
        *build_bridge_deck(),         # 4  slab spanning to the island
        *build_bridge_piers(),        # 5  legs under the bridge
        *build_bridge_railings(),     # 6  railings down both sides
        *build_seawall(),             # 7  the wall holding the land up
        *build_esplanade(),           # 8  paved waterfront
        *build_waterfront_railing(),  # 9  railing along the water
        *build_kerb(),                # 10 edge between paving and asphalt
        *build_land_apron(),          # 11 asphalt stretching inland
        *build_parking_spaces(),      # 11b paved parking lot on the land
        *build_parking_streetlights(),# 11c connector-road streetlights
        # *load_cars(),              # 11d every prepared car in parking; commented out
        *build_pitch_runoff(),        # 12 grass around the touchlines
        *build_pitch(),               # 13 the playing surface
        *build_pitch_markings(),      # 14 painted lines
        *build_goals(),               # 15 frames and nets
        *build_advertising_boards(),  # 16 hoardings around the pitch
        *build_stand_bowl(),          # 17 concrete terraces, four stands
        *build_ground_emblems(),      # 17b Manchester United crests on the hoardings
        *build_seats(),               # 18 continuous oval; red one side, black other
        *build_tunnel_floor(),        # 18b tunnel floor on the east stand
        *build_tunnel_lining(),       # 18c tunnel lining, not floating
        *build_glass_shell(),         # 19 the twisted glass envelope
        *build_shell_mullions(),      # 20 steel mullions and transoms
        *build_gate_frame(),          # 21 portal around the entrance
        *build_gate_canopy(),         # 22 canopy over the gate
        *build_roof(),                # 23 ring roof and its columns
        *build_floodlights(),         # 24 four masts with lamp banks
        *build_lamp_columns(),        # 25 steel poles on the walkways
        *build_lamp_heads(),          # 26 the lamps on top of them
        *build_flagpoles(),           # 27 flags at the bridge landing
        *build_sakura_trees(),        # 28 cherry trees on the pier and waterfront
    ]
    # Bake the many small static pieces into a few big meshes. Same picture,
    # far fewer draw calls and uniform uploads on every frame.
    return merge_static(objects)
