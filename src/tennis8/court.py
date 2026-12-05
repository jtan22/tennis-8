"""Tennis court geometry in metres.

World frame (right-handed): origin at the centre of the net on the ground, x across
the court (positive = right as seen from the near baseline), y along the court
(positive = towards the far baseline, away from the main broadcast camera), z up.
"""

import numpy as np

DOUBLES_HALF_WIDTH = 10.97 / 2
SINGLES_HALF_WIDTH = 8.23 / 2
HALF_LENGTH = 23.77 / 2
SERVICE_LINE_Y = 6.40
NET_POST_X = DOUBLES_HALF_WIDTH + 0.914
NET_POST_HEIGHT = 1.07
NET_CENTRE_HEIGHT = 0.914

# Keypoint order of the pretrained court model. "far" = top of a broadcast frame.
KEYPOINTS = np.array(
    [
        (-DOUBLES_HALF_WIDTH, HALF_LENGTH),  # 0 far baseline, left doubles corner
        (DOUBLES_HALF_WIDTH, HALF_LENGTH),  # 1 far baseline, right doubles corner
        (-DOUBLES_HALF_WIDTH, -HALF_LENGTH),  # 2 near baseline, left doubles corner
        (DOUBLES_HALF_WIDTH, -HALF_LENGTH),  # 3 near baseline, right doubles corner
        (-SINGLES_HALF_WIDTH, HALF_LENGTH),  # 4 left singles line, far end
        (-SINGLES_HALF_WIDTH, -HALF_LENGTH),  # 5 left singles line, near end
        (SINGLES_HALF_WIDTH, HALF_LENGTH),  # 6 right singles line, far end
        (SINGLES_HALF_WIDTH, -HALF_LENGTH),  # 7 right singles line, near end
        (-SINGLES_HALF_WIDTH, SERVICE_LINE_Y),  # 8 far service line x left singles
        (SINGLES_HALF_WIDTH, SERVICE_LINE_Y),  # 9 far service line x right singles
        (-SINGLES_HALF_WIDTH, -SERVICE_LINE_Y),  # 10 near service line x left singles
        (SINGLES_HALF_WIDTH, -SERVICE_LINE_Y),  # 11 near service line x right singles
        (0.0, SERVICE_LINE_Y),  # 12 far centre T
        (0.0, -SERVICE_LINE_Y),  # 13 near centre T
    ]
)
KEYPOINTS_3D = np.column_stack([KEYPOINTS, np.zeros(len(KEYPOINTS))])

_W, _S, _L, _SL = DOUBLES_HALF_WIDTH, SINGLES_HALF_WIDTH, HALF_LENGTH, SERVICE_LINE_Y
# Painted lines as pairs of ground points (x, y).
LINES: list[tuple[tuple[float, float], tuple[float, float]]] = [
    ((-_W, _L), (_W, _L)),  # far baseline
    ((-_W, -_L), (_W, -_L)),  # near baseline
    ((-_W, -_L), (-_W, _L)),  # left doubles sideline
    ((_W, -_L), (_W, _L)),  # right doubles sideline
    ((-_S, -_L), (-_S, _L)),  # left singles sideline
    ((_S, -_L), (_S, _L)),  # right singles sideline
    ((-_S, _SL), (_S, _SL)),  # far service line
    ((-_S, -_SL), (_S, -_SL)),  # near service line
    ((0.0, -_SL), (0.0, _SL)),  # centre service line
    ((0.0, _L), (0.0, _L - 0.1)),  # far centre mark
    ((0.0, -_L), (0.0, -_L + 0.1)),  # near centre mark
]

# Net as 3D polyline: post bottom -> post top -> centre (sagged) -> post top -> post bottom.
NET_3D = np.array(
    [
        (-NET_POST_X, 0.0, 0.0),
        (-NET_POST_X, 0.0, NET_POST_HEIGHT),
        (0.0, 0.0, NET_CENTRE_HEIGHT),
        (NET_POST_X, 0.0, NET_POST_HEIGHT),
        (NET_POST_X, 0.0, 0.0),
    ]
)
