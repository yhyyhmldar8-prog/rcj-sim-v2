"""Shared tactical utilities for both team robots (stdlib only).

COORDINATE CONVENTION
- All field points are in the TEAM FRAME returned by rcj.get_position():
  +X = attack direction (opponent goal at +FIELD_HALF_X), -X = own goal,
  Y = lateral. The RCJRobot wrapper already mirrors blue coordinates, so
  NOTHING here depends on team color or world orientation.
- Angles: radians; 0 = +X (attack); atan2-style (CCW positive); wrap with normalize().
- Relative ball vectors from rcj.get_ball_position() are [left, forward]
  in the robot frame (forward = along heading, left = 90 deg CCW).

STATE
- One dict per robot created by new_state(); pass it to every call each tick.
  Robots are separate processes; state is never shared between them.

ERRORS
- No function raises on missing/invalid data. Invalid inputs yield None /
  neutral values / no-op motors. Callers must handle None returns.

PERFORMANCE
- O(1) arithmetic per call, fixed-size history buffers, no allocations
  beyond small tuples/lists.
"""

import math

# ------------------------------------------------------------------ constants
DT = 0.032                 # control period (s) == CONTROL_STEP_MS
FIELD_HALF_X = 1.22        # goal lines at |x| = FIELD_HALF_X (world.wbt walls)
FIELD_HALF_Y = 0.91        # side walls at |y| = FIELD_HALF_Y
GOAL_HALF_WIDTH = 0.30     # goal mouth half-width (world.wbt posts)
ROBOT_RADIUS = 0.09
BALL_RADIUS = 0.042
BALL_RANGE = 0.8           # ball reported only within this distance
KICKER_DIST = 0.085        # nominal forward dist of ball while in kicker
STUCK_TIMEOUT = 1.6        # s stationary while commanded to move => stuck
HISTORY_LEN = 6            # ball sightings kept (~0.19 s)
MAX_BALL_SPEED = 2.5       # clamp for ball velocity extrapolation (m/s)


def _finite(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def valid_xy(p):
    """True if p supports p[0], p[1] as finite numbers."""
    try:
        return p is not None and _finite(p[0]) and _finite(p[1])
    except (TypeError, IndexError, KeyError):
        return False


# ------------------------------------------------------------------ geometry
def clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def dist(a, b):
    """Euclidean distance between two (x, y)-like pairs."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def normalize(angle):
    """Wrap angle into (-pi, pi]."""
    a = math.fmod(angle + math.pi, 2.0 * math.pi)
    if a <= 0.0:
        a += 2.0 * math.pi
    return a - math.pi


def angle_to(from_xy, to_xy):
    """Team-frame direction (rad) pointing from one field point to another."""
    return math.atan2(to_xy[1] - from_xy[1], to_xy[0] - from_xy[0])


def rel_to_abs(rel, pos, heading):
    """Relative [left, forward] -> absolute team-frame point seen from pos."""
    c = math.cos(heading)
    s = math.sin(heading)
    return (pos[0] + rel[1] * c - rel[0] * s,
            pos[1] + rel[1] * s + rel[0] * c)


def abs_to_rel(field_xy, pos, heading):
    """Absolute team-frame point -> relative [left, forward] from pos."""
    dx = field_xy[0] - pos[0]
    dy = field_xy[1] - pos[1]
    c = math.cos(heading)
    s = math.sin(heading)
    return (dy * c - dx * s, dx * c + dy * s)


# ------------------------------------------------------------------ field awareness
# Team frame guarantees attack = +X for BOTH teams; these helpers exist so
# role code reads intent clearly and stays correct even if frames change.
OWN_GOAL = (-FIELD_HALF_X, 0.0)   # team frame
OPP_GOAL = (FIELD_HALF_X, 0.0)    # team frame


def clamp_inside_field(x, y, margin=0.13):
    """Project a team-frame point inside the field keeping `margin` from walls."""
    mx = FIELD_HALF_X - margin
    my = FIELD_HALF_Y - margin
    return (clamp(x, -mx, mx), clamp(y, -my, my))


# ------------------------------------------------------------------ state
def new_state():
    """Per-robot scratch state; create once at controller start."""
    return {
        "ball": None,          # last known ball field position (tuple) or None
        "ball_age": 999.0,     # seconds since ball was last visible
        "hist": [],            # [(t, x, y)] recent sightings, capped HISTORY_LEN
        "t": 0.0,              # accumulated time (s)
        "prev_pos": None,      # previous robot field position
        "vel": (0.0, 0.0),     # low-passed robot velocity estimate (team frame)
        "still": 0.0,          # s spent ~stationary while commanded to move
        "recover": 0,          # ticks remaining of recovery maneuver
        "kick_wait": 0,        # ticks spent aligning before kicking (aim guard)
    }


def track_ball(st, pos, heading, rel_ball):
    """Update ball memory + robot velocity. Call FIRST in every loop tick.

    pos:      rcj.get_position() result (team frame) or garbage-safe input
    heading:  rcj.get_heading() result (rad)
    rel_ball: rcj.get_ball_position() result ([left, forward]) or None
    Returns predicted current ball field position (tuple) or None.
    """
    st["t"] += DT
    if valid_xy(pos):
        if valid_xy(st["prev_pos"]):
            vx = (pos[0] - st["prev_pos"][0]) / DT
            vy = (pos[1] - st["prev_pos"][1]) / DT
            st["vel"] = (0.5 * st["vel"][0] + 0.5 * vx,
                         0.5 * st["vel"][1] + 0.5 * vy)
        st["prev_pos"] = (pos[0], pos[1])
    if rel_ball is not None and valid_xy(pos) and _finite(heading) \
            and valid_xy(rel_ball):
        bx, by = rel_to_abs(rel_ball, pos, heading)
        if _finite(bx) and _finite(by):
            st["ball"] = (bx, by)
            st["ball_age"] = 0.0
            h = st["hist"]
            h.append((st["t"], bx, by))
            if len(h) > HISTORY_LEN:
                del h[:len(h) - HISTORY_LEN]
    else:
        st["ball_age"] += DT
    return predict_ball(st)


def predict_ball(st, lookahead=0.0):
    """Ball estimate now (+ optional lookahead s) from sighting history.

    Fits velocity over up to HISTORY_LEN samples; clamps speed to
    MAX_BALL_SPEED; degrades to raw last sighting when history is thin/stale.
    Returns (x, y) or None.
    """
    b = st["ball"]
    if b is None:
        return None
    age = st["ball_age"]
    if age > 1.5:
        return b
    h = st["hist"]
    if len(h) >= 3:
        t0, x0, y0 = h[0]
        t1, x1, y1 = h[-1]
        dt = t1 - t0
        if dt > 1e-6:
            vx = (x1 - x0) / dt
            vy = (y1 - y0) / dt
            sp = math.hypot(vx, vy)
            if sp > MAX_BALL_SPEED:
                k = MAX_BALL_SPEED / sp
                vx *= k
                vy *= k
            d = age + lookahead
            return (b[0] + vx * d, b[1] + vy * d)
    return b


# ------------------------------------------------------------------ movement
def drive(st, rcj, vx, vy, w=0.0):
    """Holonomic drive command in TEAM frame (vx=+attack, vy=+left, w=turn).

    w>0 rotates clockwise-on-view-from-top in raw frame; symmetric ±20 scale.
    Translations normalized; deadband stops all wheels. Updates stuck timer.
    Wheel mapping reproduces the stub's empirically verified patterns
    (motor() negates odd indices): forward=(+,-,-,+), left=(-,+,+,-),
    spin w>0 = all equal; translation + turn superpose linearly.
    """
    mag = math.hypot(vx, vy)
    if mag > 1.0:
        vx /= mag
        vy /= mag
    if mag < 0.06 and abs(w) < 0.06:
        rcj.motor(0, 0, 0, 0)
        st["still"] = 0.0
        return
    a = vx - vy   # diagonal component -> wheels 1,4
    b = vx + vy   # anti-diagonal component -> wheels 2,3 (pre-negation arg)
    v1 = a + w
    v2 = b + w
    v3 = -a + w
    v4 = -b + w
    k = 20.0
    rcj.motor(int(k * clamp(v1, -1, 1)), int(k * clamp(v2, -1, 1)),
              int(k * clamp(v3, -1, 1)), int(k * clamp(v4, -1, 1)))
    sp = math.hypot(*st["vel"])
    if sp < 0.05:
        st["still"] += DT
    else:
        st["still"] = 0.0


def is_stuck(st):
    return st["still"] > STUCK_TIMEOUT


def recover(st):
    """Mark a short recovery window (drive() then backs off ~5 ticks)."""
    st["still"] = 0.0
    st["recover"] = 5


def go_to(st, rcj, pos, heading, tx, ty, slow_radius=0.10, wall_margin=0.13,
          avoid_ball=True):
    """Drive toward team-frame target (tx, ty) with wall clamp + ball detour.

    Returns True when arrived (within slow_radius; robot is stopped).
    If the tracked ball lies on the path ahead within clearance, the steering
    direction is rotated to skirt around it (used by roles that must NOT
    bump the ball while repositioning).
    """
    if not valid_xy(pos) or not _finite(heading):
        rcj.motor(0, 0, 0, 0)
        return False
    if st.get("recover", 0) > 0:
        st["recover"] -= 1
        drive(st, rcj, -0.7, 0.4 if int(st["t"] * 10) % 2 else -0.4, 0.3)
        return False
    tx, ty = clamp_inside_field(tx, ty, wall_margin)
    dx = tx - pos[0]
    dy = ty - pos[1]
    d = math.hypot(dx, dy)
    if d < slow_radius:
        drive(st, rcj, 0.0, 0.0, 0.0)
        return True
    ux, uy = dx / d, dy / d
    if avoid_ball:
        b = st["ball"]
        if b is not None and st["ball_age"] < 0.3 and d > 0.2:
            bx = b[0] - pos[0]
            by = b[1] - pos[1]
            along = bx * ux + by * uy
            if 0.02 < along < d:
                perp = bx * -uy + by * ux
                r = ROBOT_RADIUS + BALL_RADIUS + 0.04
                if abs(perp) < r:
                    side = 1.0 if perp >= 0.0 else -1.0
                    # detour point: at the ball's longitudinal position,
                    # offset perpendicular by clearance on the far side
                    nx = bx + (-uy) * side * r
                    ny = by + ux * side * r
                    nm = math.hypot(nx, ny)
                    if nm > 1e-6:
                        ux, uy = nx / nm, ny / nm
    speed = clamp(d / 0.4, 0.35, 1.0)
    w = face_point(st, pos, heading, tx, ty)
    drive(st, rcj, ux * speed, uy * speed, w)
    return False


def face_point(st, pos, heading, tx, ty, turn_gain=4.0, turn_dead=0.10):
    """Turn rate in [-1, 1] to face field point (tx, ty) from pos/heading."""
    if not valid_xy(pos) or not _finite(heading):
        return 0.0
    err = normalize(angle_to(pos, (tx, ty)) - heading)
    if abs(err) < turn_dead:
        return 0.0
    return clamp(turn_gain * err, -1.0, 1.0)


def approach_offset(ball, heading, behind=0.09, side=0.0):
    """Stand-off point behind the ball for striking: approach from the side
    opposite the attack line. ball=(x,y) team frame; heading ignored (kept
    for signature stability). Returns (x, y) slightly behind own goal side.
    """
    return (ball[0] - behind, ball[1] + side)


# ------------------------------------------------------------------ tactics
def shot_quality(st, pos, aim=None):
    """Rate a shot from ball onto opponent goal mouth.

    Returns (ok, angle, quality):
      ok       - True if a clear, well-aligned shot exists
      angle    - team-frame aim angle (rad) at the goal-center chord chosen
      quality  - 0..1 heuristic score
    Uses ball memory; requires the ball near the robot to be actionable.
    """
    b = st["ball"]
    if b is None or not valid_xy(pos):
        return (False, 0.0, 0.0)
    gx = OPP_GOAL[0]
    spread = GOAL_HALF_WIDTH - 0.05
    ty = clamp(b[1] * 0.5, -spread, spread) if aim is None else aim
    target = (gx, ty)
    d_bg = dist(b, target)
    if d_bg < 1e-6:
        return (False, 0.0, 0.0)
    ang = angle_to(b, target)
    d_pb = dist(pos, b)
    facing_err = abs(normalize(ang - angle_to(pos, b))) if d_pb > 0.05 else 0.0
    range_score = clamp(1.0 - abs(d_pb - 0.15) / 0.6, 0.0, 1.0)
    aim_score = clamp(1.0 - facing_err / 1.2, 0.0, 1.0)
    block_penalty = 0.5 if st["ball_age"] > 0.3 else 1.0  # stale data risk
    q = range_score * aim_score * block_penalty
    return (q > 0.35, ang, q)


def defense_position(st, pos, block_line_x=-0.55, depth=-1.05):
    """Goal-side defensive point: project ball toward own goal area.

    Keeps the robot between the ball and own goal at x≈depth unless the ball
    is deeper than block_line_x, in which case hug closer to the goal line.
    Returns (x, y) clamped inside field.
    """
    b = st["ball"]
    if b is None:
        return clamp_inside_field(depth, 0.0)
    x = max(depth, min(block_line_x, b[0] - 0.18))
    y = clamp(b[1] * 0.6, -GOAL_HALF_WIDTH - 0.1, GOAL_HALF_WIDTH + 0.1)
    return clamp_inside_field(x, y)


def support_position(st, pos, lane_y=0.35, forward_bias=0.25):
    """Light support/second-attacker spot relative to the ball: same half,
    offset laterally, slightly goal-side of the ball. Clamped to field.
    """
    b = st["ball"]
    if b is None:
        return clamp_inside_field(pos[0] if valid_xy(pos) else 0.0, lane_y)
    x = clamp(b[0] + forward_bias, -FIELD_HALF_X + 0.2, FIELD_HALF_X - 0.25)
    y = clamp(b[1] + lane_y, -FIELD_HALF_Y + 0.15, FIELD_HALF_Y - 0.15)
    return (x, y)


def kick_ready(rcj, st, rel_ball, pos, heading, target, tol=0.30, max_wait=10):
    """Aim-gated kick decision protecting the one-shot latch.

    True only when the ball is in the kicker AND the robot is aimed at
    `target` within tol rad — OR alignment has been held pending for
    max_wait ticks (desperation fallback so we never freeze holding the ball).
    Side effect: updates st["kick_wait"]; call every tick while ball touched.
    """
    if not rcj.is_ball_touched():
        st["kick_wait"] = 0
        return False
    if rel_ball is None or not valid_xy(pos) or not valid_xy(target):
        st["kick_wait"] += 1
        return st["kick_wait"] >= max_wait
    want = angle_to(pos, target)
    err = abs(normalize(want - heading))
    if err < tol:
        st["kick_wait"] = 0
        return True
    st["kick_wait"] += 1
    return st["kick_wait"] >= max_wait
