"""What robot.spec() returns: the robot, cameras, action format or skills, the tool and objects, and the budget.

Hidden properties (mass, friction, success thresholds) are never included.
"""
import math

import numpy as np

BUDGET = dict(wall_clock_s=14400, robot_time_s=600, rounds=60,   # wall clock includes model latency
              max_chunk_s=10.0, max_dt=0.5, timestep=0.002)
ARM_JOINTS = [f'iiwa_joint{i}' for i in range(1, 8)]
ARM_RANGE = [[-2.97, 2.97], [-2.09, 2.09], [-2.97, 2.97], [-2.09, 2.09], [-2.97, 2.97], [-2.09, 2.09], [-3.05, 3.05]]
HAND_ORDER = ['thumb_CMC_FE', 'thumb_CMC_AA', 'thumb_MCP_FE', 'thumb_MCP_AA', 'thumb_IP',
              'index_MCP_FE', 'index_MCP_AA', 'index_PIP', 'index_DIP', 'middle_MCP_FE', 'middle_MCP_AA', 'middle_PIP', 'middle_DIP',
              'ring_MCP_FE', 'ring_MCP_AA', 'ring_PIP', 'ring_DIP', 'pinky_CMC', 'pinky_MCP_FE', 'pinky_MCP_AA', 'pinky_PIP', 'pinky_DIP']
HAND_RANGE_DEG = {'thumb_CMC_FE': (-10, 110), 'thumb_CMC_AA': (-20, 20), 'thumb_MCP_FE': (-30, 80), 'thumb_MCP_AA': (-20, 20),
                  'thumb_IP': (0, 100), 'pinky_CMC': (0, 15)}
for _f in ('index', 'middle', 'ring', 'pinky'):
    HAND_RANGE_DEG.update({f'{_f}_MCP_FE': (-10, 90), f'{_f}_MCP_AA': (-20, 20), f'{_f}_PIP': (0, 100), f'{_f}_DIP': (0, 80)})
HAND_SPRINGS = {   # joint -> (stiffness N m/rad, torque cap N m): the released MJCF gains + SimToolReal's effort limits
    'thumb_CMC_FE': (6.95, 3.3), 'thumb_CMC_AA': (6.95, 3.3), 'thumb_MCP_FE': (4.76, 1.864), 'thumb_MCP_AA': (4.76, 1.864), 'thumb_IP': (0.90, 0.638),
    'pinky_CMC': (0.90, 0.5285)}
for _f in ('index', 'middle', 'ring', 'pinky'):
    HAND_SPRINGS.update({f'{_f}_MCP_FE': (4.76, 1.864), f'{_f}_MCP_AA': (4.76, 1.864), f'{_f}_PIP': (0.90, 0.638), f'{_f}_DIP': (0.90, 0.189)})
ARM_HOME = [-1.571, 1.571, 0.0, 1.376, 0.0, 1.485, 1.308]
HAND_PRESHAPE = {'thumb_CMC_FE': 0.25}
BASE = [0.0, 0.8, 0.0]
TABLE = {'top_z': 0.53, 'centre_xy': [0.0, 0.025], 'size_xy': [0.90, 0.45]}
CAMS = {'wide': {'eye': [0.46, -0.44, 0.92], 'lookat': [0.0, 0.08, 0.56], 'fovy': 44},
        'top': {'eye': [0.0, 0.05, 1.50], 'lookat': [0.0, 0.0501, 0.0], 'fovy': 38}}
IMAGE = dict(width=1200, height=800)
# observation['objects'] per task: world positions (m) of the scene's objects and the state that matters for how to act
OBJECT_KEYS = {
    'sweep': {'trash_pieces': '[x, y, z] of each piece', 'trash_can': 'opening_centre [x, y, z], opening_radius_m'},
    'hammer': {'block': 'centre [x, y, z], size [dx, dy, dz]', 'nail_head_top': '[x, y, z] of the top of the nail head'},
    'pull': {'block': 'centre [x, y, z], size [dx, dy, dz]', 'nail_head_top': '[x, y, z] of the top of the nail head',
             'nail_head_diameter_m': 'the nail head', 'nail_shank_diameter_m': 'the nail shank under the head'},
    'stir': {'bowl': 'centre_bottom [x, y, z], rim_radius_m, depth_m', 'red_pieces': '[x, y, z] of each', 'yellow_pieces': '[x, y, z] of each'},
    'wipe': {'spill': 'centre [x, y, z] and radius_m of the spill as it started'},
    'draw': {'whiteboard': 'writing_surface_centre [x, y, z], writing_surface_size_m [dx, dy]', 'marker_cap': '[x, y, z]'},
    'erase': {'whiteboard': 'writing_surface_centre [x, y, z], writing_surface_size_m [dx, dy]',
              'drawn_circle': 'centre [x, y, z], radius_m, line_width_m'},
    'pan': {'stove': 'centre, size, burner_centre [x, y, z], burner_radius_m', 'food_pieces': '[x, y, z] of each'},
    'screw': {'block': 'centre, size', 'screw_head_top': '[x, y, z]', 'screw_slot_direction': 'unit vector along the slot (world)'},
    'flip': {'griddle': 'top_centre [x, y, z], size_m [dx, dy]',
             'pancake': 'centre [x, y, z], radius_m, thickness_m, raw_side_normal (unit vector out of the pale raw side)'},
}


FRANKA_JOINTS = [f'panda_joint{i}' for i in range(1, 8)]
FRANKA_RANGE = [[-2.8973, 2.8973], [-1.7628, 1.7628], [-2.8973, 2.8973], [-3.0718, -0.0698], [-2.8973, 2.8973], [-0.0175, 3.7525],
                [-2.8973, 2.8973]]
FRANKA_HOME = [0.107, -0.203, -0.103, -2.291, -0.024, 2.089, -0.767]
FRANKA_BASE = [0.0, 0.62, 0.53]
GRIPPER_OPEN = 0.08


def camera_cv(cam):
    w, h = IMAGE['width'], IMAGE['height']
    eye = np.asarray(cam['eye'], float)
    f = np.asarray(cam['lookat'], float) - eye
    f /= np.linalg.norm(f)
    up = np.array([0, 0, 1.0]) if abs(f[2]) < 0.99 else np.array([0, 1.0, 0])
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    fx = (h / 2) / math.tan(math.radians(cam['fovy']) / 2)
    R = np.vstack([r, -u, f])
    t = -R @ eye
    rnd = lambda M: [[round(float(v), 4) for v in row] for row in M]  # noqa: E731
    return {'width': w, 'height': h, 'vertical_fov_deg': cam['fovy'], 'position': cam['eye'], 'look_at': cam['lookat'],
            'intrinsic_cv': rnd([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1]]),
            'extrinsic_cv': {'R': rnd(R), 't': [round(float(v), 4) for v in t], 'note': 'X_cam = R X_world + t'},
            'depth': {'unit': 'm', 'kind': 'z along the camera axis', 'invalid': 0.0, 'max_m': 5.0, 'noise': 'none'}}


def is_franka(sc):
    return str(sc.get('embodiment', '')).startswith('franka')


def spec(sc):
    """robot.spec() of a joint-row item (Sharpa, or Franka -> spec_franka)"""
    if is_franka(sc):
        return spec_franka(sc)
    layout = ARM_JOINTS + HAND_ORDER
    lo = [r[0] for r in ARM_RANGE] + [round(math.radians(HAND_RANGE_DEG[j][0]), 4) for j in HAND_ORDER]
    hi = [r[1] for r in ARM_RANGE] + [round(math.radians(HAND_RANGE_DEG[j][1]), 4) for j in HAND_ORDER]
    tool = sc['tool']
    return {
        'protocol': 'apro-robot/1.0',
        'simulator': sc.get('simulator', 'MuJoCo'),
        'robot': 'KUKA LBR iiwa 14 arm with a left Sharpa HA4 hand (5 fingers, 22 actuated joints)',
        'world': {'frame': 'world', 'units': 'm', 'up': '+z', 'floor': 'z = 0',
                  'robot_base': {'position': BASE, 'facing': '-y (toward the table)'}, 'table': TABLE,
                  'note': 'every pose, action and camera below is in this frame'},
        'cameras': {k: camera_cv(v) for k, v in CAMS.items()},
        'action_types': {'joint_position': {
            'dim': len(layout), 'layout': layout, 'units': 'rad',
            'limits': {'lo': lo, 'hi': hi, 'note': 'a value outside its range is clipped and counted in meta.clipped'},
            'rows': 'one row per dt; rows interpolate linearly from the current targets (interpolate="linear") or step (interpolate="hold")',
            'dt': f"a multiple of {BUDGET['timestep']} s, at most {BUDGET['max_dt']} s", 'max_chunk_s': BUDGET['max_chunk_s'],
            'control': {'arm': 'position-controlled (PD), gravity-compensated: the arm tracks the targets',
                        'hand': 'each joint is a spring toward its target, torque = stiffness x (target - angle), capped at the joint '
                                'torque limit: a finger blocked by an object squeezes with that torque',
                        'hand_springs': {j: {'stiffness_Nm_per_rad': v[0], 'torque_cap_Nm': v[1]} for j, v in HAND_SPRINGS.items()}},
            'after_chunk': 'the last row is held 0.3 s; the next chunk starts from there'}},
        'kinematics': {'palm_frame': 'the palm body (hand_C_MC); origin at the palm centre, local z out of the palm toward the fingers, '
                                     "local y along the fingers' flexion direction",
                       'robot.kinematics(fk=q)': '-> {pos, quat_wxyz} of the palm frame for 7 arm joint angles; for all 29 joint '
                                                 'angles also {fingertips: {thumb, index, middle, ring, pinky: [x, y, z]}}',
                       'robot.kinematics(ik={"pos", "quat_wxyz", "q0"})': '-> {q_arm, pos_err_mm, rot_err_deg}: damped least-squares IK from q0 '
                                                                        '(the 7 arm joints now when omitted), within the joint limits',
                       'home': {'arm': ARM_HOME, 'hand': HAND_PRESHAPE, 'note': 'the robot starts here, hand open'}},
        'proprio_layout': ['joint_pos (29, layout order)', 'joint_vel (29)', 'palm_pose (pos xyz + quat wxyz)',
                           'fingertips ({thumb, index, middle, ring, pinky: [x, y, z]} world positions of the five fingertips)',
                           f"tool_pose (pos xyz + quat wxyz of the {tool['name']}'s frame, see static.tool.frame)",
                           f"contact (palm, thumb, index, middle, ring, pinky: 1 when touching the {tool['name']})",
                           f"tool_force_N (total normal force between the hand and the {tool['name']})"],
        'static': {'tool': {'name': tool['name'], 'length_m': tool.get('length_m'), 'parts': tool['parts'],
                            'frame': {'pose': 'proprio tool_pose in every observation: the frame origin in the world and its '
                                              'orientation (quat wxyz)',
                                      'axes': f"local +x runs along the {tool['name']}'s length, from its handle end toward its "
                                              'working end (parts_m shows which part is where); local z is up as it lies at the start',
                                      **(tool.get('geometry') or {}),
                                      'note': 'extent_m and parts_m are boxes [min, max] along local x, y, z, in metres'},
                            'note': 'lies on the table at the start'},
                   'objects': sc['objects'],
                   'object_positions': {'where': 'observation["objects"] in every observe() / submit(), live, world frame, m',
                                        'keys': OBJECT_KEYS.get(sc['scene'], {})}},
        'rules': [sc['hand_rule']],
        'budget': {'wall_clock_s': BUDGET['wall_clock_s'], 'robot_time_s': BUDGET['robot_time_s'],
                   'note': ('the episode ends as soon as the task is accomplished, when you call robot.done(), when a rule is broken, '
                            'or when the robot time or wall clock runs out. If the tool falls off the table it is put back where it '
                            'started (lying on the table) and you can try again; submit() and observe() report tool_returns (how '
                            'often that happened). Observing, moving and regrasping are not limited otherwise.')
                   if sc.get('tool_returns_on_fall') else
                   ('the episode ends as soon as the task is accomplished, when you call robot.done(), when a rule is broken, '
                    'when the tool falls off the table, or when the robot time or wall clock runs out. Observing, moving and '
                    'regrasping are not limited otherwise.')},
        'api': {'robot.spec()': 'this document',
                'robot.observe(cameras=("wide",), seconds=0)': '{rgb, depth, proprio, objects, time_s}; cameras "wide" and "top"; several cameras -> '
                                                               'rgb / depth keyed by name; seconds > 0: the robot holds its targets that long '
                                                               'first, frames (2 per second) included',
                'robot.submit(rows, dt=0.02, interpolate="linear")': 'rows: array (T, 29); returns the observation + meta {executed_rows, rows, '
                                                                    'clipped, error, episode_over}',
                'robot.kinematics(fk=...) / robot.kinematics(ik=...)': 'see kinematics',
                'robot.done()': 'you are finished: the task is judged now and the episode ends'}}


def spec_franka(sc):
    """the Sharpa spec with the Panda's robot, action layout (7 arm joints + the gripper opening), kinematics (the TCP)
    and proprio"""
    s = spec({**sc, 'embodiment': 'iiwa_sharpa'})
    tool = sc['tool']
    layout = FRANKA_JOINTS + ['gripper']
    s['robot'] = 'Franka Emika Panda arm (7 joints) with its parallel-jaw gripper (two fingers, up to 8 cm apart)'
    s['world']['robot_base'] = {'position': FRANKA_BASE, 'facing': '-y (toward the table)',
                                'note': 'the arm stands on a pedestal behind the table, its base at table-top height'}
    s['action_types']['joint_position'] = {
        'dim': len(layout), 'layout': layout, 'units': 'rad for the 7 arm joints; m for gripper (the opening between the fingers)',
        'limits': {'lo': [r[0] for r in FRANKA_RANGE] + [0.0], 'hi': [r[1] for r in FRANKA_RANGE] + [GRIPPER_OPEN],
                   'note': 'a value outside its range is clipped and counted in meta.clipped'},
        'rows': 'one row per dt; rows interpolate linearly from the current targets (interpolate="linear") or step (interpolate="hold")',
        'dt': f"a multiple of {BUDGET['timestep']} s, at most {BUDGET['max_dt']} s", 'max_chunk_s': BUDGET['max_chunk_s'],
        'control': {'arm': 'position-controlled (PD), gravity-compensated: the arm tracks the targets',
                    'gripper': 'both fingers move symmetrically; each finger is a spring toward its target (2 N per mm), the '
                               'grip force capped at about 70 N per finger: fingers blocked by an object squeeze it'},
        'after_chunk': 'the last row is held 0.3 s; the next chunk starts from there'}
    s['kinematics'] = {
        'tcp_frame': 'the tool centre point between the two finger pads; local z points out of the gripper along the fingers, '
                     'local y is the direction the fingers close along (the TCP frame of robot.kinematics)',
        'robot.kinematics(fk=q)': '-> {pos, quat_wxyz} of the TCP frame for the 7 arm joint angles',
        'robot.kinematics(ik={"pos", "quat_wxyz", "q0"})': '-> {q_arm, pos_err_mm, rot_err_deg}: damped least-squares IK of the TCP '
                                                         'from q0 (the 7 arm joints now when omitted), within the joint limits',
        'home': {'arm': FRANKA_HOME, 'gripper': GRIPPER_OPEN, 'note': 'the robot starts here, gripper fully open'}}
    s['proprio_layout'] = ['joint_pos (8, layout order: 7 arm joints rad + gripper opening m)', 'joint_vel (8)',
                           'tcp_pose (pos xyz + quat wxyz of the TCP frame)',
                           f"tool_pose (pos xyz + quat wxyz of the {tool['name']}'s frame, see static.tool.frame)",
                           f"contact (hand, left_finger, right_finger: 1 when touching the {tool['name']})",
                           f"tool_force_N (total normal force between the gripper and the {tool['name']})"]
    s['api']['robot.submit(rows, dt=0.02, interpolate="linear")'] = ('rows: array (T, 8); returns the observation + meta {executed_rows, '
                                                                    'rows, clipped, error, episode_over}')
    return s


SKILL_BUDGET = dict(wall_clock_s=14400, robot_time_s=600, rounds=40)
SKILLS = {
    'robot.grasp(point, approach=[0, 0, -1], axis=None, grip="power")': (
        'Grasp the tool at `point` (world [x, y, z], m, on the tool\'s surface). The arm places the palm and the hand closes by '
        'itself. `approach`: the direction the hand moves in to reach the point (default straight down); the palm faces along '
        'it. `axis`: the line the fingers wrap around (world direction, across the approach; default the tool\'s length axis, '
        'its local +x). `grip`: "power" (the whole hand wraps around) or "pinch" (thumb against the index and middle tips, for '
        'thin parts). The hand comes in from 8 cm back along the approach. Returns {held, touching, grip_force_N, '
        'held_at_tool_frame} or {held: false, reason}; a grasp that does not get hold of the tool opens and backs off. '
        'Errors (nothing moves): the point is not on the tool, or the part is wider than 11 cm across the hand. While held, the '
        'tool moves rigidly with the hand.'),
    'robot.move(to, tool_point=None, speed=0.15)': (
        'Move the hand in a straight line, keeping its orientation, so that a point ends at `to` (world [x, y, z]). The point '
        'is `tool_point` ([x, y, z] in the TOOL frame, e.g. the middle of the hammer head; needs the tool in hand) or, when '
        'omitted, the hand\'s grasp point. `speed` m/s (at most 1.0). Contacts on the way are real: a held tool pushes, presses '
        'or strikes what it meets. Returns {holding, touching, palm_pose, tool_pose, grasp_point}. Error (nothing moves): '
        'the palm would leave the workspace.'),
    'robot.rotate(axis, degrees, about=None, speed=45)': (
        'Turn the hand (and the held tool) by `degrees` about the world direction `axis` through the world point `about` '
        '(default: the grasp point). Right-hand rule: positive degrees turn counter-clockwise when the axis points at you. '
        '`speed` deg/s. Returns like move. Error (nothing moves): the palm would leave the workspace.'),
    'robot.release()': 'Open the hand (the tool is let go and falls or rests where it is) and back the palm off 6 cm.',
    'dry_run=True (grasp, move, rotate)': 'Check without moving: {ok: true, palm_end or palm_at_grasp} or {ok: false, reason}.',
}
WORKSPACE = {'x': [-0.70, 0.70], 'y': [-0.45, 0.70], 'z': [0.45, 1.20]}     # skills.WS_LO / WS_HI (palm)


def skill_spec(sc):
    """robot.spec() of a skill item (the floating Sharpa hand)"""
    base = spec(sc)
    tool = base['static']['tool']
    return {
        'protocol': 'apro-robot-skills/1.0',
        'simulator': base['simulator'],
        'robot': 'a left Sharpa HA4 hand (5 fingers, 22 joints), free-floating: no arm, the hand goes to any pose in its '
                 'workspace; driven by skills, it places itself and closes by itself',
        'world': {k: v for k, v in base['world'].items() if k != 'robot_base'},
        'workspace': {'palm_m': WORKSPACE, 'home': 'the palm starts 20 cm above the table, facing down, fingers toward -y'},
        'cameras': base['cameras'],
        'skills': SKILLS,
        'frames': {
            'world': 'x right, y away from the camera side, z up; the table top is z 0.53',
            'palm': 'x out of the palm (the approach), y the wrap line, z toward the fingertips',
            'tool': tool['frame']['axes'] + ' (pose in observe()["tool_pose"])'},
        'observation': {
            'robot.observe(cameras=("wide",), seconds=0)': '{rgb, depth, hand, tool_pose, objects, time_s}; cameras "wide" and "top"; '
                                                         'seconds > 0: the robot holds still that long first',
            'hand': '{palm_pose (pos + quat wxyz), grasp_point (where the hand grasps; the held point while holding), holding, '
                    'held_at_tool_frame, touching (hand parts on the tool), grip_force_N, fingertips}',
            'tool_pose': 'pos xyz + quat wxyz of the tool frame',
            'objects': base['static']['object_positions']['keys']},
        'static': {'tool': tool, 'objects': base['static']['objects']},
        'rules': base['rules'],
        'budget': {'wall_clock_s': SKILL_BUDGET['wall_clock_s'], 'robot_time_s': SKILL_BUDGET['robot_time_s'],
                   'note': 'the episode ends as soon as the task is accomplished, when you call robot.done(), when the tool falls '
                           'off the table, or when the robot time or wall clock runs out'},
        'api': {'robot.spec()': 'this document', 'robot.observe(...)': 'see observation', **{k: 'see skills' for k in SKILLS},
                'robot.done()': 'you are finished: the task is judged now and the episode ends'},
    }
