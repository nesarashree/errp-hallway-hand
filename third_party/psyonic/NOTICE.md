# Vendored from PSYONIC's Ability Hand API

Source: https://github.com/psyonicinc/ability-hand-api (MIT licence, see LICENSE here).
Only the files needed to simulate the right large Ability Hand in MuJoCo are included:
`ah_wrapper/`, `config.py`, `ah_simulators/ah_mujoco.py`, `mujoco_xml/assets/`,
`mujoco_xml/hands/abh_right_large.xml`, `mujoco_xml/scene.xml`.

Changes made for this project:
- `mujoco_xml/hands/abh_right_large.xml`: removed the hand's free joint so the hand is fixed in space.
- `mujoco_xml/scene.xml`: the red test box rests on the floor beside the hand (it spawned inside the palm).
- `mujoco_xml/scene_grasp.xml`: new scene with a fixed 2 cm bar in front of the palm.
- Hand-vs-hand collisions are disabled at load time in `hand/hand_sim.py` (the collision meshes overlap).
