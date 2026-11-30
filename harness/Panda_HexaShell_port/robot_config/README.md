# PandaOmron — joint actuator control

Default profile: `robocasa_joint_actuator`. The only physical command is a
complete named joint actuator vector for one official 0.002 s physics substep.
Its ordered names, control limits, gear and joint mappings are in the generated
robot-only `model.xml` and bootstrap description. Seven arm actuators and the
torso actuator apply motor torques; two gripper and three base actuators use
the official velocity-servo inputs. Respect each actuator's model units and
control range; these heterogeneous inputs are not joint positions.

The official 20 Hz control period has 25 substeps. Before each substep the
workspace receives robot measurements, then computes OSC, nullspace, torso,
base and gripper outputs locally. `joint_ready` performs the official
step1/forward preparation without advancing time. `joint_step` applies one
range-checked actuator vector and advances exactly one substep. Official
env.step housekeeping, observations and success checking retain their order.
No Cartesian action crosses this boundary. Complete every control period.

The 12D planning vector below exists locally in the joint profile. An explicit
`robocasa_native12` reference profile also exists for debugging and lets the
official backend consume it; that reference is not joint-command-only.

| Index | Local planning / native reference action |
|---|---|
| 0–2 | arm OSC position delta |
| 3–5 | arm OSC axis-angle delta |
| 6 | gripper sign |
| 7–9 | base joint velocities |
| 10 | torso |
| 11 | arm/base goal-update mode (HexaShell uses −1) |

The local robot model contains joints, fixed robot links, sites, inertial
parameters and actuator limits. FK, Jacobians, inertia and gravity/Coriolis
compensation are computed locally from this model, without stepping a second
physical scene. It contains no kitchen/object geometry or task labels.
Proprioception includes robot joint positions/velocities, motor commands and
derived robot poses. RGB-D camera calibration is in the fixed
start frame; cameras look along local −z, with +y up. Tool x is approach, y
is the finger opening line, z=x×y. Tools expose pitch/yaw/roll in degrees.

Every command checks the session token, request UUID, expected sequence,
actuator names, exact dt, finite values and official control range before
physics. A lost acknowledgement leaves a persistent pending fence and forbids
automatic motion retries. Read-only sensing consumes no physical steps.
