---
name: place-object-in-container
description: Place a held object into a visible receptacle or onto another object with the fixed dual X5 arms.
---

Confirm from the latest image which gripper holds the object. Locate the target (opening
of a container, top of the object below) in the newest head image and get its world point
with `measure_points`. Check the hand can get there with `check_reach` (use
`height_above_m` = your carry height); hand over to the other arm only if needed.

Use `carry_held_object` with the target `x, y` and `held_x, held_y` = the held object's
center measured before the pick (a bowl held at its rim is ~6 cm off-center; without
`held_x/held_y` the hand, not the object, goes to `x, y`): it lifts above everything on the way,
moves at that height, lowers until the held object touches (omit `z`), and with
`release: true` opens and lifts clear. Look at the new image to confirm the object is
supported where intended; correct with small `adjust_*` moves before releasing if it is
off. Lift clear before `return_arm_to_start` so the arm does not drag placed objects.
Deactivate this skill when the placement is visually confirmed or abandoned.
