"""Freeze idle environments while their neighbours execute an action.

Isaac Sim steps every cloned environment with one PhysX clock (Isaac Lab has no
per-env pause; IsaacLab-Arena #522). An environment whose agent is still
thinking is snapshotted before a neighbour's action and written back after that
action's last physics tick, before rewards and termination are evaluated. Its
world therefore sees no physics time while its agent thinks, as in the official
single-episode loop.

Covered state, per held environment:
- Isaac Lab scene articulations (robots, support arms): root pose/velocity and
  joint position/velocity through Isaac Lab's write APIs (keeps its caches valid).
- Every other simulated rigid body and articulation under /World/envs/env_<i>,
  found by USD traversal (objects, tables, pooled articulations, rigid parts of
  referenced assets): PhysX tensor views.
- Garment cloth particles (cloth view) and fluid particle sets (USD point
  instancer positions/velocities).
Unknown particle, cloth or deformable prims make the freezer refuse to start.
"""
import time


class UnsupportedFreeze(RuntimeError):
    pass


def _np(x):
    import numpy as np
    return x.detach().cpu().numpy() if hasattr(x, 'detach') else np.asarray(x)


def _maxdiff(a, b):
    import numpy as np
    a, b = _np(a), _np(b)
    return float(np.abs(a - b).max()) if a.size and a.shape == b.shape else 0.0


def _env_index(path, roots):
    for i, root in enumerate(roots):
        if path == root or path.startswith(root + '/'):
            return i
    return None


class EnvFreezer:
    def __init__(self, env):
        from isaacsim.core.simulation_manager import SimulationManager
        from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics
        import omni.usd
        import torch

        self.env = env
        self.num_envs = env.num_envs
        sm = env.scene_manager
        scene = env.robot_manager.scene
        self.device = env.robot_manager.device if hasattr(env.robot_manager, 'device') else 'cuda:0'
        roots = list(sm.env_roots)

        # Isaac Lab assets: use their own APIs; prune their subtrees from traversal.
        self.lab_articulations = list(scene.articulations.values())
        self.lab_rigid = list(scene.rigid_objects.values())
        for name in ('rigid_object_collections', 'deformable_objects', 'surface_grippers'):
            if getattr(scene, name, None):
                raise UnsupportedFreeze(f'Isaac Lab scene has {name}; freezing them is not implemented')
        pruned = set()
        for asset in self.lab_articulations + self.lab_rigid:
            for path in asset.root_physx_view.prim_paths:
                i = _env_index(path, roots)
                if i is None:
                    raise UnsupportedFreeze(f'Isaac Lab asset outside env roots: {path}')
                pruned.add('/'.join(path.split('/')[:len(roots[i].split('/')) + 1]))

        garment_paths = {o.prim_path for d in sm._garment_objects for o in d.values()}
        fluid_paths = {str(o.particle_point_instancer_path) for d in sm._fluid_objects for o in d.values()}
        stage = omni.usd.get_context().get_stage()
        rigid, articulations, cloths, nested, bodies = [], [], [], [], set()

        def walk(top, i, articulation_roots=True):
            it = iter(Usd.PrimRange(top, Usd.TraverseInstanceProxies()))
            for prim in it:
                path = str(prim.GetPath())
                if path in pruned:
                    it.PruneChildren()
                    continue
                if articulation_roots and prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                    if prim.GetAttribute('physxArticulation:articulationEnabled').Get() is not False:
                        articulations.append((i, path))
                        it.PruneChildren()
                        continue
                if prim.HasAPI(PhysxSchema.PhysxParticleClothAPI):
                    if not any(path == g or path.startswith(g + '/') for g in garment_paths):
                        raise UnsupportedFreeze(f'Unmanaged cloth prim {path}')
                    cloths.append((i, path))
                    it.PruneChildren()
                    continue
                if prim.HasAPI(PhysxSchema.PhysxDeformableBodyAPI):
                    raise UnsupportedFreeze(f'Deformable body {path} is not supported')
                if prim.HasAPI(PhysxSchema.PhysxParticleSetAPI):
                    if path not in fluid_paths:
                        raise UnsupportedFreeze(f'Unmanaged particle set {path}')
                    it.PruneChildren()
                    continue
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    api = UsdPhysics.RigidBodyAPI(prim)
                    if api.GetRigidBodyEnabledAttr().Get() is False or api.GetKinematicEnabledAttr().Get():
                        continue
                    # PhysX ignores a rigid body nested in an enabled one unless it resets the xform stack
                    # (asset bug, e.g. wuliangye .../World/Aligned/mesh); the parent body carries it.
                    if (any(path.startswith(q + '/') for q in bodies)
                            and not UsdGeom.Xformable(prim).GetResetXformStack()):
                        nested.append(path)
                        continue
                    bodies.add(path)
                    rigid.append((i, path))

        for i, root in enumerate(roots):
            top = stage.GetPrimAtPath(root)
            if not top.IsValid():
                raise UnsupportedFreeze(f'Missing env root {root}')
            walk(top, i)

        view = SimulationManager.get_physics_sim_view()
        # Articulations first: an ArticulationRootAPI prim PhysX did not build as an articulation
        # (e.g. root on a plain rigid body) is frozen through its rigid bodies instead.
        self.art_views, unbuilt = [], []
        for i, path in list(articulations):
            v = view.create_articulation_view(path)
            if getattr(v, '_backend', None) is None or v.count != 1:
                unbuilt.append(path)
                articulations.remove((i, path))
                walk(stage.GetPrimAtPath(path), i, articulation_roots=False)
                continue
            self.art_views.append((i, path, v))
        self.rigid_view = view.create_rigid_body_view([p for _, p in rigid]) if rigid else None
        if self.rigid_view is not None:
            order = list(self.rigid_view.prim_paths)
            wanted = {p for _, p in rigid}
            missing, extra = sorted(wanted - set(order)), sorted(set(order) - wanted)
            if missing or extra or len(order) != len(set(order)):
                raise UnsupportedFreeze('Rigid body view does not match the traversed bodies: '
                                        f'missing={missing[:20]} extra={extra[:20]} '
                                        f'count={len(order)}/{len(wanted)}')
            self.rigid_env = torch.tensor([_env_index(p, roots) for p in order], device=self.device)
        self.cloth_views = []
        for i, path in cloths:
            v = view.create_particle_cloth_view(path)
            if getattr(v, '_backend', None) is None or v.count != 1:
                raise UnsupportedFreeze(f'Particle cloth view {path} not built')
            self.cloth_views.append((i, path, v))
        if len(self.cloth_views) != sum(len(d) for d in sm._garment_objects):
            raise UnsupportedFreeze(f'{len(self.cloth_views)} cloth prims for '
                                    f'{sum(len(d) for d in sm._garment_objects)} garments')
        self.fluids = [(i, o) for i, d in enumerate(sm._fluid_objects) for o in d.values()]
        self.inventory = {'rigid_bodies': len(rigid), 'nested_rigid_skipped': nested[:50],
                          'object_articulations': len(self.art_views), 'unbuilt_articulation_roots': unbuilt,
                          'lab_articulations': [a.cfg.prim_path for a in self.lab_articulations],
                          'lab_rigid_objects': [a.cfg.prim_path for a in self.lab_rigid],
                          'cloths': len(self.cloth_views), 'fluids': len(self.fluids)}
        self.snapshot = None
        self.last_report = None
        self.stats = {'captures': 0, 'restores': 0, 'capture_s': 0.0, 'restore_s': 0.0,
                      'held_env_actions': 0, 'max_held_drift_m': 0.0, 'max_restore_error': 0.0}

    # ------------------------------------------------------------------ capture
    def capture(self, held):
        import torch
        held = sorted(set(held))
        if self.snapshot is not None:
            raise RuntimeError('Previous freeze snapshot was not restored')
        if not held:
            return
        start = time.monotonic()
        ids = torch.tensor(held, dtype=torch.long, device=self.device)
        snap = {'held': held, 'ids': ids, 'lab': [], 'lab_rigid': [], 'arts': [], 'cloth': [], 'fluid': []}
        for asset in self.lab_articulations:
            d = asset.data
            snap['lab'].append((asset, d.root_link_pose_w[ids].clone(), d.root_com_vel_w[ids].clone(),
                                d.joint_pos[ids].clone(), d.joint_vel[ids].clone()))
        for asset in self.lab_rigid:
            d = asset.data
            snap['lab_rigid'].append((asset, d.root_link_pose_w[ids].clone(), d.root_com_vel_w[ids].clone()))
        if self.rigid_view is not None:
            mask = torch.isin(self.rigid_env, ids)
            idx = torch.nonzero(mask).flatten().to(torch.int32)
            if len(idx):
                snap['rigid'] = (idx, self.rigid_view.get_transforms().clone(),
                                 self.rigid_view.get_velocities().clone())
        for i, path, v in self.art_views:
            if i in held:
                snap['arts'].append((v, v.get_root_transforms().clone(), v.get_root_velocities().clone(),
                                     v.get_dof_positions().clone(), v.get_dof_velocities().clone()))
        for i, path, v in self.cloth_views:
            if i in held:
                snap['cloth'].append((v, v.get_positions().clone(), v.get_velocities().clone()))
        for i, obj in self.fluids:
            if i in held:
                pi = obj.point_instancer
                snap['fluid'].append((pi, pi.GetPositionsAttr().Get(), pi.GetVelocitiesAttr().Get()))
        self.snapshot = snap
        self.stats['captures'] += 1
        self.stats['held_env_actions'] += len(held)
        self.stats['capture_s'] += time.monotonic() - start

    # ------------------------------------------------------------------ restore
    def restore(self, verify=False):
        import numpy as np
        import torch
        snap, self.snapshot = self.snapshot, None
        if snap is None:
            return None
        start = time.monotonic()
        ids = snap['ids']
        drift = 0.0
        for asset, pose, vel, jpos, jvel in snap['lab']:
            drift = max(drift, float((asset.data.root_link_pose_w[ids, :3] - pose[:, :3]).abs().max()))
            asset.write_root_link_pose_to_sim(pose, env_ids=ids)
            asset.write_root_com_velocity_to_sim(vel, env_ids=ids)
            asset.write_joint_state_to_sim(jpos, jvel, env_ids=ids)
        for asset, pose, vel in snap['lab_rigid']:
            asset.write_root_link_pose_to_sim(pose, env_ids=ids)
            asset.write_root_com_velocity_to_sim(vel, env_ids=ids)
        if 'rigid' in snap:
            idx, tf, vel = snap['rigid']
            now_tf = self.rigid_view.get_transforms()
            drift = max(drift, float((now_tf[idx.long(), :3] - tf[idx.long(), :3]).abs().max()))
            self.rigid_view.set_transforms(tf, idx)
            self.rigid_view.set_velocities(vel, idx)
        zero = torch.zeros(1, dtype=torch.int32, device=self.device)
        for v, root, rvel, dpos, dvel in snap['arts']:
            drift = max(drift, float((v.get_root_transforms()[:, :3] - root[:, :3]).abs().max()))
            v.set_root_transforms(root, zero)
            v.set_root_velocities(rvel, zero)
            if v.max_dofs:
                v.set_dof_positions(dpos, zero)
                v.set_dof_velocities(dvel, zero)
        for v, pos, vel in snap['cloth']:
            drift = max(drift, _maxdiff(v.get_positions(), pos))
            v.set_positions(pos, zero)
            v.set_velocities(vel, zero)
        for pi, pos, vel in snap['fluid']:
            now = pi.GetPositionsAttr().Get()
            if now is not None and pos is not None and len(now) == len(pos):
                drift = max(drift, float(np.abs(np.asarray(now) - np.asarray(pos)).max()))
            pi.GetPositionsAttr().Set(pos)
            if vel is not None:
                pi.GetVelocitiesAttr().Set(vel)
        self.stats['restores'] += 1
        self.stats['restore_s'] += time.monotonic() - start
        self.stats['max_held_drift_m'] = max(self.stats['max_held_drift_m'], drift)
        error = self.verify(snap) if verify else None
        if error is not None:
            self.stats['max_restore_error'] = max(self.stats['max_restore_error'], error)
        self.last_report = {'held': snap['held'], 'drift_m': drift, 'restore_error': error}
        return self.last_report

    def verify(self, snap):
        """Read the written state back; returns the max absolute error."""
        import numpy as np
        ids = snap['ids']
        err = 0.0
        for asset, pose, vel, jpos, jvel in snap['lab']:
            err = max(err, float((asset.root_physx_view.get_dof_positions()[ids] - jpos).abs().max()))
        if 'rigid' in snap:
            idx, tf, _ = snap['rigid']
            err = max(err, float((self.rigid_view.get_transforms()[idx.long()] - tf[idx.long()]).abs().max()))
        for v, root, _, dpos, _ in snap['arts']:
            err = max(err, float((v.get_root_transforms() - root).abs().max()))
            if v.max_dofs:
                err = max(err, float((v.get_dof_positions() - dpos).abs().max()))
        for v, pos, _ in snap['cloth']:
            err = max(err, _maxdiff(v.get_positions(), pos))
        for pi, pos, _ in snap['fluid']:
            now = pi.GetPositionsAttr().Get()
            if pos is not None and now is not None:
                err = max(err, float(np.abs(np.asarray(now) - np.asarray(pos)).max()))
        return err

    def positions_by_env(self):
        """Diagnostics: every frozen quantity's positions, flattened per env (numpy)."""
        import numpy as np
        out = {i: [] for i in range(self.num_envs)}
        for asset in self.lab_articulations:
            d = asset.data
            for i in range(self.num_envs):
                out[i] += [d.root_link_pose_w[i, :3].cpu().numpy(), d.joint_pos[i].cpu().numpy()]
        if self.rigid_view is not None:
            tf = self.rigid_view.get_transforms().cpu().numpy()
            for k, i in enumerate(self.rigid_env.tolist()):
                out[i].append(tf[k, :3])
        for i, path, v in self.art_views:
            out[i].append(v.get_root_transforms().cpu().numpy()[:, :3].ravel())
            if v.max_dofs:
                out[i].append(v.get_dof_positions().cpu().numpy().ravel())
        for i, path, v in self.cloth_views:
            out[i].append(_np(v.get_positions()).ravel())
        for i, obj in self.fluids:
            pos = obj.point_instancer.GetPositionsAttr().Get()
            if pos is not None:
                out[i].append(np.asarray(pos, dtype=np.float64).ravel())
        return {i: np.concatenate([np.asarray(x, dtype=np.float64).ravel() for x in v]) if v else np.zeros(0)
                for i, v in out.items()}

    def summary(self):
        s = dict(self.stats)
        s['inventory'] = self.inventory
        s['mean_capture_ms'] = round(1000 * s['capture_s'] / max(1, s['captures']), 2)
        s['mean_restore_ms'] = round(1000 * s['restore_s'] / max(1, s['restores']), 2)
        return s


def install_restore_hook(env, freezer, verify=False):
    """Restore held envs right after the action's last physics tick.

    EvalEnv.take_action_batch ticks ``self.step`` until the acting envs' control
    queues drain, then evaluates rewards and termination for every env. Restoring
    inside that loop (once the queues are empty) means rewards never see a held
    environment's transient motion.
    """
    original = env.step
    last = {}

    def step(env_idx_list, decimation=1):
        out = original(env_idx_list, decimation=decimation)
        if freezer.snapshot is not None and env.have_empty(env_idx_list):
            last['report'] = freezer.restore(verify=verify)
        return out

    env.step = step
    return last
