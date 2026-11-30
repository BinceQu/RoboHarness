# R1 Pro Workspace Dependencies

All links in this directory are strictly relative to the repository root:

- `behavior` -> `../../../BEHAVIOR` (BEHAVIOR-1K simulator submodule; v3.9.3 `6cbf70b0` recommended for parity runs)
- `behavior-r1pro-runner` -> `../../../eval/behavior_r1pro` (self-contained Pi + RoboHarness V2 256K xhigh parity runner)
- `robodojo` -> `../../../RoboDojo` (shared repository dependency link)
- `robodojo-evaluator` -> `../../../eval/robodojo` (shared repository dependency link)

Binary robot meshes and CuRobo wheel (`v2-r1pro`, 45 SHA-256-pinned files) are excluded from git and fetched with:

```bash
python3 scripts/fetch_assets.py --group v2-r1pro
```
