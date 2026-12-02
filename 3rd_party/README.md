# Third-Party Simulators

External benchmark simulators are pinned here as git submodules so the repository
root stays focused on RoboHarness workspaces, prompts, and evaluators:

| Submodule | Upstream Repository | Used By |
| --- | --- | --- |
| `3rd_party/BEHAVIOR` | `https://github.com/StanfordVL/BEHAVIOR-1K.git` | `harness/R1_pro` · `eval/behavior_r1pro` |
| `3rd_party/RoboDojo` | `https://github.com/RoboDojo-Benchmark/RoboDojo.git` | `harness/ARX_X5_Agent-dev` · `eval/robodojo_arx` |
| `3rd_party/robocasa` | `https://github.com/robocasa/robocasa.git` | `harness/Panda_HexaShell_port` · `eval/robocasa_hexashell` |

Initialize all submodules with:

```bash
git submodule update --init --recursive
```

Or initialize only the simulator needed for a single benchmark, e.g.:

```bash
git submodule update --init --recursive 3rd_party/RoboDojo
```
