# ARX X5 Agent-dev prompts

This directory is the prompt release used by `robodojo-fullmix317-agentdev-pi-256k-finaltest` under the user label `0.3095`. It contains one prompt per RoboDojo task, with official seeds `0`, `1`, `2` and instance `0`.

The files start from the frozen Finaltest prompts. Only overlays with a completed validation gate are materialized. `manifest.json` records the source path, SHA-256, and validation evidence for every file. Unvalidated candidates remain out of this release.

The prompt text preserves the RoboHarness finish contract. The evaluator may submit only on full success or official tick exhaustion.

The ARX workspace exposes this same release through `harness/ARX_X5_Agent-dev/prompts`, a relative link with no duplicated prompt files.
