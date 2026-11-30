# Panda HexaShell port prompts

This directory records the prompt release for `robocasa-hexashell-fullmix5-matched-ood-256k`
(50 RoboCasa Target OOD tasks, 100 frozen `(layout_id, style_id)` instances, 256K context,
`max_summaries=5`, simulator-terminated).

Each episode's initial prompt is assembled by `eval/robocasa_hexashell/hexashell_evaluator/task_prompt.py`
and `run_agent.py` from:

1. Benchmark task card header (`Instruction`, `Task`, `Official budget`)
2. Task notes (`skills/<Task>.md`, linked to `harness/Panda_HexaShell_port/skills/robocasa`)
3. Operating guidance (`operating_guidance.md`, linked to `harness/Panda_HexaShell_port/tools/OPERATING.md`,
   SHA-256 `7ac38cada7db77ad478707c6b1357ab1936bf0947c51d346b353f58650a2e4d3`)
4. Simulator-termination footer (model keeps working until `official_success`, `official_horizon`, or `summary_limit`)

`manifest.json` pins the SHA-256 of all 50 task note files and operating guidance with no duplicated files.
