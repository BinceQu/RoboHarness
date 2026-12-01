# Third-party notices

- The BEHAVIOR submodule is pinned to upstream v3.9.1. Its component licenses
  remain in the submodule; OmniGibson is MIT licensed and BDDL has its own
  license. Preserve those files when redistributing.
- The custom R1Pro profile derives from OmniGibson Robot Assets. The
  [upstream robot asset repository](https://huggingface.co/datasets/behavior-1k/omnigibson-robot-assets)
  declares the MIT license. The profile changes mass, joints and actuator
  configuration; the original Stanford copyright notice is retained in LICENSE.
- Scene assets, task instance datasets, NVIDIA Isaac Sim, model weights and
  decryption keys are external dependencies. Their licenses are independent
  of this repository's code license.
- Optional SAM 2 source and weights are obtained separately from
  [facebookresearch/sam2](https://github.com/facebookresearch/sam2), under its
  applicable Apache 2.0 notices. They are not part of the Git release.
- The interface bundles DejaVu Sans Bold for observation labels. Its full
  license is beside the font under `eval/behavior/behavior_interface_eval_test/tool/official_v2/assets/`.
  Optional RTAB-Map is fetched from the commit and archive hash in
  `eval/behavior/behavior_interface/rtabmap_slam/upstream.lock` under BSD-3-Clause;
  the archived task runner disables the spatial map.
- The project page and READMEs include the figures and wordmark from the supplied
  `roboharness.zip` archive. Original PDFs and web renders are in `docs/assets/`;
  `sources.json` records their
  provenance and checksums. Depicted scene assets and third-party model or
  product marks retain their respective terms and ownership.
- `harness/Panda_HexaShell_port/` and `eval/robocasa_hexashell/hexashell_evaluator/native_vendor/`
  bundle Apache-2.0 licensed components derived from
  [HexaFuture/HexaShell](https://github.com/HexaFuture/HexaShell) (commit `e0190ddb`) so RoboCasa
  Target OOD evaluation runs self-contained with only `3rd_party/robocasa` and `robosuite`.
  The full Apache-2.0 license text is preserved at `harness/Panda_HexaShell_port/LICENSE.hexashell`.
