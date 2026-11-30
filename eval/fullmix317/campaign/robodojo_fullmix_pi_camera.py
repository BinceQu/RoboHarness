"""Keep native camera delivery working when the CPU tile reshape stalls."""

import json
import os
import time


RECOVERY = 'wait_for_complete_cpu_camera_frame'
CPU_COPY_RECOVERY = 'copy_complete_single_cpu_camera_tile'


class CameraFramePending(RuntimeError):
    """The annotator has yet to publish a complete tile."""


def install_frame_recovery(camera_view, capture_manager_class, *, copy_single_cpu_tile=False):
    import numpy as np

    warp = camera_view.wp
    native_launch = warp.launch
    reshape_kernel = camera_view.reshape_tiled_image
    native_step = capture_manager_class.step
    copy_reported = False

    def launch(kernel, dim, *args, **kwargs):
        nonlocal copy_reported
        if kernel is reshape_kernel and getattr(kwargs.get('device'), 'is_cpu', False):
            source, out, height, width, channels, output_channels, tiles_x, offset = kwargs['inputs']
            if dim == (1, height, width) and tiles_x == 1:
                required = offset + height * width * channels
                if source.size < required:
                    raise CameraFramePending(f'received {source.size} of {required} CPU camera elements')
                # The kernel's single-tile index is offset + (y * width + x) * channels + c.
                # Copy the native annotator buffer into the same CPU Warp output without its stalled kernel.
                if (copy_single_cpu_tile and out.device.is_cpu and source.dtype == out.dtype
                        and out.shape == (1, height, width, output_channels) and 0 < output_channels <= channels):
                    tile = source.numpy()[offset:required].reshape(1, height, width, channels)
                    np.copyto(out.numpy(), tile[..., :output_channels], casting='no')
                    if not copy_reported:
                        print('[camera recovery] copied native single-tile CPU frame', flush=True)
                        copy_reported = True
                    return None
        return native_launch(kernel, dim, *args, **kwargs)

    def step(manager, *args, **kwargs):
        attempts = 0
        while True:
            try:
                observations = native_step(manager, *args, **kwargs)
            except CameraFramePending as error:
                missing = str(error)
            else:
                if attempts:
                    print(f'[camera recovery] native frame delivered after {attempts} render-only updates',
                          flush=True)
                return observations

            scene = manager.sim.unwrapped
            tick = scene._sim_step_counter
            if attempts % 16 == 0:
                print(f'[camera recovery] {missing}; waiting at physics tick {tick}', flush=True)
            scene.sim.render()
            if scene._sim_step_counter != tick:
                raise RuntimeError('Render-only camera recovery advanced the physics clock')
            attempts += 1
            time.sleep(.15)

    warp.launch = launch
    capture_manager_class.step = step


def install_retry_recovery(batch):
    try:
        admission = json.loads((batch / 'admitted.json').read_text())
    except FileNotFoundError:
        admission = {}
    previous = admission.get('previous_attempt')
    recovery = CPU_COPY_RECOVERY if os.environ.get('ROBOHARNESS_CPU_CAMERA_COPY') == '1' else None
    if previous:
        approval = batch.parent.parent / 'reviewed-retries' / (admission['job_id'] + '.json')
        try:
            review = json.loads(approval.read_text())
        except FileNotFoundError:
            review = {}
        requested = review.get('camera_recovery')
        if (review.get('prior_attempt') == previous and requested in (RECOVERY, CPU_COPY_RECOVERY)
                and review.get('official_submission') is False):
            manifest = json.loads((batch / 'manifest.json').read_text())
            if [row['layout_sha256'] for row in manifest['case_specs']] != [review['layout_sha256']]:
                raise ValueError('Camera retry must keep the audited layout')
            recovery = requested
    if recovery is None:
        return

    # Isaac Sim must register its Warp and camera extensions before importing CameraView.
    from isaaclab.app import AppLauncher

    launch_app = AppLauncher.__init__

    def start(launcher, *args, **kwargs):
        AppLauncher.__init__ = launch_app
        launch_app(launcher, *args, **kwargs)
        from env.camera_manager.capture import camera_view
        from env.camera_manager.capture.tiled_capture_manager import TiledCaptureManager

        install_frame_recovery(camera_view, TiledCaptureManager,
                               copy_single_cpu_tile=recovery == CPU_COPY_RECOVERY)

    AppLauncher.__init__ = start
