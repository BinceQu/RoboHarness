"""Start the shared broker with this campaign's loopback heartbeat timeout."""

import runpy
import sys

from fleet_common import H, SIM, LOOPBACK_WS_PING_TIMEOUT_S

source = SIM / 'shared_live/broker.py'


def loopback_config(config_type, *, host, port):
    if host != '127.0.0.1':
        raise ValueError('The RoboHarness V2 broker must bind to loopback')
    return config_type(host=host, port=port, ws_ping_timeout_s=LOOPBACK_WS_PING_TIMEOUT_S)


if __name__ == '__main__':
    from functools import partial

    sys.path[:0] = [str(source.parent), str(H.parent / 'ARX_X5_V2'), str(H),
                    str(SIM), str(SIM / 'XPolicyLab')]
    from client_server.ws import model_server

    model_server.PolicyServerConfig = partial(loopback_config, model_server.PolicyServerConfig)
    runpy.run_path(str(source), run_name='__main__')
