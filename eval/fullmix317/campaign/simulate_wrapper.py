"""Launch the RoboDojo simulator with campaign-level finish policy and camera recovery."""
import faulthandler
from pathlib import Path
import runpy
import signal
import sys

E = Path(__file__).resolve().parent
from fleet_common import SIM

source = SIM / 'shared_live/simulate.py'
sys.path[:0] = [str(E), str(source.parent)]

from utils import save_file
import finish3_policy
from robodojo_fullmix_pi_policy import install
from final_cases import check_case
import common

common.check_case = check_case
install(finish3_policy)
original = save_file._live_stream_scope
save_file._live_stream_scope = lambda p: Path(p).resolve().is_relative_to(E / 'campaigns') or original(p)
batch = Path(sys.argv[sys.argv.index('--batch') + 1])

faulthandler.register(signal.SIGUSR1, all_threads=True)
try:
    from robodojo_fullmix_pi_camera import install_retry_recovery

    install_retry_recovery(batch)
    runpy.run_path(str(source), run_name='__main__')
finally:
    faulthandler.unregister(signal.SIGUSR1)
