/** PID1 ignores default signal dispositions. Exit explicitly so the kernel
 * tears down this agent's PID namespace, including any running Bash tools.
 * Native non-container pi behavior is unchanged.
 */
export function installPidOneSignals() {
  if (process.pid !== 1) return;
  for (const [name, code] of [['SIGHUP', 129], ['SIGINT', 130], ['SIGTERM', 143]]) {
    process.once(name, () => process.exit(code));
  }
}
