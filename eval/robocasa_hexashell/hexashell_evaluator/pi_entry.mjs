import { fileURLToPath, pathToFileURL } from 'node:url';
import os from 'node:os';
import path from 'node:path';
import { installPidOneSignals } from './pi_signals.mjs';

installPidOneSignals();

const piRoot = process.env.ROBOT_PI_ROOT || path.join(os.homedir(), '.local/opt/pi-1.3.0');
const native = process.env.ROBOT_PI_CLI || path.join(piRoot, 'node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js');
const here = path.dirname(fileURLToPath(import.meta.url));
const extension = path.join(here, 'length_recovery.ts');
const continuation = path.join(here, 'task_continuation.ts');
const bashTimeout = path.join(here, 'bash_timeout.ts');
const summaryLimit = path.join(here, 'summary_limit.ts');
process.argv[1] = native;
process.argv.splice(2, 0, '-e', extension, '-e', continuation, '-e', bashTimeout, '-e', summaryLimit);
await import(pathToFileURL(native).href);
