import { createBashToolDefinition, createLocalBashOperations, type ExtensionAPI } from '@earendil-works/pi-coding-agent';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { sharedBashOperations } from './shared_bash_clock.mjs';

export default function sharedBash(pi: ExtensionAPI) {
  const config = JSON.parse(readFileSync(join(process.cwd(), '.session.json'), 'utf8'));
  const inheritedDefault = process.env.ROBOT_BASH_DEFAULT_TIMEOUT_SECONDS;
  const defaultTimeoutSeconds = config.bash_default_timeout_seconds ??
    (inheritedDefault === undefined ? undefined : Number(inheritedDefault));
  const maxTimeoutSeconds = config.bash_max_timeout_seconds;
  const tool = createBashToolDefinition(process.cwd(), {
    operations: sharedBashOperations(createLocalBashOperations(), { defaultTimeoutSeconds, maxTimeoutSeconds }),
  });
  tool.description += ' Timeout excludes time blocked on the shared evaluator action cohort. Keep robot commands in the foreground; no background polling is needed.';
  tool.description += ' Set the tool timeout argument, not a shell timeout wrapper: shell wrappers use wall time even while the evaluator waits.';
  if (defaultTimeoutSeconds !== undefined) {
    tool.description += ` Without an explicit timeout, the limit is ${defaultTimeoutSeconds} active seconds.`;
  }
  if (maxTimeoutSeconds !== undefined) {
    tool.description += ` Every command is capped at ${maxTimeoutSeconds} active seconds, including an explicit longer timeout; use shorter computations and inspect intermediate results.`;
  }
  pi.registerTool(tool);
}
