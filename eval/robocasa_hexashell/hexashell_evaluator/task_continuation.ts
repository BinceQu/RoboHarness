/** Keep an active simulator-terminated episode running after a normal stop turn. */
import fs from 'node:fs';
import path from 'node:path';
import type { ExtensionAPI } from '@earendil-works/pi-coding-agent';

const KIND = 'task_continuation';
export default function (pi: ExtensionAPI) {
  let count = 0;
  pi.on('session_start', async (_event, ctx) => {
    count = ctx.sessionManager.getBranch().filter(
      entry => entry.type === 'custom_message' && entry.customType === KIND).length;
  });
  pi.on('turn_end', async (event, ctx) => {
    const message = event.message;
    if (message.role !== 'assistant' || !['stop', 'endTurn'].includes(message.stopReason) ||
        event.toolResults.length || message.content.some(item => item.type === 'toolCall')) return;
    const workspace = process.env.ROBOT_WORKSPACE || ctx.cwd;
    if (!workspace || ['model_finished.json', 'pending.json'].some(name =>
      fs.existsSync(path.join(workspace, '.runtime', name)))) return;
    return {
      entries: [{
        type: 'custom_message',
        customType: KIND,
        display: false,
        content: 'Continue working on the task from the latest observation and current robot state. ' +
          'If the previous approach did not work, try a different feasible step. ' +
          'Do not reset the simulation or replay an uncertain action.',
        details: {attempt: ++count, reason: 'continue_active_episode', toolsExecuted: 0},
      }],
      continue: true,
    };
  });
}
