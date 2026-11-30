/** An incomplete response is followed by a new native turn in the same episode. */
import type { ExtensionAPI } from '@earendil-works/pi-coding-agent';

const KIND = 'output_length_recovery';
export default function (pi: ExtensionAPI) {
  let total = 0;
  pi.on('session_start', async (_event, ctx) => {
    total = ctx.sessionManager.getBranch().filter(
      entry => entry.type === 'custom_message' && entry.customType === KIND).length;
  });
  pi.on('turn_end', async (event) => {
    const message = event.message;
    if (message.role !== 'assistant' || message.stopReason !== 'length' ||
        event.toolResults.length || message.content.some(item => item.type === 'toolCall')) return;
    total += 1;
    return {
      entries: [{
        type: 'custom_message',
        customType: KIND,
        display: false,
        content: 'Your preceding response was truncated. Continue from the current workspace and existing robot state. ' +
          'Do not reset or replay past tool calls.',
        details: {totalRecoveryCount: total, reason: 'length', toolsExecuted: 0},
      }],
      continue: true,
    };
  });
}
