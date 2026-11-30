/** Bound one stalled shell call while leaving the episode available to Pi. */
import type { ExtensionAPI } from '@earendil-works/pi-coding-agent';

export default function (pi: ExtensionAPI) {
  pi.on('tool_call', async (event) => {
    if (event.toolName !== 'bash') return;
    const input = event.input as { timeout?: number };
    if (input.timeout === undefined || input.timeout <= 0 || input.timeout > 600) input.timeout = 600;
  });
}
