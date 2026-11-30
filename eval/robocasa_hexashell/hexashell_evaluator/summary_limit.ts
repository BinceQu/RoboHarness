/** Count durable Pi compactions and stop at the next compaction boundary. */
import fs from 'node:fs';
import path from 'node:path';
import type { ExtensionAPI } from '@earendil-works/pi-coding-agent';

function receipt(file: string, value: object) {
  const temporary = file + '.tmp';
  const fd = fs.openSync(temporary, 'wx', 0o600);
  try {
    fs.writeFileSync(fd, JSON.stringify(value) + '\n');
    fs.fsyncSync(fd);
  } finally {
    fs.closeSync(fd);
  }
  fs.renameSync(temporary, file);
}

export default function (pi: ExtensionAPI) {
  const budget = Number(process.env.HEXA_MAX_SUMMARIES || 0);
  if (!budget) return;
  pi.on('session_before_compact', async (event, ctx) => {
    const entries = event.branchEntries.filter(entry => entry.type === 'compaction');
    if (entries.length < budget) return undefined;
    const file = ctx.sessionManager.getSessionFile();
    if (!file) throw new Error('Summary-limited episode requires a durable Pi session');
    receipt(path.join(path.dirname(file), 'summary-limit.json'), {
      pi_session_id: ctx.sessionManager.getSessionId(),
      completed_summaries: entries.length,
      segment: entries.length + 1,
      last_compaction_ids: entries.map(entry => entry.id),
      next_compaction_reason: event.reason,
      limit: budget,
    });
    // In print mode, cancelling a pre-request compaction lets Pi continue to
    // the provider. Exit within this hook after committing the boundary receipt.
    process.exit(0);
  });
  pi.on('session_compact', async (_event, ctx) => {
    const file = ctx.sessionManager.getSessionFile();
    if (!file) return;
    const count = ctx.sessionManager.getBranch().filter(entry => entry.type === 'compaction').length;
    receipt(path.join(path.dirname(file), 'summary-progress.json'), {
      pi_session_id: ctx.sessionManager.getSessionId(), completed_summaries: count,
      segment: count + 1, limit: budget,
    });
  });
}
