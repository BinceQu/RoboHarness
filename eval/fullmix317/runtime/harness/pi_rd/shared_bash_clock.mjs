import { createHash } from 'node:crypto';
import { realpathSync } from 'node:fs';
import net from 'node:net';

export function chargedMilliseconds(wallMs, previous, current) {
  if (!previous?.epoch || previous.epoch !== current?.epoch
      || !Number.isFinite(previous.waiting_seconds) || !Number.isFinite(current.waiting_seconds)
      || current.waiting_seconds < previous.waiting_seconds) return wallMs;
  return wallMs - Math.min(wallMs, Math.max(0, current.waiting_seconds-previous.waiting_seconds)*1000);
}

export async function runtimeClock(workspace, timeoutMs = 200) {
  let address;
  try {
    address = '\0arx-x5-' + createHash('sha256').update(realpathSync(workspace)).digest('hex');
  } catch {
    return null;
  }
  return new Promise((resolve) => {
    const socket = net.createConnection({ path: address });
    let data = '';
    let settled = false;
    const finish = (value) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      socket.destroy();
      resolve(value);
    };
    const timer = setTimeout(() => finish(null), timeoutMs);
    socket.on('connect', () => socket.write('{"method":"status"}\n'));
    socket.on('error', () => finish(null));
    socket.on('close', () => finish(null));
    socket.on('data', (chunk) => {
      data += chunk;
      if (data.length > 1024*1024) return finish(null);
      if (data.includes('\n')) {
        try { finish(JSON.parse(data.split('\n')[0]).wait_clock ?? null); }
        catch { finish(null); }
      }
    });
  });
}

export function sharedBashOperations(local, options = {}) {
  const readClock = options.readClock ?? runtimeClock;
  const intervalMs = options.intervalMs ?? 500;
  // A healthy cohort can wait for a neighbor longer than two hours. Its wait
  // clock already excludes that interval; only active work should time out.
  const wallLimitMs = options.wallLimitMs ?? Infinity;
  const sampleClock = async (cwd) => {
    try { return await readClock(cwd); }
    catch { return null; }
  };
  return { async exec(command, cwd, settings) {
    let timeout = settings.timeout ?? options.defaultTimeoutSeconds;
    if (timeout !== undefined && (!Number.isFinite(timeout) || timeout <= 0 || timeout*1000 > 2147483647)) {
      throw new Error('Invalid timeout: must be a finite positive number of seconds within the shell limit');
    }
    const maximum = options.maxTimeoutSeconds;
    if (maximum !== undefined) {
      if (!Number.isFinite(maximum) || maximum <= 0 || maximum*1000 > 2147483647) {
        throw new Error('Invalid maximum timeout: must be a finite positive number of seconds within the shell limit');
      }
      timeout = Math.min(timeout ?? maximum, maximum);
    }
    const controller = new AbortController();
    const abort = () => controller.abort();
    settings.signal?.addEventListener('abort', abort, { once: true });
    if (settings.signal?.aborted) abort();
    let done = false, timer, failure;
    let previous = await sampleClock(cwd);
    const started = performance.now();
    let sampled = started, charged = 0;
    const tick = async () => {
      const current = await sampleClock(cwd);
      if (done) return;
      const now = performance.now();
      charged += chargedMilliseconds(now-sampled, previous, current);
      previous = current;
      sampled = now;
      if (now-started >= wallLimitMs) failure = `Shared evaluator shell exceeded its ${wallLimitMs/1000}-second wall safety limit`;
      else if (timeout !== undefined && charged >= timeout*1000) failure = `timeout:${timeout}`;
      if (failure) controller.abort();
      else timer = setTimeout(tick, intervalMs);
    };
    timer = setTimeout(tick, intervalMs);
    try {
      return await local.exec(command, cwd, { ...settings, timeout: undefined, signal: controller.signal });
    } catch (error) {
      if (failure) throw new Error(failure);
      throw error;
    } finally {
      done = true;
      clearTimeout(timer);
      settings.signal?.removeEventListener('abort', abort);
    }
  } };
}
