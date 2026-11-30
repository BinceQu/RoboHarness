/**
 * Robot workspace hooks for pi, mirroring the workspace's Claude settings:
 * SessionStart skill context, Bash observation images (Pre/PostToolUse), and
 * the one-shot Stop completion self-check. All decisions are made by the
 * frozen workspace Python modules through workspace_hooks.py.
 *
 * Nothing here rewrites earlier messages or the system prompt, so every
 * request remains an append-only extension of the previous one.
 *
 * Compaction keeps pi's own summarizer and only bounds the summary: pi's
 * iterative update otherwise grows the summary every time (observed 9k ->
 * 19k chars over four compactions) until the summary request hits max_tokens,
 * pi discards it as incomplete, and every later compaction fails the same way.
 */
import { spawn } from "node:child_process";
import { compact, type ExtensionAPI } from "@earendil-works/pi-coding-agent";

const PYTHON = process.env.ROBOT_PI_HOOK_PYTHON ?? "python";
const BRIDGE = process.env.ROBOT_PI_HOOK_BRIDGE ?? "";
const RETRY = JSON.parse(process.env.HEXA_AGENT_RETRY_POLICY ?? "null") ?? undefined;
const SUMMARY_BOUND =
	"Keep the whole summary under 800 words, however many times it has been updated: rewrite it instead of " +
	"appending. Drop completed or superseded steps, resolved failures, raw tool output and numeric dumps; keep " +
	"only values still needed for the next action. Always keep the task goal, current robot and object state, " +
	"remaining work, and lessons that prevent repeating a mistake.";

function bridge(command: string, request: object, cwd: string): Promise<any> {
	return new Promise((resolve) => {
		const child = spawn(PYTHON, [BRIDGE, command], { cwd, stdio: ["pipe", "pipe", "pipe"] });
		let out = "";
		let err = "";
		const timer = setTimeout(() => {
			child.kill("SIGKILL");
			child.stdout.destroy();
			child.stderr.destroy();
			child.unref();
			resolve({ error: `bridge ${command} timed out` });
		}, 30000);
		child.on("error", (e) => {
			clearTimeout(timer);
			resolve({ error: `bridge ${command} failed to start: ${String(e)}` });
		});
		child.stdin.on("error", () => {});
		child.stdout.on("data", (d) => (out += d));
		child.stderr.on("data", (d) => (err += d));
		child.on("close", (code) => {
			clearTimeout(timer);
			try {
				resolve(code === 0 ? JSON.parse(out) : { error: `bridge ${command} exited ${code}: ${err.slice(-2000)}` });
			} catch (e) {
				resolve({ error: `bridge ${command} returned invalid JSON: ${String(e)}` });
			}
		});
		child.stdin.end(JSON.stringify(request));
	});
}

function safeId(id: string): string {
	return id.replace(/[^A-Za-z0-9_-]/g, "_").slice(0, 160) || "call";
}

export default function robotWorkspace(pi: ExtensionAPI) {
	let contextSent = false;

	pi.on("before_agent_start", async (event, ctx) => {
		if (contextSent || event.messageType !== "user") return undefined;
		contextSent = true;
		const result = await bridge("context", {}, ctx.cwd);
		const text = result.text ?? `Workspace skill context unavailable: ${result.error}`;
		return { message: { customType: "workspace_skill_context", content: text, display: false } };
	});

	pi.on("tool_call", async (event, ctx) => {
		if (event.toolName !== "bash") return undefined;
		const result = await bridge(
			"pre",
			{ session_id: safeId(ctx.sessionManager.getSessionId()), tool_call_id: safeId(event.toolCallId) },
			ctx.cwd,
		);
		if (result.error) console.error(result.error);
		return undefined;
	});

	pi.on("tool_result", async (event, ctx) => {
		if (event.toolName !== "bash") return undefined;
		const text = event.content
			.filter((block) => block.type === "text")
			.map((block: any) => block.text)
			.join("\n");
		const result = await bridge(
			"post",
			{
				session_id: safeId(ctx.sessionManager.getSessionId()),
				tool_call_id: safeId(event.toolCallId),
				text,
				is_error: event.isError,
			},
			ctx.cwd,
		);
		if (result.content) return { content: result.content };
		const note = result.append ?? (result.error ? `Robot image attachment failed: ${result.error}` : undefined);
		if (note) return { content: [...event.content, { type: "text", text: note }] };
		return undefined;
	});

	pi.on("session_before_compact", async (event, ctx) => {
		if (!ctx.model) return undefined;
		const auth = await ctx.modelRegistry.getApiKeyAndHeaders(ctx.model);
		if (!auth.ok) return undefined;
		const model = auth.baseUrl ? { ...ctx.model, baseUrl: auth.baseUrl } : ctx.model;
		const instructions = [event.customInstructions, SUMMARY_BOUND].filter(Boolean).join("\n\n");
		// Thinking counts against the summary cap; if it alone overruns the
		// cap, summarize once more without it (pi issues #9512, #10621).
		for (const thinking of new Set([ctx.thinkingLevel, "off" as const])) {
			try {
				const compaction = await compact(event.preparation, model, auth.apiKey, auth.headers, instructions,
					event.signal, thinking, undefined, auth.env, RETRY, undefined, ctx.sessionManager.getSessionId());
				return { compaction };
			} catch (e) {
				if (event.signal.aborted) throw e;
				console.error(`Bounded compaction (thinking ${thinking}) failed: ${String(e)}`);
			}
		}
		return undefined;
	});

	pi.on("agent_before_settle", async (event, ctx) => {
		if (event.outcome !== "completed") return undefined;
		const result = await bridge("stop", { session_id: safeId(ctx.sessionManager.getSessionId()) }, ctx.cwd);
		if (!result.feedback) return undefined;
		return {
			entries: [{ type: "custom_message", customType: "stop_check", content: result.feedback, display: false }],
			continue: true,
		};
	});
}
