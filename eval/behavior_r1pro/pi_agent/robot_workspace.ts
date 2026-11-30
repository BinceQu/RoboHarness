/**
 * Robot workspace hooks for pi, mirroring the V2 workspace's Claude hooks:
 * SessionStart skill context (startup and after compaction), Bash observation
 * images (Pre/PostToolUse) and the one-shot Stop completion self-check. All
 * decisions are made by the frozen workspace Python through workspace_hooks.py.
 *
 * Compaction reproduces the archived Claude Code 2.1.259 auto-compact request:
 * the agent's own system prompt and the conversation to be summarized, followed
 * by Claude Code's verbatim summary instructions, sent to the configured
 * FlashNext summary route (thinking on, max_tokens 32000). The <summary> block
 * is wrapped exactly as Claude Code did. The workspace skill context is then
 * restored, as the V2 SessionStart(compact) hook does. No fallback model.
 *
 * A reply with no executed tool call is a hand-in only if it is a real answer.
 * When the model writes a tool call inside its reasoning/text, returns nothing,
 * or is cut off at the output limit, nothing ran; it is asked to issue the call
 * properly (bounded, audited) without spending the one-shot Stop self-check.
 */
import { spawn } from "node:child_process";
import { appendFile, readFile } from "node:fs/promises";
import { complete, completeSimple } from "@earendil-works/pi-ai";
import { convertToLlm, type ExtensionAPI } from "@earendil-works/pi-coding-agent";

const PYTHON = process.env.ROBOT_PI_HOOK_PYTHON ?? "python";
const BRIDGE = process.env.ROBOT_PI_HOOK_BRIDGE ?? "";
const SUMMARY_URL = process.env.ROBOT_PI_SUMMARY_URL ?? "";
const SUMMARY_MODEL = process.env.ROBOT_PI_SUMMARY_MODEL ?? "";
const SUMMARY_ROUTE = process.env.ROBOT_PI_SUMMARY_ROUTE ?? "";
const SUMMARY_MAX_TOKENS = Number(process.env.ROBOT_PI_SUMMARY_MAX_TOKENS ?? "32000");
const SUMMARY_AUDIT = process.env.ROBOT_PI_SUMMARY_AUDIT ?? "";
// Empty/truncated summaries are retried; transport/route errors wait without limit (no fallback model).
const MAX_MODEL_FAILURES = 5;
const XHIGH_CKPT317 = process.env.ROBOT_PI_XHIGH_MODE === "1" || /\/runs\/(?:ckpt317-xhigh-256k(?:-301)?|statefix-230k-summary)\//.test(process.env.ROBOT_WORKSPACE ?? "");
const SUMMARY_XHIGH = process.env.ROBOT_PI_SUMMARY_XHIGH === "1";
const COMPACT_PROMPT_FILE = process.env.ROBOT_PI_COMPACT_PROMPT ?? "";
const FORMAT_AUDIT = SUMMARY_AUDIT.replace(/[^/]*$/, "format-retry-audit.jsonl");
// Claude Code's Bash tool always has a timeout; pi's bash has none, so a command that never returns
// (e.g. `while pgrep -f X` matching its own command line) blocks the episode forever. The longest
// observed robot tool takes 449 s; the default bounds such hangs without cutting real calls.
const DEFAULT_BASH_TIMEOUT_S = 1800;
// Evaluation arm without early hand-in: the episode may end only by tick exhaustion or full score.
// A reply without a tool call is then never accepted as the end: the model is told to continue, every
// time. Consecutive hand-ins without any executed tool call are backed off (no limit, no end).
const NO_EARLY_HANDIN = process.env.ROBOT_PI_NO_EARLY_HANDIN === "1";
const KEEP_GOING_AUDIT = process.env.ROBOT_PI_KEEP_GOING_AUDIT ?? "";
const KEEP_GOING_TEXT =
	"The episode is still running: simulation ticks remain and the task is not at full score. In this " +
	"evaluation the session ends only when the simulation ticks are exhausted or the task reaches full " +
	"score; handing in earlier is not allowed, even if the remaining work looks hard or impossible. " +
	"Re-observe the scene with a fresh capture, reconsider your approach, and continue the parent task " +
	"with workspace tools. A statement of the next action is not its execution.";
const MAX_FORMAT_RETRIES = 4; // consecutive; any executed tool call resets the count
const TOOL_MARKUP = /<invoke\b|<\/?tool_call>|<function=|<parameter\b|<\|tool_call/i;
const FORMAT_FEEDBACK: Record<string, string> = {
	tool_markup_without_call:
		"Your previous reply wrote a tool call inside its reasoning or text, so nothing was executed and the " +
		"robot did not move. If you intended an action, issue it now as a real tool call. If the parent task " +
		"is finished, state the observed outcome.",
	empty_reply:
		"Your previous reply was empty: no tool call was executed and the robot did not move. Continue the " +
		"parent task with workspace tools, or, if it is finished, state the observed outcome.",
	output_limit:
		"Your previous reply reached the output limit before any tool call was executed; the robot did not " +
		"move. Continue with a shorter reply and a real tool call, or, if the task is finished, state the outcome.",
};
if (!SUMMARY_URL || !SUMMARY_MODEL || !SUMMARY_AUDIT || !COMPACT_PROMPT_FILE || !SUMMARY_ROUTE) {
	throw new Error("FlashNext summary route, model, audit and compaction prompt must be configured.");
}
const CONTINUED =
	"This session is being continued from a previous conversation that ran out of context. " +
	"The summary below covers the earlier portion of the conversation.\n\nSummary:\n";
const RESUME =
	"\n\nContinue the conversation from where it left off without asking the user any further questions. " +
	"Resume directly — do not acknowledge the summary, do not recap what was happening, do not preface with " +
	"\"I'll continue\" or similar. Pick up the last task as if the break never happened.";

function bridge(command: string, request: object, cwd: string): Promise<any> {
	return new Promise((resolve) => {
		const child = spawn(PYTHON, [BRIDGE, command], { cwd, stdio: ["pipe", "pipe", "pipe"] });
		let out = "";
		let err = "";
		const timer = setTimeout(() => child.kill("SIGKILL"), 30000);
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

/** Why a reply without an executed tool call is not a real hand-in, if it is not. */
function malformedReply(message: any): string | undefined {
	if (!message || message.role !== "assistant") return undefined;
	if (message.stopReason === "error" || message.stopReason === "aborted") return undefined;
	const blocks: any[] = message.content ?? [];
	if (blocks.some((b) => b.type === "toolCall")) return undefined;
	const reasoning = blocks.filter((b) => b.type === "thinking").map((b) => b.thinking ?? "").join("\n");
	const text = blocks.filter((b) => b.type === "text").map((b) => b.text ?? "").join("\n");
	if (TOOL_MARKUP.test(reasoning + "\n" + text)) return "tool_markup_without_call";
	if (message.stopReason === "length") return "output_limit";
	if (!text.trim()) return "empty_reply";
	return undefined;
}

function audit(record: object): Promise<void> {
	return appendFile(SUMMARY_AUDIT, JSON.stringify({ at: Date.now(), ...record }) + "\n");
}

/** Claude Code 2.1.259: keep the <summary> body, drop <analysis>. */
function extractSummary(text: string): string {
	const match = text.match(/<summary>([\s\S]*?)<\/summary>/);
	const body = match ? match[1] : text.replace(/<analysis>[\s\S]*?<\/analysis>/, "");
	return body.trim();
}

export default function robotWorkspace(pi: ExtensionAPI) {
	let contextSent = false;
	let lastAssistant: any = undefined;
	let formatRetries = 0;
	let keepGoing = 0;

	pi.on("message_end", async (event) => {
		const message: any = event.message;
		if (message?.role !== "assistant") return undefined;
		lastAssistant = message;
		if ((message.content ?? []).some((b: any) => b.type === "toolCall")) {
			formatRetries = 0;
			keepGoing = 0;
		}
		return undefined;
	});

	pi.on("before_agent_start", async (event, ctx) => {
		if (contextSent || event.messageType !== "user") return undefined;
		contextSent = true;
		const result = await bridge("context", {}, ctx.cwd);
		const text = result.text ?? `Workspace skill context unavailable: ${result.error}`;
		return { message: { customType: "workspace_skill_context", content: text, display: false } };
	});

	pi.on("tool_call", async (event, ctx) => {
		if (event.toolName !== "bash") return undefined;
		const input: any = event.input;
		if (input && (input.timeout === undefined || input.timeout === null)) input.timeout = DEFAULT_BASH_TIMEOUT_S;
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
		if (!ctx.model) return { cancel: true };
		const prep = event.preparation;
				const model = { ...ctx.model, id: SUMMARY_MODEL, name: SUMMARY_MODEL, baseUrl: SUMMARY_URL,
					compat: { ...ctx.model.compat,
						thinkingFormat: SUMMARY_XHIGH ? "chat-template" : "qwen-chat-template",
						chatTemplateKwargs: SUMMARY_XHIGH ? { enable_thinking: true, preserve_thinking: true,
							reasoning_effort: "xhigh" } : undefined },
			thinkingLevelMap: undefined,
			contextWindow: 262144, maxTokens: SUMMARY_MAX_TOKENS };
		const prompt = await readFile(COMPACT_PROMPT_FILE, "utf8");
		const history = [...prep.messagesToSummarize, ...(prep.isSplitTurn ? prep.turnPrefixMessages : [])];
		const messages: any[] = [];
		if (prep.previousSummary) {
			messages.push({ role: "user", content: [{ type: "text", text: prep.previousSummary }], timestamp: Date.now() });
		}
		messages.push(...convertToLlm(history));
		messages.push({ role: "user", content: [{ type: "text", text: prompt }], timestamp: Date.now() });
		const context = { systemPrompt: ctx.getSystemPrompt(), messages };
		let attempt = 0;
		let modelFailures = 0;
		while (!event.signal.aborted) {
			attempt += 1;
			await audit({ event: "summary_start", reason: event.reason, route: SUMMARY_ROUTE, model: SUMMARY_MODEL,
				attempt, tokens_before: prep.tokensBefore, messages_summarized: history.length,
				has_previous_summary: Boolean(prep.previousSummary), split_turn: prep.isSplitTurn,
				first_kept_entry: prep.firstKeptEntryId, fallback: "none" });
			try {
				const options = { maxTokens: SUMMARY_MAX_TOKENS, signal: event.signal, apiKey: "local-flashnext" };
				// Action-model usage describes the full, untrimmed CKPT317 prompt.
				// Let FlashNext budget its own prompt and the requested output instead.
				const flashNextOptions = { ...options, reasoningEffort: SUMMARY_XHIGH ? "xhigh" as const : XHIGH_CKPT317 ? "xhigh" as const : "high" as const };
				const response = XHIGH_CKPT317
					? await complete(model as any, context as any, flashNextOptions)
					: await completeSimple(model as any, context as any, { ...options, reasoning: "high" });
				if (response.stopReason === "error" || response.stopReason === "length") {
					throw new Error(`summary ${response.stopReason}: ${response.errorMessage ?? ""}`);
				}
				const raw = response.content.filter((b: any) => b.type === "text").map((b: any) => b.text).join("");
				const body = extractSummary(raw);
				if (!body) throw new Error("summary response had no text");
				const restored = await bridge("context", {}, ctx.cwd);
				const skillContext = restored.text ?? `Workspace skill context unavailable: ${restored.error}`;
				const summary = CONTINUED + body + RESUME + "\n\n" + skillContext;
				await audit({ event: "summary_complete", route: SUMMARY_ROUTE, model: SUMMARY_MODEL,
					response_model: response.model ?? null, response_id: response.responseId ?? null, attempt,
					usage: response.usage, tokens_before: prep.tokensBefore, summary_chars: body.length,
					compaction_text_chars: summary.length, first_kept_entry: prep.firstKeptEntryId, fallback: "none" });
				return { compaction: { summary, firstKeptEntryId: prep.firstKeptEntryId, tokensBefore: prep.tokensBefore,
					details: { summarizer: SUMMARY_MODEL, route: SUMMARY_ROUTE, prompt: "claude-code-2.1.259-auto-compact" } } };
			} catch (e) {
				if (event.signal.aborted) throw e;
				const modelSide = /no text|summary (length|error)/.test(String(e));
				modelFailures += modelSide ? 1 : 0;
				await audit({ event: "summary_waiting", route: SUMMARY_ROUTE, model: SUMMARY_MODEL, attempt,
					error: String(e), model_side_failures: modelFailures, fallback: "none" });
				if (!XHIGH_CKPT317 && modelFailures >= MAX_MODEL_FAILURES) {
					// As Claude Code after a failed compaction: keep the session, retry at the next threshold check.
					await audit({ event: "summary_cancelled", route: SUMMARY_ROUTE, model: SUMMARY_MODEL, attempt, fallback: "none" });
					return { cancel: true };
				}
				console.error(`FlashNext summary waiting; no fallback: ${String(e)}`);
				await new Promise((resolve) => setTimeout(resolve, Math.min(30000, attempt * 5000)));
			}
		}
		return { cancel: true };
	});

	pi.on("agent_before_settle", async (event, ctx) => {
		if (event.outcome !== "completed") return undefined;
		const kind = malformedReply(lastAssistant);
		if (kind) {
			const retry = formatRetries < MAX_FORMAT_RETRIES;
			formatRetries += retry ? 1 : 0;
			await appendFile(FORMAT_AUDIT, JSON.stringify({ at: Date.now(), event: retry ? "format_retry" : "format_retry_limit",
				kind, consecutive: formatRetries, stop_reason: lastAssistant?.stopReason ?? null,
				reasoning_tail: (lastAssistant?.content ?? []).filter((b: any) => b.type === "thinking")
					.map((b: any) => b.thinking ?? "").join("\n").slice(-600) }) + "\n");
			if (retry) {
				return {
					entries: [{ type: "custom_message", customType: "format_retry", content: FORMAT_FEEDBACK[kind], display: false }],
					continue: true,
				};
			}
		}
		if (NO_EARLY_HANDIN) {
			keepGoing += 1;
			const text = ((lastAssistant?.content ?? []).filter((b: any) => b.type === "text")
				.map((b: any) => b.text ?? "").join("\n")).trim();
			await appendFile(KEEP_GOING_AUDIT, JSON.stringify({ at: Date.now(), event: "keep_going", consecutive: keepGoing,
				stop_reason: lastAssistant?.stopReason ?? null, handin_text: text.slice(0, 1500),
				reasoning_tail: (lastAssistant?.content ?? []).filter((b: any) => b.type === "thinking")
					.map((b: any) => b.thinking ?? "").join("\n").slice(-500) }) + "\n");
			if (keepGoing > 3) await new Promise((resolve) => setTimeout(resolve, Math.min(120000, 3000 * keepGoing)));
			return {
				entries: [{ type: "custom_message", customType: "keep_going", content: KEEP_GOING_TEXT, display: false }],
				continue: true,
			};
		}
		const result = await bridge("stop", { session_id: safeId(ctx.sessionManager.getSessionId()) }, ctx.cwd);
		if (!result.feedback) return undefined;
		return {
			entries: [{ type: "custom_message", customType: "stop_check", content: result.feedback, display: false }],
			continue: true,
		};
	});
}
