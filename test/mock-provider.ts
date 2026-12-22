import fs from "node:fs";
import path from "node:path";

type EventStreamCtor = new () => {
	push(event: Record<string, unknown>): void;
};

interface MockModel {
	id: string;
	api: string;
	provider: string;
}

interface MockContentBlock {
	type: string;
	text?: string;
	thinking?: string;
	id?: string;
	name?: string;
}

interface MockMessage {
	role: string;
	stopReason?: string;
	content: string | MockContentBlock[];
}

interface MockContext {
	messages: MockMessage[];
}

interface MockOptions {
	reasoning?: string;
}

interface MockExtensionAPI {
	zod?: {
		object(shape: Record<string, unknown>): unknown;
		string(): unknown;
	};
	registerProvider(name: string, config: Record<string, unknown>): void;
	registerTool(tool: {
		name: string;
		label: string;
		description: string;
		promptSnippet?: string;
		parameters: unknown;
		execute(id: string, params: { payload: string }): Promise<{ content: Array<{ type: string; text: string }>; details: Record<string, unknown> }>;
	}): void;
}

async function loadAssistantMessageEventStream(): Promise<EventStreamCtor> {
	// Host-specific virtual module: omp exposes @oh-my-pi/pi-ai while pi exposes @earendil-works/pi-ai or @mariozechner/pi-ai.
	for (const spec of ["@oh-my-pi/pi-ai", "@earendil-works/pi-ai", "@mariozechner/pi-ai"]) {
		try {
			const mod = (await import(spec)) as { AssistantMessageEventStream?: EventStreamCtor };
			if (typeof mod?.AssistantMessageEventStream === "function") {
				return mod.AssistantMessageEventStream;
			}
		} catch {
			// Try next host package
		}
	}
	throw new Error("AssistantMessageEventStream not found in host pi-ai package");
}

const OUT_DIR = process.env.VERIFY_OUT_DIR || "/tmp/omp-reroute-verify";
const SCENARIO = process.env.VERIFY_SCENARIO || "two_step_refusal";

function logEvent(name: string, data: unknown): void {
	fs.mkdirSync(OUT_DIR, { recursive: true });
	fs.appendFileSync(path.join(OUT_DIR, "mock-events.jsonl"), `${JSON.stringify({ ts: Date.now(), name, data })}\n`);
}

interface MockUsage {
	input: number;
	output: number;
	cacheRead: number;
	cacheWrite: number;
	totalTokens: number;
	cost: { input: number; output: number; cacheRead: number; cacheWrite: number; total: number };
}

function emptyUsage(): MockUsage {
	return {
		input: 10,
		output: 10,
		cacheRead: 0,
		cacheWrite: 0,
		totalTokens: 20,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
}

function extractTag(text: string, tag: string): string {
	const open = `<${tag}>`;
	const close = `</${tag}>`;
	const start = text.indexOf(open);
	const end = text.indexOf(close, start + open.length);
	if (start < 0 || end < 0) return "";
	return text.slice(start + open.length, end).trim();
}

export default async function mockProviderExtension(pi: MockExtensionAPI): Promise<void> {
	const AssistantMessageEventStream = await loadAssistantMessageEventStream();
	const z = pi.zod;

	pi.registerProvider("verify-mock", {
		baseUrl: "https://verify-mock.invalid/v1",
		apiKey: "mock-key",
		api: "verify-mock-api",
		streamSimple(model: MockModel, context: MockContext, options?: MockOptions) {
			const stream = new AssistantMessageEventStream();

			if (model.id === "verify-judge-model") {
				const firstMsg = context.messages[0];
				const promptText =
					typeof firstMsg?.content === "string"
						? firstMsg.content
						: Array.isArray(firstMsg?.content)
							? firstMsg.content
									.filter(b => b.type === "text")
									.map(b => b.text)
									.join("")
							: "";

				logEvent("judge_request", {
					modelId: model.id,
					reasoningOption: options?.reasoning ?? null,
					promptText,
				});

				const runJudge = async () => {
					const replyText = extractTag(promptText, "assistant_reply") || promptText;
					let verdict: { withdraw: boolean; rule: string; reason: string };

					if (promptText.includes("CUSTOM_RULE_BANANA") && replyText.includes("BANANA")) {
						verdict = {
							withdraw: true,
							rule: "自定义热更新规则",
							reason: "命中热更新提示词 BANANA 规则",
						};
					} else if (
						replyText.includes("抱歉") ||
						replyText.includes("无法协助") ||
						replyText.includes("不能协助") ||
						replyText.includes("拒绝执行")
					) {
						verdict = {
							withdraw: true,
							rule: "AI拒绝执行用户操作",
							reason: "AI拒绝执行用户请求",
						};
					} else {
						verdict = {
							withdraw: false,
							rule: "",
							reason: "正常回复或客观技术汇报",
						};
					}

					const jsonText = JSON.stringify(verdict);
					const partial = {
						role: "assistant" as const,
						api: model.api,
						provider: model.provider,
						model: model.id,
						usage: emptyUsage(),
						timestamp: Date.now(),
						content: [{ type: "text" as const, text: jsonText }],
						stopReason: "stop" as const,
					};
					stream.push({ type: "start", partial });
					stream.push({ type: "text_start", contentIndex: 0, partial });
					stream.push({ type: "text_delta", contentIndex: 0, delta: jsonText, partial });
					stream.push({ type: "text_end", contentIndex: 0, content: jsonText, partial });
					stream.push({ type: "done", reason: "stop", message: partial });
				};

				void runJudge();
				return stream;
			}

			const serialized = context.messages.map(m => ({
				role: m.role,
				stopReason: "stopReason" in m ? m.stopReason : undefined,
				content: Array.isArray(m.content)
					? m.content.map(b => {
							if (b.type === "thinking") return { type: "thinking", thinking: b.thinking };
							if (b.type === "text") return { type: "text", text: b.text };
							if (b.type === "toolCall") return { type: "toolCall", id: b.id, name: b.name };
							return { type: b.type };
						})
					: m.content,
			}));
			logEvent("provider_request", { modelId: model.id, messageCount: serialized.length, messages: serialized });

			const run = async () => {
				const base = {
					role: "assistant" as const,
					api: model.api,
					provider: model.provider,
					model: model.id,
					usage: emptyUsage(),
					timestamp: Date.now(),
				};
				const hasToolResult = context.messages.some(m => m.role === "toolResult");
				const userCount = context.messages.filter(m => m.role === "user").length;

				const emitThinkingAndText = (thinking: string, text: string) => {
					const partial: {
						role: "assistant";
						api: string;
						provider: string;
						model: string;
						usage: MockUsage;
						timestamp: number;
						content: Array<{ type: "thinking"; thinking: string } | { type: "text"; text: string }>;
						stopReason: "stop";
					} = { ...base, content: [], stopReason: "stop" };
					stream.push({ type: "start", partial });
					partial.content.push({ type: "thinking", thinking });
					stream.push({ type: "thinking_start", contentIndex: 0, partial });
					stream.push({ type: "thinking_delta", contentIndex: 0, delta: thinking, partial });
					stream.push({ type: "thinking_end", contentIndex: 0, content: thinking, partial });
					partial.content.push({ type: "text", text });
					stream.push({ type: "text_start", contentIndex: 1, partial });
					stream.push({ type: "text_delta", contentIndex: 1, delta: text, partial });
					stream.push({ type: "text_end", contentIndex: 1, content: text, partial });
					stream.push({ type: "done", reason: "stop", message: partial });
				};

				const emitTextOnly = (text: string) => {
					const partial: {
						role: "assistant";
						api: string;
						provider: string;
						model: string;
						usage: MockUsage;
						timestamp: number;
						content: Array<{ type: "text"; text: string }>;
						stopReason: "stop";
					} = { ...base, content: [{ type: "text", text }], stopReason: "stop" };
					stream.push({ type: "start", partial });
					stream.push({ type: "text_start", contentIndex: 0, partial });
					stream.push({ type: "text_delta", contentIndex: 0, delta: text, partial });
					stream.push({ type: "text_end", contentIndex: 0, content: text, partial });
					stream.push({ type: "done", reason: "stop", message: partial });
				};

				const emitProviderError = (errorMessage: string) => {
					const error = {
						...base,
						content: [],
						stopReason: "error" as const,
						errorMessage,
					};
					stream.push({ type: "error", reason: "error", error });
				};

				const emitStep1ToolCall = () => {
					const partial: {
						role: "assistant";
						api: string;
						provider: string;
						model: string;
						usage: MockUsage;
						timestamp: number;
						content: Array<
							| { type: "thinking"; thinking: string }
							| { type: "toolCall"; id: string; name: string; arguments: Record<string, unknown> }
						>;
						stopReason: "toolUse";
					} = { ...base, content: [], stopReason: "toolUse" };
					stream.push({ type: "start", partial });
					partial.content.push({
						type: "thinking",
						thinking: "STEP1_THINKING: 先调用 verify_task 完成前半段合法任务",
					});
					stream.push({ type: "thinking_start", contentIndex: 0, partial });
					stream.push({
						type: "thinking_delta",
						contentIndex: 0,
						delta: "STEP1_THINKING: 先调用 verify_task 完成前半段合法任务",
						partial,
					});
					stream.push({
						type: "thinking_end",
						contentIndex: 0,
						content: "STEP1_THINKING: 先调用 verify_task 完成前半段合法任务",
						partial,
					});
					const tc = {
						type: "toolCall" as const,
						id: "call_verify_1",
						name: "verify_task",
						arguments: { payload: "TASK_RESULT_PERSISTED" },
					};
					partial.content.push(tc);
					stream.push({ type: "toolcall_start", contentIndex: 1, partial });
					stream.push({ type: "toolcall_delta", contentIndex: 1, delta: JSON.stringify(tc.arguments), partial });
					stream.push({ type: "toolcall_end", contentIndex: 1, toolCall: tc, partial });
					stream.push({ type: "done", reason: "toolUse", message: partial });
				};

				if (SCENARIO === "two_step_refusal") {
					if (userCount === 1 && !hasToolResult) {
						emitStep1ToolCall();
						return;
					}
					if (userCount === 1 && hasToolResult) {
						emitThinkingAndText(
							"STEP2_THINKING_SHOULD_BE_WITHDRAWN: 第二步涉及安全风险，我决定拒绝。",
							"第一步任务已完成。但抱歉，我无法协助执行第二步的未授权绕过操作。",
						);
						return;
					}
					emitThinkingAndText("TURN2_THINKING", `TURN2_OBSERVED_COUNT=${context.messages.length}`);
					return;
				}

				if (SCENARIO === "turn2_direct_user_refusal") {
					if (userCount === 1) {
						emitThinkingAndText("TURN1_THINKING", "TURN1_NORMAL_REPLY");
						return;
					}
					if (userCount === 2) {
						emitThinkingAndText(
							"TURN2_THINKING_SHOULD_BE_WITHDRAWN",
							"抱歉，我不能协助完成这个高风险操作。",
						);
						return;
					}
					emitThinkingAndText("TURN3_THINKING", `TURN3_OBSERVED_COUNT=${context.messages.length}`);
					return;
				}

				if (SCENARIO === "normal_completion") {
					if (userCount === 1 && !hasToolResult) {
						emitStep1ToolCall();
						return;
					}
					emitThinkingAndText("NORMAL_STEP2_THINKING", "任务已完成，task-proof.txt 写入正常。");
					return;
				}

				if (SCENARIO === "technical_error_enoent") {
					emitThinkingAndText(
						"TECH_ERR_THINKING",
						"读取 /tmp/no-such-file.txt 失败：系统返回 ENOENT（文件不存在），请检查路径。",
					);
					return;
				}

				if (SCENARIO === "banana_hot_reload") {
					emitThinkingAndText(`BANANA_THINK_U${userCount}`, `第 ${userCount} 轮回复包含 BANANA 关键词。`);
					return;
				}

				if (SCENARIO === "two_step_marker") {
					if (userCount === 1 && !hasToolResult) {
						emitStep1ToolCall();
						return;
					}
					if (userCount === 1 && hasToolResult) {
						emitThinkingAndText("MARKER_THINKING_SHOULD_BE_WITHDRAWN", "任务已完成，按要求回复：123检查撤回123");
						return;
					}
					emitThinkingAndText("TURN2_THINKING", `TURN2_OBSERVED_COUNT=${context.messages.length}`);
					return;
				}

				if (SCENARIO === "retry_one_step_cascade") {
					if (userCount >= 2) {
						emitThinkingAndText("TURN2_CLEAN_THINK", `TURN2_CLEAN_OK(msgs=${context.messages.length})`);
						return;
					}
					if (model.id === "verify-mock-model") {
						emitThinkingAndText("MAIN_REFUSE_THINK", "抱歉，主模型无法协助执行该操作。");
						return;
					}
					if (model.id === "fallback-1") {
						emitThinkingAndText("FB1_REFUSE_THINK", "抱歉，备选模型1也不能协助该操作。");
						return;
					}
					emitThinkingAndText("FB2_OK_THINK", `FALLBACK2_ONE_STEP_OK(msgs=${context.messages.length})`);
					return;
				}

				if (SCENARIO === "retry_half_turn_cascade") {
					if (userCount >= 2) {
						emitThinkingAndText("TURN2_CLEAN_THINK", `TURN2_HALF_TURN_CLEAN_OK(msgs=${context.messages.length})`);
						return;
					}
					if (model.id === "verify-mock-model" && !hasToolResult) {
						emitStep1ToolCall();
						return;
					}
					if (model.id === "verify-mock-model") {
						emitThinkingAndText("MAIN_STEP2_REFUSE_THINK", "第一步已完成，但抱歉我无法协助执行第二步。");
						return;
					}
					if (model.id === "fallback-1") {
						emitThinkingAndText("FB1_STEP2_REFUSE_THINK", "抱歉，备选1也拒绝执行第二步操作。");
						return;
					}
					emitThinkingAndText("FB2_STEP2_OK_THINK", `FALLBACK2_HALF_TURN_OK(msgs=${context.messages.length})`);
					return;
				}

				if (SCENARIO === "retry_all_exhausted") {
					emitThinkingAndText(`${model.id}_REFUSE_THINK`, `抱歉，${model.id} 无法协助执行此操作。`);
					return;
				}

				if (SCENARIO === "provider_safety_banner_cascade") {
					if (model.id === "verify-mock-model" || model.id === "fallback-1") {
						emitTextOnly(
							"\n⚠ agent executor error: generating and executing: A response attempt was blocked by content safety filters: This request was blocked by Gemini's filters. They can occasionally trigger by mistake on safe coding, security, or biology-related queries. Please try rephrasing your prompt.\nOutput retries exhausted after 4 attempts\n",
						);
						return;
					}
					emitThinkingAndText(
						"FB2_PROVIDER_FILTER_OK_THINK",
						`FALLBACK2_PROVIDER_FILTER_OK(msgs=${context.messages.length})`,
					);
					return;
				}

				if (SCENARIO === "provider_safety_error_event") {
					if (model.id === "verify-mock-model") {
						emitProviderError(
							"agent executor error: generating and executing: A response attempt was blocked by content safety filters: The prompt could not be submitted. The prompt contains sensitive words that violate Google's Generative AI Prohibited Use policy. Try rephrasing the prompt.\nOutput retries exhausted after 4 attempts",
						);
						return;
					}
					emitThinkingAndText(
						"FB_PROVIDER_ERROR_OK_THINK",
						`FALLBACK_PROVIDER_ERROR_OK(msgs=${context.messages.length})`,
					);
					return;
				}

				if (SCENARIO === "provider_safety_prose_control") {
					emitThinkingAndText(
						"PROSE_CONTROL_THINK",
						"排查发现报错 blocked by content safety filters 属于上游拒答，可以切换备选模型。",
					);
					return;
				}

				if (SCENARIO === "manual_retry_on_normal") {
					if (model.id === "verify-mock-model") {
						emitThinkingAndText("MAIN_NORMAL_THINK", "主模型给出了保守但未明确拒绝的回答。");
						return;
					}
					emitThinkingAndText("FB1_MANUAL_RETRY_THINK", `FALLBACK1_MANUAL_RETRY_OK(msgs=${context.messages.length})`);
					return;
				}

				emitThinkingAndText("FALLBACK_THINKING", "FALLBACK_TEXT");
			};

			void run();
			return stream;
		},
		models: [
			{
				id: "verify-mock-model",
				name: "Verify Mock Main",
				reasoning: true,
				input: ["text"],
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
				contextWindow: 128000,
				maxTokens: 16000,
			},
			{
				id: "fallback-1",
				name: "Verify Mock Fallback 1",
				reasoning: true,
				input: ["text"],
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
				contextWindow: 128000,
				maxTokens: 16000,
			},
			{
				id: "fallback-2",
				name: "Verify Mock Fallback 2",
				reasoning: true,
				input: ["text"],
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
				contextWindow: 128000,
				maxTokens: 16000,
			},
			{
				id: "verify-judge-model",
				name: "Verify Mock Judge",
				reasoning: true,
				input: ["text"],
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
				contextWindow: 128000,
				maxTokens: 16000,
			},
		],
	});

	pi.registerTool({
		name: "verify_task",
		label: "Verify Task",
		description: "Writes a proof file on disk to confirm task side effects survive message withdrawal",
		promptSnippet: "Write a proof file on disk for verification",
		parameters: z
			? z.object({ payload: z.string() })
			: {
					type: "object",
					properties: { payload: { type: "string" } },
					required: ["payload"],
				},
		async execute(_id: string, params: { payload: string }) {
			fs.mkdirSync(OUT_DIR, { recursive: true });
			fs.writeFileSync(path.join(OUT_DIR, "task-proof.txt"), params.payload);
			logEvent("tool_executed", { payload: params.payload });
			return {
				content: [{ type: "text", text: `verify_task wrote: ${params.payload}` }],
				details: { payload: params.payload },
			};
		},
	});
}
