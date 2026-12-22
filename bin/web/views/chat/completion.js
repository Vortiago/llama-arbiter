// @ts-check
// One streamed reply from /v1/chat/completions.

/** The data of each server-sent event. A comment is the router's sign of life
 * during a long read, and no event.
 * @param {ReadableStream<Uint8Array>} body @returns {AsyncGenerator<string>} */
export async function* readEvents(body) {
  const reader = body.pipeThrough(/** @type {any} */ (new TextDecoderStream())).getReader();
  let held = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      held += value ?? "";
      const lines = held.split("\n");
      held = done ? "" : lines.pop() ?? "";
      for (const line of lines) if (line.startsWith("data:")) yield line.slice(5).trim();
      if (done) return;
    }
  } finally {
    reader.cancel().catch(() => {});      // the reader stopped early
  }
}

/** @typedef {{ role: "user" | "assistant", content: string }} Message */
/** @typedef {{ text: string, rate: number | null, written: number | null }} Reply */

/** `onText` gets the whole text so far. Throws what the router says went wrong.
 * @param {{ model: string, messages: Message[], signal: AbortSignal, onThinking: () => void,
 *           onText: (text: string) => void, fetch?: typeof globalThis.fetch }} ask
 * @returns {Promise<Reply>} */
export async function complete({ model, messages, signal, onThinking, onText, fetch = globalThis.fetch }) {
  const reply = await fetch("/v1/chat/completions", { method: "POST", signal,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model, messages, stream: true, stream_options: { include_usage: true } }) });
  if (!reply.ok || !reply.body) {
    const said = await reply.json().catch(() => null);
    throw new Error(said?.error?.message ?? `HTTP ${reply.status}`);
  }
  let text = "", thinking = false;
  /** @type {number | null} */ let rate = null;
  /** @type {number | null} */ let written = null;
  for await (const data of readEvents(reply.body)) {
    if (data === "[DONE]") break;
    const said = JSON.parse(data);
    if (said.error) throw new Error(said.error.message ?? "the reply broke off");
    const delta = said.choices?.[0]?.delta;
    if (delta?.reasoning_content && !thinking) { thinking = true; onThinking(); }
    if (delta?.content) { text += delta.content; onText(text); }
    rate = said.timings?.predicted_per_second ?? rate;
    written = said.timings?.predicted_n ?? said.usage?.completion_tokens ?? written;
  }
  return { text, rate, written };
}
