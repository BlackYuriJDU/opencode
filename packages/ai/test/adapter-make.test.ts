import { describe, expect, test } from "bun:test"
import { ChatCompletions } from "@opencode/ai/apis"
import { Adapter, ai, AIError, Message, Provider, StreamEvent, type LLMRequest } from "@opencode/ai"
import { sseEvents } from "./lib/sse.js"

const finished = new Response(
  sseEvents({ choices: [{ delta: { content: "Hi" } }] }, { choices: [{ delta: {}, finish_reason: "stop" }] }),
  { headers: { "content-type": "text/event-stream" } },
)

describe("custom providers from the Promise entry", () => {
  test("serve a built-in API on the caller's host", async () => {
    const host = Provider.make({
      id: "my-host",
      baseURL: "https://llm.test/v1",
      auth: Provider.apiKey("MY_HOST_API_KEY"),
      apis: { language: ChatCompletions },
    })
    const seen: Array<string> = []
    const text = await ai.text(
      { model: host({ apiKey: "secret" }).model("my-model"), prompt: "Hello" },
      {
        middleware: async (request) => {
          seen.push(`${request.url} ${request.headers.get("authorization")}`)
          return finished.clone()
        },
      },
    )
    expect(text).toBe("Hi")
    expect(seen).toEqual(["https://llm.test/v1/chat/completions Bearer secret"])
  })

  test("hand an adapter a normalized request and send its fetch through the caller's middleware", async () => {
    const seen: LLMRequest[] = []
    const host = Provider.make({
      id: "adapted",
      apis: {
        language: Adapter.make({
          name: "adapted",
          kind: "language",
          async *stream(request, context) {
            seen.push(request)
            const response = await context.fetch("https://adapted.test/answer", { method: "POST" })
            yield StreamEvent.textDelta({ id: "text-0", text: await response.text() })
            yield StreamEvent.toolCallText({ id: "c2", name: "crm_lookup", input: '{"q":1}' })
            yield StreamEvent.finish({ reason: "tool-calls" })
          },
        }),
      },
    })
    const response = await ai.generate(
      {
        model: host().model("m1"),
        messages: [
          Message.user("hi"),
          Message.system("Be <brief>"),
          Message.tools({ add: [{ name: "late", description: "Late", inputSchema: { type: "object" } }] }),
          Message.assistant([{ type: "tool-call", id: "c1", name: "lookup", namespace: "crm", input: {} }]),
          Message.tool({ id: "c1", name: "lookup", namespace: "crm", result: "ok" }),
        ],
        tools: [
          {
            type: "namespace",
            name: "crm",
            tools: [{ name: "lookup", description: "Look up", inputSchema: { type: "object" } }],
          },
        ],
        toolChoice: { type: "tool", name: "crm.lookup" },
      },
      { middleware: async () => new Response("answer") },
    )
    expect(response.message.content).toMatchObject([
      { type: "text", text: "answer" },
      { type: "tool-call", id: "c2", name: "crm_lookup", input: { q: 1 } },
    ])
    const request = seen[0]!
    expect(request.tools.map((tool) => tool.name)).toEqual(["crm_lookup", "late"])
    expect(request.toolChoice).toEqual({ type: "tool", name: "crm_lookup" })
    expect(request.messages.map((message) => message.role)).toEqual(["user", "user", "assistant", "tool"])
    expect(request.messages[1]!.content).toEqual([
      { type: "text", text: "<system-update>\nBe &lt;brief&gt;\n</system-update>" },
    ])
    expect(request.messages[2]!.content[0]).toMatchObject({ type: "tool-call", name: "crm_lookup" })
    expect(request.messages[3]!.content[0]).toMatchObject({ type: "tool-result", name: "crm_lookup" })
  })

  test("wrap an adapter's own fetch in only the caller's middleware, never the request's fetch", async () => {
    const seen: Array<string> = []
    const own: Adapter.Fetch = async (input) => {
      seen.push(`own ${input instanceof Request ? input.url : String(input)}`)
      return new Response("own")
    }
    const host = Provider.make({
      id: "wrapping",
      apis: {
        language: Adapter.make({
          name: "wrapping",
          kind: "language",
          async *stream(_request, context) {
            const response = await context.wrap(own)("https://own.test/send", { method: "POST", body: "{}" })
            yield StreamEvent.textDelta({ id: "text-0", text: await response.text() })
            yield StreamEvent.finish({ reason: "stop" })
          },
        }),
      },
    })
    const model = host().model("m")
    expect(await ai.text({ model, prompt: "hi" })).toBe("own")
    const text = await ai.text(
      {
        model,
        prompt: "hi",
        http: {
          fetch: async () => {
            seen.push("request fetch")
            return new Response("request")
          },
        },
      },
      {
        middleware: async (request, next) => {
          seen.push(`middleware ${request.method} ${await request.clone().text()}`)
          return next(request)
        },
      },
    )
    expect(text).toBe("own")
    expect(seen).toEqual(["own https://own.test/send", "middleware POST {}", "own https://own.test/send"])
  })

  test("fail an adapter call with its classified HTTP failure or what it throws, as an AIError", async () => {
    const adapter = (stream: (fetch: Adapter.Fetch) => AsyncIterable<StreamEvent>) =>
      Provider.make({
        id: "failing",
        apis: {
          language: Adapter.make({
            name: "failing",
            kind: "language",
            stream: (_request, context) => stream(context.fetch),
          }),
        },
      })
    const fetchFailing = adapter(async function* (fetch) {
      await fetch("https://failing.test")
      yield StreamEvent.finish({ reason: "stop" })
    })
    await expect(
      ai.text(
        { model: fetchFailing().model("m"), prompt: "hi" },
        {
          middleware: async () =>
            new Response(JSON.stringify({ error: { message: "Slow down" } }), {
              status: 429,
              headers: { "retry-after": "2" },
            }),
        },
      ),
    ).rejects.toMatchObject({ reason: { _tag: "RateLimit", message: "Slow down", retryAfterMs: 2000 } })
    // oxlint-disable-next-line require-yield
    const throwing = adapter(async function* () {
      throw new Error("boom")
    })
    await expect(ai.text({ model: throwing().model("m"), prompt: "hi" })).rejects.toMatchObject({
      reason: { _tag: "UnknownProvider", message: "boom" },
    })
    expect(AIError.fromHttp({ status: 401, body: '{"error":{"message":"Bad key"}}' }).reason).toMatchObject({
      _tag: "Authentication",
      message: "Bad key",
    })
  })

  test("let onPayload see and replace each payload, a built-in API's body or what an adapter reports", async () => {
    const host = Provider.make({ id: "my-host", baseURL: "https://llm.test/v1", apis: { language: ChatCompletions } })
    const payloads: Array<unknown> = []
    const bodies: Array<unknown> = []
    const text = await ai.text(
      { model: host({ apiKey: "secret" }).model("my-model"), prompt: "Hello" },
      {
        onPayload: (payload, model) => {
          payloads.push(model.id)
          return { ...(payload as object), seed: 7 }
        },
        middleware: async (request) => {
          bodies.push(await request.json())
          return finished.clone()
        },
      },
    )
    expect(text).toBe("Hi")
    expect(payloads).toEqual(["my-model"])
    expect(bodies).toMatchObject([{ model: "my-model", seed: 7 }])

    const sent: Array<unknown> = []
    const adapted = Provider.make({
      id: "adapted",
      apis: {
        language: Adapter.make({
          name: "adapted",
          kind: "language",
          async *stream(request, context) {
            sent.push(context.payload({ prompt: request.messages.length }))
            yield StreamEvent.finish({ reason: "stop" })
          },
        }),
      },
    })
    await ai.text(
      { model: adapted().model("m"), prompt: "hi" },
      { onPayload: (payload) => ({ ...(payload as object), replaced: true }) },
    )
    expect(sent).toEqual([{ prompt: 1, replaced: true }])
  })
})
