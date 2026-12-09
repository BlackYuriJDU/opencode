import { Cause, Effect, Exit, Schema, Stream, type Context as EffectContext } from "effect"
import { HttpClient, HttpClientError, HttpClientRequest, HttpClientResponse } from "effect/http"
import { withLanguage, type Http } from "./api.js"
import { fromWebRequest, toWebResponse } from "./fetch-middleware.js"
import { wrapSystemUpdate } from "./protocols/shared.js"
import { RequestExecutor } from "./route/executor.js"
import { httpError } from "./route/executor-service.js"
import { Protocol } from "./route/protocol.js"
import type { HttpMiddleware, Transport } from "./route/transport/index.js"
import {
  AIError,
  UnknownProviderError,
  UserMessage,
  type LLMRequest,
  type StreamEvent,
  type TextPart,
} from "./schema/index.js"

/** A `fetch`-shaped function, with the `init` the caller's runtime takes. */
export type Fetch<Init extends RequestInit = RequestInit> = (
  input: string | URL | Request,
  init?: Init,
) => Promise<Response>

/** What an Effect adapter's `stream` is given besides the request. HTTP goes through the `HttpClient` in context. */
export interface Context {
  /**
   * Wraps a `fetch` of the adapter's own with only the caller's middleware, for clients whose `fetch` is fixed when
   * they are created. Returns `fetch` itself when the caller has none.
   */
  readonly wrap: <Init extends RequestInit>(fetch: Fetch<Init>) => Fetch<Init>
  /** Reports the payload the adapter is about to send and returns what to send: the caller's `onPayload` may replace it. */
  readonly payload: <Payload>(payload: Payload) => Payload
  readonly apiKey?: LLMRequest["apiKey"]
}

/**
 * Turns a normalized request into events; the last one must be a `finish` event. Requests made with the `HttpClient`
 * in context go through the client's executor (TLS, timeouts, middleware) and fail with the classified `AIError`.
 */
export type StreamFunction = (
  request: LLMRequest,
  context: Context,
) => Stream.Stream<StreamEvent, AIError | HttpClientError.HttpClientError, HttpClient.HttpClient>

/**
 * A language API from one function, served by a provider like a built-in one (`with` included). The request it gets
 * is normalized: tool namespaces flattened (definitions, past calls and results, a forced choice), chronological
 * system messages sent as `<system-update>` user text in place, tool updates folded into `request.tools`, and tool
 * schemas passed through unsanitized.
 */
export const make = <const Name extends string>(input: {
  readonly name: Name
  readonly kind: "language"
  readonly stream: StreamFunction
}): Http<Name, undefined, unknown> => ({
  name: input.name,
  kind: input.kind,
  protocol: Protocol.make({
    id: input.name,
    sanitizer: "none",
    body: { from: (request: LLMRequest) => Effect.succeed<unknown>(wrapSystemUpdates(request)) },
    stream: {
      event: EmittedEvent,
      initial: () => undefined,
      step: (state: undefined, frame: Emitted) => Effect.succeed([state, [frame.event]] as const),
    },
  }),
  // The adapter's transport never sends to it; requests only need one set.
  path: "/",
  baseURL: `https://${encodeURIComponent(input.name)}.local`,
  transport: transport(input.name, input.stream),
  compact: undefined,
  with: withLanguage as Http<Name, undefined, unknown>["with"],
})

const wrapSystemUpdates = (request: LLMRequest): LLMRequest => ({
  ...request,
  messages: request.messages.map((message) => {
    if (message.role !== "system" || message.content.length === 0) return message
    const text = message.content.filter((part): part is TextPart => part.type === "text")
    return new UserMessage({
      id: message.id,
      role: "user",
      content: [{ type: "text", text: wrapSystemUpdate(text), cache: text.at(-1)?.cache }],
    })
  }),
})

// Wraps each event in a class instance so the text runtime decodes it as itself and never echoes it as a raw
// provider frame; an adapter that wants raw events emits them.
class Emitted {
  constructor(readonly event: StreamEvent) {}
}

const EmittedEvent = Schema.declare((input: unknown): input is Emitted => input instanceof Emitted)

const transport = (
  name: string,
  stream: StreamFunction,
): Transport<unknown, { readonly body: LLMRequest; readonly middleware?: HttpMiddleware }, Emitted> => ({
  id: name,
  reportsPayload: true,
  prepare: (input) => Effect.succeed({ body: input.body as LLMRequest, middleware: input.middleware }),
  execute: (prepared, request, runtime, options) =>
    Effect.gen(function* () {
      const context = yield* Effect.context<never>()
      const middleware = RequestExecutor.composeMiddleware(
        yield* RequestExecutor.ClientMiddleware,
        // The call's `http` without the request's `fetch`, which would replace the adapter's own.
        RequestExecutor.composeMiddleware(yield* RequestExecutor.CurrentMiddleware, options?.http),
      )
      const execute = RequestExecutor.withTimeout(
        RequestExecutor.withTls(runtime.http.execute, request.http?.tls),
        request.http?.timeout,
      )
      const http = HttpClient.make((sent) =>
        execute(sent, prepared.middleware).pipe(
          Effect.mapError(
            (cause) =>
              new HttpClientError.HttpClientError({
                reason: new HttpClientError.TransportError({ request: sent, cause, description: cause.message }),
              }),
          ),
        ),
      )
      const onPayload = options?.onPayload
      return {
        frames: stream(prepared.body, {
          wrap: (fetch) => (middleware === undefined ? fetch : throughMiddleware(middleware, context, fetch)),
          payload: (payload) =>
            onPayload === undefined ? payload : ((onPayload(payload, request.model) ?? payload) as typeof payload),
          apiKey: request.apiKey,
        }).pipe(
          Stream.provideService(HttpClient.HttpClient, http),
          Stream.mapError(toAIError),
          Stream.map((event) => new Emitted(event)),
        ),
      }
    }),
})

// Hooks see a byte body like on a built-in API, so they may convert it to a web Request as many times as they like
// without contending for one stream. `init` reaches `fetch` whole, so runtime-specific options survive.
const throughMiddleware =
  <Init extends RequestInit>(middleware: HttpMiddleware, context: EffectContext.Context<never>, fetch: Fetch<Init>) =>
  (input: string | URL | Request, init?: Init) => {
    const toError = (cause: unknown) => (cause instanceof Error ? cause : new Error(String(cause)))
    const request = input instanceof Request ? new Request(input, init) : new Request(String(input), init)
    return Effect.runPromiseWith(context)(
      Effect.gen(function* () {
        const body = request.body ? new Uint8Array(yield* Effect.promise(() => request.arrayBuffer())) : undefined
        const response = yield* middleware(
          body
            ? HttpClientRequest.bodyUint8Array(
                HttpClientRequest.fromWeb(request),
                body,
                request.headers.get("content-type") ?? undefined,
              )
            : HttpClientRequest.fromWeb(request),
          (sent) =>
            Effect.gen(function* () {
              const web = yield* HttpClientRequest.toWeb(sent)
              const response = yield* Effect.tryPromise(async () =>
                fetch(web.url, {
                  ...init,
                  method: web.method,
                  headers: web.headers,
                  body: web.body ? await web.arrayBuffer() : undefined,
                } as Init),
              )
              return HttpClientResponse.fromWeb(sent, response)
            }).pipe(Effect.mapError(toError)),
        )
        const stream = [204, 205, 304].includes(response.status)
          ? null
          : yield* Stream.toReadableStreamEffect(response.stream)
        return new Response(stream, { status: response.status, headers: response.headers })
      }),
      { signal: init?.signal ?? undefined },
    )
  }

// Requests through the `HttpClient` in context fail with the executor's `AIError` as their cause; a failure reading a
// response body is classified like a built-in API's.
const toAIError = (error: AIError | HttpClientError.HttpClientError) => {
  if (error instanceof AIError) return error
  const cause = "cause" in error.reason ? error.reason.cause : undefined
  if (cause instanceof AIError) return cause
  return httpError({ error, request: error.request, operation: "read" })
}

/** What a Promise adapter's `stream` is given besides the request. */
export interface PromiseContext extends Omit<Context, "wrap"> {
  /**
   * Sends one request like `fetch`, through the client's executor: the request's TLS and timeout, the caller's
   * middleware and client middleware applied. A failed response throws its classified `AIError`.
   */
  readonly fetch: Fetch
  readonly wrap: Context["wrap"]
  /** Aborts when the call is interrupted or its events are no longer read. */
  readonly signal: AbortSignal
}

/** `make` for the Promise API: `stream` is an async iterable of events and HTTP goes through `context.fetch`. */
export const makePromise = <const Name extends string>(input: {
  readonly name: Name
  readonly kind: "language"
  readonly stream: (request: LLMRequest, context: PromiseContext) => AsyncIterable<StreamEvent>
}) =>
  make({
    name: input.name,
    kind: input.kind,
    stream: (request, context) =>
      Stream.unwrap(
        Effect.gen(function* () {
          const services = yield* Effect.context<HttpClient.HttpClient>()
          const controller = yield* Effect.acquireRelease(
            Effect.sync(() => new AbortController()),
            (controller) => Effect.sync(() => controller.abort()),
          )
          const fetch: Fetch = async (url, init) => {
            const web = url instanceof Request ? new Request(url, init) : new Request(String(url), init)
            const exit = await Effect.runPromiseExitWith(services)(
              Effect.promise(() => fromWebRequest(web, undefined)).pipe(
                Effect.flatMap(HttpClient.execute),
                Effect.mapError(toAIError),
                Effect.map((response) => toWebResponse(response, services)),
              ),
              { signal: AbortSignal.any([controller.signal, web.signal]) },
            )
            if (Exit.isFailure(exit)) throw Cause.squash(exit.cause)
            return exit.value
          }
          const events = yield* Effect.try({
            try: () => input.stream(request, { ...context, fetch, signal: controller.signal }),
            catch: thrown,
          })
          return Stream.fromAsyncIterable(events, thrown)
        }),
      ),
  })

const thrown = (cause: unknown) =>
  cause instanceof AIError
    ? cause
    : new AIError({
        reason: new UnknownProviderError({ message: cause instanceof Error ? cause.message : String(cause), cause }),
      })
