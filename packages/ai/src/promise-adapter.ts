export * as Adapter from "./promise-adapter.js"

// `Adapter` for the Promise API: `stream` is an async iterable of events and HTTP goes through `context.fetch`.

export { makePromise as make } from "./adapter.js"
export type { Fetch, PromiseContext as Context } from "./adapter.js"
