export * as LLM from "./llm.js"

import { Schema } from "effect"

/**
 * A step's finish reason as sessions, plugins and clients see it. Only add values: `error` still marks failed steps,
 * and `refusal` is accepted but not yet written, since clients released before it would fail to decode it.
 */
export const FinishReason = Schema.Literals([
  "stop",
  "length",
  "tool-calls",
  "content-filter",
  "error",
  "unknown",
  "refusal",
])
export type FinishReason = typeof FinishReason.Type
