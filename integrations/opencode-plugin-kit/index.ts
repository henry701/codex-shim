// Structural subset of @opencode/plugin shared by the codex-shim OpenCode
// plugins, plus the small helpers and the refresh loop they both need.
// Types only mirror what the plugins touch; there are no runtime dependencies.

export type JsonObject = { readonly [key: string]: unknown }

export interface Variant {
  readonly id: string
  readonly settings: { readonly reasoningEffort: string }
}

export interface ModelInfoBase {
  readonly id: string
  readonly modelID: string
  readonly providerID: string
  readonly name: string
  readonly package?: string
  readonly settings?: { readonly baseURL: string }
  readonly compatibility?: { readonly reasoningField: string }
  readonly capabilities: { readonly tools: boolean; readonly input: readonly string[]; readonly output: readonly string[] }
  readonly variants: readonly Variant[]
  readonly time: { readonly released: number }
  readonly cost: readonly never[]
  readonly status: "active"
  readonly enabled: boolean
  readonly limit: { readonly context: number; readonly output: number }
}

export interface ProviderInfo {
  readonly id: string
  readonly name: string
  readonly activation: "enabled"
  readonly package: string
  readonly settings: { readonly baseURL: string; readonly apiKey?: string }
}

export interface ProviderEditor<Model extends ModelInfoBase = ModelInfoBase> {
  add(input: { info: ProviderInfo; models: readonly Model[] }): void
}

export interface PluginContext<Model extends ModelInfoBase = ModelInfoBase> {
  readonly options: Readonly<Record<string, unknown>>
  readonly provider: {
    transform(edit: (editor: ProviderEditor<Model>) => void): Promise<unknown> | unknown
    reload(): Promise<void>
  }
}

/** Output limit advertised when a model publishes none of its own. */
export const DEFAULT_OUTPUT_LIMIT = 32_768

export const isObject = (value: unknown): value is JsonObject =>
  typeof value === "object" && value !== null && !Array.isArray(value)

export const positiveInt = (value: unknown): number | undefined => {
  const parsed = typeof value === "string" ? Number(value) : value
  return typeof parsed === "number" && Number.isInteger(parsed) && parsed > 0 ? parsed : undefined
}

export const trimURL = (url: string): string => url.trim().replace(/\/+$/, "")

export interface Inventory<Model extends ModelInfoBase> {
  /** `undefined` means discovery failed: keep whatever was published last. */
  discover(): Promise<readonly Model[] | undefined>
  readonly refreshMs: number
  publish(models: readonly Model[], editor: ProviderEditor<Model>): void
}

/**
 * Publishes the discovered models now and re-discovers every `refreshMs`,
 * calling `provider.reload()` only when the inventory changed.
 * Returns the plugin disposer.
 */
export async function runInventory<Model extends ModelInfoBase>(
  ctx: PluginContext<Model>,
  inventory: Inventory<Model>,
): Promise<() => void> {
  const state = { models: (await inventory.discover()) ?? [], refreshing: false, disposed: false }
  let published = JSON.stringify(state.models)
  await ctx.provider.transform((editor) => {
    if (state.models.length) inventory.publish(state.models, editor)
  })
  const timer = setInterval(async () => {
    if (state.refreshing) return
    state.refreshing = true
    try {
      const next = await inventory.discover()
      if (!next || state.disposed) return
      const signature = JSON.stringify(next)
      if (signature === published) return
      state.models = next
      await ctx.provider.reload()
      published = signature
    } catch {
      // keep the last published inventory; the next tick retries
    } finally {
      state.refreshing = false
    }
  }, inventory.refreshMs)
  timer.unref()
  return () => {
    state.disposed = true
    clearInterval(timer)
  }
}
