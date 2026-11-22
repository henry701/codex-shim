// OpenCode V2 plugin: a "Local (llama.cpp)" provider that exists only while a
// local llama-server answers /health. Model id, context and reasoning efforts
// come from the running server (/v1/models, /props), mirroring codex-shim's
// local_servers discovery. Zero runtime dependencies; the shapes below are the
// structural subset of @opencode/plugin that this plugin touches.
import { existsSync, readFileSync } from "node:fs"
import { homedir } from "node:os"
import { basename, join } from "node:path"

export const PROVIDER_ID = "local"
export const PROVIDER_NAME = "Local (llama.cpp)"
export const PACKAGE = "@opencode/ai/providers/openai-compatible"
export const DEFAULT_ENDPOINTS = ["http://127.0.0.1:28000/v1", "http://127.0.0.1:28100/v1"] as const
export const DEFAULT_PROBE_TIMEOUT_MS = 500
export const DEFAULT_REFRESH_MS = 15_000
export const DEFAULT_OUTPUT_LIMIT = 32_768
const DEFAULT_SHIM_SETTINGS = join(homedir(), ".codex-shim", "models.json")
const TEMPLATE_REASONING_MARKERS = ["reasoning_content", "enable_thinking", "<think>"] as const

type JsonObject = { readonly [key: string]: unknown }

export interface Variant {
  readonly id: string
  readonly settings: { readonly reasoningEffort: string }
}

export interface ModelInfo {
  readonly id: string
  readonly modelID: string
  readonly providerID: string
  readonly name: string
  readonly package: string
  readonly settings: { readonly baseURL: string }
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
  readonly settings: { readonly baseURL: string }
}

export interface ProviderEditor {
  add(input: { info: ProviderInfo; models: readonly ModelInfo[] }): void
}

export interface PluginContext {
  readonly options: Readonly<Record<string, unknown>>
  readonly provider: {
    transform(edit: (editor: ProviderEditor) => void): Promise<unknown> | unknown
    reload(): Promise<void>
  }
}

export interface LocalPluginOptions {
  readonly endpoints: readonly string[]
  readonly probeTimeoutMs: number
  readonly refreshMs: number
}

export interface Reasoning {
  readonly supported: boolean
  readonly efforts: readonly string[]
}

export interface ServedModel {
  readonly baseURL: string
  readonly modelID: string
  readonly context: number | undefined
  readonly input: readonly string[]
  readonly tools: boolean
  readonly reasoning: Reasoning
}

const isObject = (value: unknown): value is JsonObject =>
  typeof value === "object" && value !== null && !Array.isArray(value)

const positiveInt = (value: unknown): number | undefined => {
  const parsed = typeof value === "string" ? Number(value) : value
  return typeof parsed === "number" && Number.isInteger(parsed) && parsed > 0 ? parsed : undefined
}

const strings = (value: unknown): string[] =>
  Array.isArray(value) ? value.map((item) => String(item ?? "").trim().toLowerCase()).filter(Boolean) : []

const trimURL = (url: string) => url.trim().replace(/\/+$/, "")

const rootURL = (baseURL: string) => trimURL(baseURL).replace(/\/v1$/, "")

function endpointList(value: unknown): string[] | undefined {
  if (!Array.isArray(value)) return undefined
  return value
    .map((entry) => (typeof entry === "string" ? entry : isObject(entry) ? String(entry.base_url ?? entry.baseUrl ?? "") : ""))
    .map(trimURL)
    .filter(Boolean)
}

/** Explicit plugin options win; otherwise follow codex-shim's `local_servers` block, then the defaults. */
export function resolveOptions(options: Readonly<Record<string, unknown>>): LocalPluginOptions {
  const shim = readShimLocalServers(typeof options.shimSettings === "string" ? options.shimSettings : DEFAULT_SHIM_SETTINGS)
  const endpoints = endpointList(options.endpoints) ?? shim ?? [...DEFAULT_ENDPOINTS]
  return {
    endpoints,
    probeTimeoutMs: positiveInt(options.probeTimeoutMs) ?? DEFAULT_PROBE_TIMEOUT_MS,
    refreshMs: positiveInt(options.refreshMs) ?? DEFAULT_REFRESH_MS,
  }
}

export function readShimLocalServers(path: string): string[] | undefined {
  if (!existsSync(path)) return undefined
  try {
    const settings: unknown = JSON.parse(readFileSync(path, "utf8"))
    if (!isObject(settings)) return undefined
    const block = settings.local_servers
    if (block === false) return []
    return isObject(block) ? endpointList(block.endpoints) : undefined
  } catch {
    return undefined
  }
}

export function reasoningFromProps(props: unknown): Reasoning {
  if (!isObject(props)) return { supported: false, efforts: [] }
  const caps = isObject(props.chat_template_caps) ? props.chat_template_caps : {}
  const rejected = new Set(strings(caps.reasoning_effort_rejected))
  const efforts =
    caps.supports_reasoning_effort === true
      ? [...new Set(strings(caps.reasoning_effort_levels))].filter((effort) => !rejected.has(effort))
      : []
  const template = typeof props.chat_template === "string" ? props.chat_template : ""
  const templateReasons = TEMPLATE_REASONING_MARKERS.some((marker) => template.includes(marker))
  return { supported: efforts.length > 0 || caps.supports_preserve_reasoning === true || templateReasons, efforts }
}

function contextFromModelRow(row: JsonObject): number | undefined {
  // Served context (meta.n_ctx) beats the training window (n_ctx_train).
  const meta = isObject(row.meta) ? row.meta : undefined
  for (const source of meta ? [meta, row] : [row]) {
    for (const key of ["n_ctx", "n_ctx_train", "context_length"]) {
      const value = positiveInt(source[key])
      if (value !== undefined) return value
    }
  }
  return undefined
}

async function getJSON(url: string, timeoutMs: number): Promise<{ status: number; body: unknown }> {
  try {
    const response = await fetch(url, { signal: AbortSignal.timeout(timeoutMs), redirect: "error" })
    return { status: response.status, body: await response.json().catch(() => undefined) }
  } catch {
    return { status: 0, body: undefined }
  }
}

/** Models served by one endpoint, or [] while it is down or still loading. */
export async function probe(baseURL: string, timeoutMs: number): Promise<ServedModel[]> {
  const root = rootURL(baseURL)
  const health = await getJSON(`${root}/health`, timeoutMs)
  if (health.status !== 200 && health.status !== 404 && health.status !== 405) return []
  const [listing, props] = await Promise.all([
    getJSON(`${trimURL(baseURL)}/models`, timeoutMs),
    getJSON(`${root}/props`, timeoutMs),
  ])
  const rows = listing.status === 200 && isObject(listing.body) && Array.isArray(listing.body.data) ? listing.body.data : []
  const propsBody = props.status === 200 && isObject(props.body) ? props.body : undefined
  const generation = propsBody && isObject(propsBody.default_generation_settings) ? propsBody.default_generation_settings : {}
  const servedContext = positiveInt(generation.n_ctx)
  const caps = propsBody && isObject(propsBody.chat_template_caps) ? propsBody.chat_template_caps : {}
  const vision = propsBody && isObject(propsBody.modalities) ? propsBody.modalities.vision === true : false
  const reasoning = reasoningFromProps(propsBody)
  const models = rows.filter(isObject).filter((row) => String(row.id ?? "").trim())
  return models.map((row) => ({
    baseURL: trimURL(baseURL),
    modelID: String(row.id).trim(),
    context: (models.length === 1 ? servedContext : undefined) ?? contextFromModelRow(row),
    input: vision ? ["text", "image"] : ["text"],
    tools: caps.supports_tool_calls !== false,
    reasoning,
  }))
}

const modelKey = (modelID: string) => basename(modelID).replace(/\.gguf$/i, "") || modelID

export function toModelInfo(served: ServedModel): ModelInfo {
  const context = served.context ?? DEFAULT_OUTPUT_LIMIT
  const port = new URL(served.baseURL).port
  return {
    id: modelKey(served.modelID),
    modelID: served.modelID,
    providerID: PROVIDER_ID,
    name: `${modelKey(served.modelID)}${port ? ` (:${port})` : ""}`,
    package: PACKAGE,
    settings: { baseURL: served.baseURL },
    ...(served.reasoning.supported ? { compatibility: { reasoningField: "reasoning_content" } } : {}),
    capabilities: { tools: served.tools, input: served.input, output: ["text"] },
    variants: served.reasoning.efforts.map((effort) => ({ id: effort, settings: { reasoningEffort: effort } })),
    time: { released: 0 },
    cost: [],
    status: "active",
    enabled: true,
    limit: { context, output: Math.min(DEFAULT_OUTPUT_LIMIT, context) },
  }
}

export async function discover(options: LocalPluginOptions): Promise<ModelInfo[]> {
  const perEndpoint = await Promise.all(options.endpoints.map((endpoint) => probe(endpoint, options.probeTimeoutMs)))
  const seen = new Set<string>()
  return perEndpoint
    .flat()
    .map(toModelInfo)
    .filter((model) => !seen.has(model.id) && Boolean(seen.add(model.id)))
}

export function providerInfo(models: readonly ModelInfo[]): ProviderInfo {
  return {
    id: PROVIDER_ID,
    name: PROVIDER_NAME,
    activation: "enabled",
    package: PACKAGE,
    settings: { baseURL: models[0]?.settings.baseURL ?? DEFAULT_ENDPOINTS[0] },
  }
}

export default {
  id: PROVIDER_ID,
  async setup(ctx: PluginContext) {
    const options = resolveOptions(ctx.options)
    const state = { models: await discover(options), refreshing: false, disposed: false }
    let published = JSON.stringify(state.models)
    await ctx.provider.transform((editor) => {
      if (!state.models.length) return
      editor.add({ info: providerInfo(state.models), models: state.models })
    })
    const timer = setInterval(async () => {
      if (state.refreshing) return
      state.refreshing = true
      try {
        const next = await discover(options)
        const signature = JSON.stringify(next)
        if (state.disposed || signature === published) return
        state.models = next
        await ctx.provider.reload()
        published = signature
      } catch {
        // keep the last published inventory; the next tick retries
      } finally {
        state.refreshing = false
      }
    }, options.refreshMs)
    timer.unref()
    return () => {
      state.disposed = true
      clearInterval(timer)
    }
  },
}
