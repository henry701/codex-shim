// OpenCode V2 plugin: a "Codex Shim" provider that lists every model the local
// codex-shim serves (GET /api/models), enriched with context and image support
// from Codex Desktop's custom_model_catalog.json. Requests go to the shim's
// Responses endpoint, which ignores credentials. Zero runtime dependencies.
import { readFileSync } from "node:fs"
import { homedir } from "node:os"
import { join } from "node:path"
import {
  type ModelInfoBase,
  type PluginContext as KitContext,
  type ProviderEditor as KitEditor,
  type ProviderInfo as KitProviderInfo,
  isObject,
  positiveInt,
  runInventory,
  DEFAULT_OUTPUT_LIMIT,
} from "../opencode-plugin-kit/index"

export { DEFAULT_OUTPUT_LIMIT }

export const PROVIDER_ID = "codex-shim"
export const PROVIDER_NAME = "Codex Shim"
export const DEFAULT_BASE_URL = "http://127.0.0.1:8765/v1"
export const PACKAGE = "@opencode/ai/providers/openai-compatible-responses"
export const DEFAULT_API_KEY = "shim-local"
export const DEFAULT_CONTEXT = 32_768
export const REFRESH_MS = 60_000
const DISCOVERY_TIMEOUT_MS = 5_000

export type ProviderInfo = KitProviderInfo
export type ModelInfo = ModelInfoBase
export type ProviderEditor = KitEditor<ModelInfo>
export type PluginContext = KitContext<ModelInfo>
export type Fetch = (url: URL, init: RequestInit) => Promise<Response>

export interface PickerRow {
  readonly slug: string
  readonly displayName: string
  readonly maxOutputTokens: number | undefined
}

interface CatalogEntry {
  readonly contextWindow: number | undefined
  readonly maxOutputTokens: number | undefined
  readonly image: boolean
}

export function endpoint(baseURL: unknown): string {
  return typeof baseURL === "string" && baseURL.trim() ? baseURL.trim().replace(/\/+$/, "") : DEFAULT_BASE_URL
}

export function apiKey(option: unknown): string {
  return typeof option === "string" ? option : DEFAULT_API_KEY
}

export const catalogPath = (): string =>
  join(process.env.CODEX_HOME || join(homedir(), ".codex"), "custom_model_catalog.json")

/** `undefined` when the payload is not a list of `{slug, display_name}` rows. */
export function parsePickerRows(body: unknown): PickerRow[] | undefined {
  if (!Array.isArray(body)) return undefined
  const rows: PickerRow[] = []
  for (const row of body as unknown[]) {
    if (!isObject(row) || typeof row.slug !== "string" || !row.slug || typeof row.display_name !== "string") return undefined
    rows.push({ slug: row.slug, displayName: row.display_name, maxOutputTokens: positiveInt(row.max_output_tokens) })
  }
  return rows
}

export function parseCatalog(body: unknown): Map<string, CatalogEntry> {
  const entries = new Map<string, CatalogEntry>()
  const models: readonly unknown[] = isObject(body) && Array.isArray(body.models) ? body.models : []
  for (const model of models) {
    if (!isObject(model) || typeof model.slug !== "string") continue
    const modalities: readonly unknown[] = Array.isArray(model.input_modalities) ? model.input_modalities : []
    entries.set(model.slug, {
      contextWindow: positiveInt(model.context_window),
      maxOutputTokens: positiveInt(model.max_output_tokens),
      image: modalities.includes("image"),
    })
  }
  return entries
}

function readCatalog(path: string): Map<string, CatalogEntry> {
  try {
    return parseCatalog(JSON.parse(readFileSync(path, "utf8")) as unknown)
  } catch {
    return new Map()
  }
}

export function toModelInfo(row: PickerRow, entry: CatalogEntry | undefined): ModelInfo {
  const context = entry?.contextWindow ?? DEFAULT_CONTEXT
  const output = row.maxOutputTokens ?? entry?.maxOutputTokens ?? DEFAULT_OUTPUT_LIMIT
  return {
    id: row.slug,
    modelID: row.slug,
    providerID: PROVIDER_ID,
    name: row.displayName || row.slug,
    capabilities: { tools: true, input: entry?.image ? ["text", "image"] : ["text"], output: ["text"] },
    variants: [],
    time: { released: 0 },
    cost: [],
    status: "active",
    enabled: true,
    limit: { context, output: Math.min(output, context) },
  }
}

/** Models the shim serves, sorted by slug; `undefined` while the shim is unreachable or answers garbage. */
export async function discover(
  baseURL: string,
  fetcher: Fetch = fetch,
  path: string = catalogPath(),
): Promise<ModelInfo[] | undefined> {
  const response = await fetcher(new URL("/api/models", baseURL), {
    signal: AbortSignal.timeout(DISCOVERY_TIMEOUT_MS),
    redirect: "error",
  }).catch(() => undefined)
  if (!response?.ok) return undefined
  const rows = parsePickerRows(await response.json().catch(() => undefined))
  if (!rows) return undefined
  const catalog = readCatalog(path)
  return rows
    .sort((a, b) => a.slug.localeCompare(b.slug))
    .map((row) => toModelInfo(row, catalog.get(row.slug)))
}

export function providerInfo(baseURL: string, key: string): ProviderInfo {
  return { id: PROVIDER_ID, name: PROVIDER_NAME, activation: "enabled", package: PACKAGE, settings: { baseURL, apiKey: key } }
}

export default {
  id: PROVIDER_ID,
  setup(ctx: PluginContext) {
    const baseURL = endpoint(ctx.options.baseURL)
    const info = providerInfo(baseURL, apiKey(ctx.options.apiKey))
    return runInventory(ctx, {
      discover: () => discover(baseURL),
      refreshMs: REFRESH_MS,
      publish: (models, editor) => editor.add({ info, models }),
    })
  },
}
