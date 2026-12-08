import { afterEach, beforeEach, describe, expect, jest, spyOn, test } from "bun:test"
import { mkdtempSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import plugin, {
  DEFAULT_API_KEY,
  DEFAULT_BASE_URL,
  DEFAULT_CONTEXT,
  DEFAULT_OUTPUT_LIMIT,
  PACKAGE,
  REFRESH_MS,
  type Fetch,
  type ModelInfo,
  type PluginContext,
  type ProviderEditor,
  type ProviderInfo,
  apiKey,
  discover,
  endpoint,
  parseCatalog,
  parsePickerRows,
} from "./index"

const BASE = "http://127.0.0.1:8765/v1"
const rows = (...slugs: string[]) => slugs.map((slug) => ({ slug, display_name: slug.toUpperCase() }))
const json = (body: unknown, status = 200): Response => Response.json(body, { status })
const respond = (body: unknown, status = 200): Fetch => async () => json(body, status)

let home: string
let catalog: string
let savedHome: string | undefined
beforeEach(() => {
  home = mkdtempSync(join(tmpdir(), "codex-shim-plugin-"))
  catalog = join(home, "custom_model_catalog.json")
  savedHome = process.env.CODEX_HOME
  process.env.CODEX_HOME = home
})
afterEach(() => {
  if (savedHome === undefined) delete process.env.CODEX_HOME
  else process.env.CODEX_HOME = savedHome
  rmSync(home, { recursive: true, force: true })
  jest.restoreAllMocks()
  jest.useRealTimers()
})

describe("options", () => {
  test("apiKey defaults to shim-local, an apiKey option overrides", () => {
    expect(DEFAULT_API_KEY).toBe("shim-local")
    expect(apiKey(undefined)).toBe("shim-local")
    expect(apiKey(42)).toBe("shim-local")
    expect(apiKey("secret")).toBe("secret")
    expect(apiKey("")).toBe("")
  })

  test("baseURL: trailing slash stripped, default when unset or blank", () => {
    expect(endpoint("http://h:1/v1/")).toBe("http://h:1/v1")
    expect(endpoint("http://h:1/v1//")).toBe("http://h:1/v1")
    expect(endpoint("http://h:1/v1")).toBe("http://h:1/v1")
    expect(endpoint(undefined)).toBe(DEFAULT_BASE_URL)
    expect(endpoint(7)).toBe(DEFAULT_BASE_URL)
    expect(endpoint("  ")).toBe(DEFAULT_BASE_URL)
  })
})

describe("payload parsing", () => {
  test("picker rows must all be {slug, display_name}", () => {
    expect(parsePickerRows(rows("a", "b"))).toEqual([
      { slug: "a", displayName: "A", maxOutputTokens: undefined },
      { slug: "b", displayName: "B", maxOutputTokens: undefined },
    ])
    expect(parsePickerRows([])).toEqual([])
    expect(parsePickerRows({ models: [] })).toBeUndefined()
    expect(parsePickerRows([{ slug: "", display_name: "x" }])).toBeUndefined()
    expect(parsePickerRows([{ slug: "a" }])).toBeUndefined()
    expect(parsePickerRows([...rows("a"), null])).toBeUndefined()
  })

  test("catalog tolerates junk entries and bad context windows", () => {
    const parsed = parseCatalog({
      models: [{ slug: "a", context_window: 1000, input_modalities: ["text", "image"] }, { slug: "b", context_window: -5 }, 7, { nope: 1 }],
    })
    expect([...parsed]).toEqual([
      ["a", { contextWindow: 1000, maxOutputTokens: undefined, image: true }],
      ["b", { contextWindow: undefined, maxOutputTokens: undefined, image: false }],
    ])
    expect(parseCatalog("junk").size).toBe(0)
    expect(parseCatalog({ models: "x" }).size).toBe(0)
  })
})

describe("discover", () => {
  test("requests /api/models on the origin with a timeout and no redirects", async () => {
    let seen: { url: string; init: RequestInit } | undefined
    const fetcher: Fetch = async (url, init) => {
      seen = { url: url.toString(), init }
      return json([])
    }
    await discover("http://h:9/v1", fetcher, catalog)
    expect(seen?.url).toBe("http://h:9/api/models")
    expect(seen?.init.redirect).toBe("error")
    expect(seen?.init.signal).toBeInstanceOf(AbortSignal)
  })

  test("merges picker rows with the desktop catalog, sorted by slug", async () => {
    writeFileSync(
      catalog,
      JSON.stringify({
        models: [
          { slug: "zeta", context_window: 400_000, input_modalities: ["text", "image"] },
          { slug: "alpha", context_window: 4096, input_modalities: ["text"] },
        ],
      }),
    )
    const found = await discover(BASE, respond(rows("zeta", "mid", "alpha")), catalog)
    expect(found?.map((model) => model.id)).toEqual(["alpha", "mid", "zeta"])
    const [alpha, mid, zeta] = found as [ModelInfo, ModelInfo, ModelInfo]
    expect(alpha).toMatchObject({
      modelID: "alpha",
      providerID: "codex-shim",
      name: "ALPHA",
      capabilities: { tools: true, input: ["text"], output: ["text"] },
      limit: { context: 4096, output: 4096 },
      variants: [],
      enabled: true,
      status: "active",
    })
    expect(zeta).toMatchObject({ capabilities: { input: ["text", "image"] }, limit: { context: 400_000, output: DEFAULT_OUTPUT_LIMIT } })
    expect(mid).toMatchObject({ capabilities: { input: ["text"] }, limit: { context: DEFAULT_CONTEXT, output: DEFAULT_OUTPUT_LIMIT } })
  })

  test("defaults apply without a catalog file or CODEX_HOME catalog entry", async () => {
    const [model] = (await discover(BASE, respond(rows("solo")), catalog)) ?? []
    expect(model?.limit).toEqual({ context: DEFAULT_CONTEXT, output: DEFAULT_OUTPUT_LIMIT })
    expect(model?.capabilities.input).toEqual(["text"])
    writeFileSync(catalog, "{not json")
    expect((await discover(BASE, respond(rows("solo")), catalog))?.[0]?.limit.context).toBe(DEFAULT_CONTEXT)
  })

  test("catalog path follows CODEX_HOME by default", async () => {
    writeFileSync(catalog, JSON.stringify({ models: [{ slug: "solo", context_window: 9000 }] }))
    expect((await discover(BASE, respond(rows("solo"))))?.[0]?.limit.context).toBe(9000)
  })

  test("display_name falls back to the slug", async () => {
    const [model] = (await discover(BASE, respond([{ slug: "x", display_name: "" }]), catalog)) ?? []
    expect(model?.name).toBe("x")
  })

  test("failures yield undefined; an empty list yields []", async () => {
    expect(await discover(BASE, async () => Promise.reject(new Error("down")), catalog)).toBeUndefined()
    expect(await discover(BASE, respond(rows("a"), 503), catalog)).toBeUndefined()
    expect(await discover(BASE, respond({ not: "rows" }), catalog)).toBeUndefined()
    expect(await discover(BASE, async () => new Response("not json"), catalog)).toBeUndefined()
    expect(await discover(BASE, respond([]), catalog)).toEqual([])
  })
})

interface Harness {
  readonly ctx: PluginContext
  readonly added: { info: ProviderInfo; models: readonly ModelInfo[] }[]
  readonly reloads: () => number
  readonly publish: () => void
}

function harness(options: Record<string, unknown> = {}): Harness {
  const transforms: ((editor: ProviderEditor) => void)[] = []
  const added: Harness["added"] = []
  let reloads = 0
  const editor: ProviderEditor = { add: (input) => void added.push(input) }
  return {
    ctx: {
      options,
      provider: { transform: (edit) => void transforms.push(edit), reload: async () => void reloads++ },
    },
    added,
    reloads: () => reloads,
    publish: () => {
      added.length = 0
      transforms.at(-1)?.(editor)
    },
  }
}

const mockShim = (initial: unknown, status = 200) => {
  const state = { body: initial, status }
  const spy = spyOn(globalThis, "fetch").mockImplementation((async () => json(state.body, state.status)) as unknown as typeof fetch)
  return { state, spy }
}

describe("output limit", () => {
  test("defaults to the shared 32768, no longer capped at 8192", () => {
    expect(DEFAULT_OUTPUT_LIMIT).toBe(32_768)
  })

  test("uses the model's own max_output_tokens from the picker row or the catalog", async () => {
    writeFileSync(catalog, JSON.stringify({ models: [{ slug: "cat", max_output_tokens: 16_384 }] }))
    const found = await discover(BASE, respond([{ slug: "row", display_name: "Row", max_output_tokens: 2048 }, ...rows("cat", "none")]), catalog)
    expect(found?.map((model) => [model.id, model.limit.output])).toEqual([
      ["cat", 16_384],
      ["none", 32_768],
      ["row", 2048],
    ])
  })

  test("the picker row wins over the catalog; invalid values are ignored; output never exceeds context", async () => {
    writeFileSync(
      catalog,
      JSON.stringify({
        models: [
          { slug: "both", max_output_tokens: 16_384 },
          { slug: "bad", max_output_tokens: -1 },
          { slug: "small", context_window: 4096, max_output_tokens: 20_000 },
        ],
      }),
    )
    const found = await discover(BASE, respond([{ slug: "both", display_name: "Both", max_output_tokens: 1024 }, ...rows("bad", "small")]), catalog)
    expect(found?.map((model) => [model.id, model.limit.context, model.limit.output])).toEqual([
      ["bad", DEFAULT_CONTEXT, 32_768],
      ["both", DEFAULT_CONTEXT, 1024],
      ["small", 4096, 4096],
    ])
  })
})

describe("plugin lifecycle", () => {
  test("publishes the provider with the default apiKey and normalized baseURL", async () => {
    const { spy } = mockShim(rows("gpt-x"))
    const h = harness({ baseURL: "http://127.0.0.1:9999/v1/" })
    const dispose = await plugin.setup(h.ctx)
    h.publish()
    expect(h.added).toHaveLength(1)
    expect(h.added[0]?.info).toEqual({
      id: "codex-shim",
      name: "Codex Shim",
      activation: "enabled",
      package: PACKAGE,
      settings: { baseURL: "http://127.0.0.1:9999/v1", apiKey: "shim-local" },
    })
    expect(h.added[0]?.models.map((model) => model.id)).toEqual(["gpt-x"])
    expect(String(spy.mock.calls[0]?.[0])).toBe("http://127.0.0.1:9999/api/models")
    dispose()
  })

  test("an apiKey option overrides the dummy key; baseURL defaults when unset", async () => {
    mockShim(rows("gpt-x"))
    const h = harness({ apiKey: "real-key" })
    const dispose = await plugin.setup(h.ctx)
    h.publish()
    expect(h.added[0]?.info.settings).toEqual({ baseURL: DEFAULT_BASE_URL, apiKey: "real-key" })
    dispose()
  })

  test("no provider is added when discovery fails or returns nothing", async () => {
    const down = spyOn(globalThis, "fetch").mockRejectedValue(new Error("down"))
    const failed = harness()
    ;(await plugin.setup(failed.ctx))()
    failed.publish()
    expect(failed.added).toEqual([])
    down.mockRestore()

    mockShim([])
    const empty = harness()
    ;(await plugin.setup(empty.ctx))()
    empty.publish()
    expect(empty.added).toEqual([])
  })

  test("the 60s refresh reloads only when the inventory signature changes", async () => {
    jest.useFakeTimers()
    const shim = mockShim(rows("a"))
    const h = harness()
    const dispose = await plugin.setup(h.ctx)
    const tick = async () => {
      jest.advanceTimersByTime(REFRESH_MS)
      for (let i = 0; i < 10; i++) await Promise.resolve()
    }

    await tick()
    expect(h.reloads()).toBe(0)

    shim.state.body = rows("a", "b")
    await tick()
    expect(h.reloads()).toBe(1)
    h.publish()
    expect(h.added[0]?.models.map((model) => model.id)).toEqual(["a", "b"])

    await tick()
    expect(h.reloads()).toBe(1)

    shim.state.status = 500
    await tick()
    expect(h.reloads()).toBe(1)

    shim.state.status = 200
    shim.state.body = rows("b")
    await tick()
    expect(h.reloads()).toBe(2)

    dispose()
    shim.state.body = rows("c")
    await tick()
    expect(h.reloads()).toBe(2)
  })
})
