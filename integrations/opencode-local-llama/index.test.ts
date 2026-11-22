import { afterEach, describe, expect, test } from "bun:test"
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import plugin, {
  DEFAULT_ENDPOINTS,
  PACKAGE,
  type ModelInfo,
  type PluginContext,
  type ProviderEditor,
  type ProviderInfo,
  discover,
  probe,
  reasoningFromProps,
  resolveOptions,
} from "./index"

// Same payloads the codex-shim Python suite replays (recorded from Inkling 2 Mini).
const FIXTURES = join(import.meta.dir, "..", "..", "tests", "fixtures", "llama_server")
const fixture = (name: string): unknown => JSON.parse(readFileSync(join(FIXTURES, name), "utf8"))
const INKLING_ID = "/models/Inkling-2-Mini-UD-IQ3_XXS.gguf"
const INKLING_EFFORTS = ["minimal", "low", "medium", "high", "max"]

interface FakeState {
  health: number
  props: number
  models: unknown
}

const servers: { stop(force?: boolean): void }[] = []
afterEach(() => {
  for (const server of servers.splice(0)) server.stop(true)
})

function fakeLlama(state: Partial<FakeState> = {}) {
  const live: FakeState = { health: 200, props: 200, models: fixture("inkling2-mini-models.json"), ...state }
  const server = Bun.serve({
    port: 0,
    hostname: "127.0.0.1",
    fetch(request) {
      const path = new URL(request.url).pathname
      if (path === "/health") return Response.json({ status: live.health === 200 ? "ok" : "loading" }, { status: live.health })
      if (path === "/v1/models") return Response.json(live.models)
      if (path === "/props") return Response.json(fixture("inkling2-mini-props.json"), { status: live.props })
      return Response.json({ error: "not found" }, { status: 404 })
    },
  })
  servers.push(server)
  return { state: live, baseURL: `http://127.0.0.1:${server.port}/v1`, port: server.port }
}

function closedURL(): string {
  const server = Bun.serve({ port: 0, hostname: "127.0.0.1", fetch: () => new Response("") })
  const url = `http://127.0.0.1:${server.port}/v1`
  server.stop(true)
  return url
}

const options = (...endpoints: string[]) => ({ endpoints, probeTimeoutMs: 500, refreshMs: 15_000 })

describe("payload parsing", () => {
  test("reasoning from recorded props", () => {
    expect(reasoningFromProps(fixture("inkling2-mini-props.json"))).toEqual({ supported: true, efforts: INKLING_EFFORTS })
  })

  test("rejected efforts dropped, template fallback, junk tolerated", () => {
    const caps = { supports_reasoning_effort: true, reasoning_effort_levels: ["low", "high", "low"], reasoning_effort_rejected: ["high"] }
    expect(reasoningFromProps({ chat_template_caps: caps }).efforts).toEqual(["low"])
    expect(reasoningFromProps({ chat_template: "{% if enable_thinking %}" })).toEqual({ supported: true, efforts: [] })
    expect(reasoningFromProps({ chat_template: "{{ content }}" })).toEqual({ supported: false, efforts: [] })
    expect(reasoningFromProps(null)).toEqual({ supported: false, efforts: [] })
  })
})

describe("options", () => {
  const dir = mkdtempSync(join(tmpdir(), "local-llama-"))
  const settings = join(dir, "models.json")

  test("defaults when nothing configured", () => {
    expect(resolveOptions({ shimSettings: join(dir, "missing.json") }).endpoints).toEqual([...DEFAULT_ENDPOINTS])
  })

  test("follows codex-shim local_servers, explicit options win", () => {
    writeFileSync(settings, JSON.stringify({ local_servers: { endpoints: ["http://127.0.0.1:9/v1/", { base_url: "http://10.0.0.2:8080/v1" }] } }))
    expect(resolveOptions({ shimSettings: settings }).endpoints).toEqual(["http://127.0.0.1:9/v1", "http://10.0.0.2:8080/v1"])
    expect(resolveOptions({ shimSettings: settings, endpoints: ["http://h:1/v1"], refreshMs: 50 })).toEqual({
      endpoints: ["http://h:1/v1"],
      probeTimeoutMs: 500,
      refreshMs: 50,
    })
    writeFileSync(settings, JSON.stringify({ local_servers: false }))
    expect(resolveOptions({ shimSettings: settings }).endpoints).toEqual([])
    writeFileSync(settings, "{not json")
    expect(resolveOptions({ shimSettings: settings }).endpoints).toEqual([...DEFAULT_ENDPOINTS])
  })
})

describe("probing a fake llama-server", () => {
  test("live server yields served id, context, efforts", async () => {
    const server = fakeLlama()
    const [model] = await discover(options(server.baseURL, closedURL()))
    expect(model).toMatchObject({
      id: "Inkling-2-Mini-UD-IQ3_XXS",
      modelID: INKLING_ID,
      providerID: "local",
      name: `Inkling-2-Mini-UD-IQ3_XXS (:${server.port})`,
      package: PACKAGE,
      settings: { baseURL: server.baseURL },
      compatibility: { reasoningField: "reasoning_content" },
      capabilities: { tools: true, input: ["text"], output: ["text"] },
      limit: { context: 92160, output: 32768 },
    })
    expect(model?.variants).toEqual(INKLING_EFFORTS.map((effort) => ({ id: effort, settings: { reasoningEffort: effort } })))
  })

  test("loading or stopped server is hidden; missing props falls back to meta.n_ctx", async () => {
    const server = fakeLlama({ health: 503 })
    expect(await probe(server.baseURL, 500)).toEqual([])
    server.state.health = 200
    server.state.props = 404
    const [served] = await probe(server.baseURL, 500)
    expect(served?.context).toBe(92160)
    expect(served?.reasoning).toEqual({ supported: false, efforts: [] })
  })

  test("closed ports resolve fast", async () => {
    const started = performance.now()
    expect(await discover(options(closedURL(), closedURL(), closedURL()))).toEqual([])
    expect(performance.now() - started).toBeLessThan(500)
  })

  test("router mode lists every model and dedupes ids across endpoints", async () => {
    const models = { data: [{ id: "alpha.gguf", meta: { n_ctx: 8192 } }, { id: "beta.gguf", meta: { n_ctx_train: 4096 } }] }
    const first = fakeLlama({ models })
    const second = fakeLlama({ models })
    const found = await discover(options(first.baseURL, second.baseURL))
    expect(found.map((model) => [model.id, model.limit.context])).toEqual([
      ["alpha", 8192],
      ["beta", 4096],
    ])
  })
})

describe("plugin lifecycle", () => {
  test("adds the provider only while a server is up and reloads on change", async () => {
    const server = fakeLlama()
    const transforms: ((editor: ProviderEditor) => void)[] = []
    let reloads = 0
    const ctx: PluginContext = {
      options: { endpoints: [server.baseURL], refreshMs: 20 },
      provider: {
        transform: (edit) => void transforms.push(edit),
        reload: async () => void reloads++,
      },
    }
    const added: { info: ProviderInfo; models: readonly ModelInfo[] }[] = []
    const editor: ProviderEditor = { add: (input) => void added.push(input) }
    const dispose = await plugin.setup(ctx)
    transforms[0]?.(editor)
    expect(added.map((entry) => [entry.info.id, entry.models.map((model) => model.id)])).toEqual([
      ["local", ["Inkling-2-Mini-UD-IQ3_XXS"]],
    ])

    server.state.health = 503
    for (let i = 0; i < 50 && reloads === 0; i++) await Bun.sleep(20)
    expect(reloads).toBe(1)
    added.length = 0
    transforms[0]?.(editor)
    expect(added).toEqual([])
    dispose()
  })
})
