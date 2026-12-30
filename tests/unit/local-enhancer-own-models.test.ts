import { mkdtempSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { LocalEnhancerServer } from '../../src/main/local-enhancer-server'
import { defaultConfig, LOCAL_ENHANCER_LABEL, LOCAL_ENHANCER_PROVIDER_ID } from '@shared/config'
import type { Message } from '@shared/models'
import { LOCAL_ENHANCER_OWN_FILE_SENTENCES } from '@shared/local-enhancer-own-files'
import {
  localEnhancerModelFacts,
  localEnhancerRequestProblem,
  setLocalEnhancerCatalogInUse,
  setLocalEnhancerOwnFilesInUse
} from '../../src/main/local-enhancer-models'
import type { LocalEnhancerOwnConfirmed, LocalEnhancerOwnFileView } from '../../src/main/local-enhancer-own-files'
import { ApiClient, LOCAL_ENHANCER_NO_PICTURES, LOCAL_ENHANCER_NO_VIDEO, type LocalEnhancerOptions } from '../../src/main/providers/api-client'
import { bundledLocalEnhancerCatalog } from './local-enhancer-test-catalog'

/**
 * the user's own GGUF files across the app — what every MAIN reader of a model reads of them (the
 * pickers' list and the prompt writer's requests).
 */

const SEES = 'own:0123456789abcdef'
const TEXT = 'own:fedcba9876543210'
const GONE = 'own:00000000000000aa'

function view(id: string, overrides: Partial<LocalEnhancerOwnFileView> = {}): LocalEnhancerOwnFileView {
  return {
    id,
    name: id === SEES ? 'Gemma 3 Vision (mine)' : 'Plain Writer 7B',
    fileName: id === SEES ? 'gemma3-vision.gguf' : 'plain-writer.gguf',
    folderId: '0123456789abcdef',
    folderKind: 'added',
    bytes: 2_000_000_000,
    parts: 1,
    architecture: 'gemma3',
    quantisation: 'Q4_K_M',
    trainedContext: 131_072,
    contextLength: 32_768,
    projector: id === SEES,
    pairing: id === SEES ? 'paired' : 'none',
    thinkingSwitch: id === TEXT,
    confirmed: null,
    ...overrides
  } as LocalEnhancerOwnFileView
}

/** A stand-in for MAIN's own files' list: two files, either of which may be confirmed by its server. */
function ownList(confirmed: Partial<Record<string, LocalEnhancerOwnConfirmed>> = {}, problems: Partial<Record<string, string>> = {}) {
  const files = new Map([SEES, TEXT].map((id) => [id, view(id, { confirmed: confirmed[id] ?? null })]))
  return {
    listed: (id: string) =>
      files.has(id) ? { id, name: files.get(id)!.name, modelPath: 'x', projectorPath: id === SEES ? 'y' : null, contextLength: 32_768 } : null,
    model: (id: string) => files.get(id) ?? null,
    models: () => [...files.values()],
    current: () => Promise.resolve(),
    prepare: (id: string) =>
      Promise.resolve(
        problems[id] !== undefined
          ? { ok: false as const, problem: problems[id] }
          : files.has(id)
            ? { ok: true as const, launch: { id, name: files.get(id)!.name, modelPath: 'x', projectorPath: null, contextLength: 32_768 } }
            : { ok: false as const, problem: LOCAL_ENHANCER_OWN_FILE_SENTENCES.gone }
      )
  }
}

const VISION: LocalEnhancerOwnConfirmed = { contextLength: 32_768, vision: true, audio: false, picturesOff: false }
const TEXT_ONLY: LocalEnhancerOwnConfirmed = { contextLength: 16_384, vision: false, audio: false, picturesOff: false }

afterEach(() => {
  setLocalEnhancerOwnFilesInUse(null)
  setLocalEnhancerCatalogInUse(null)
})

describe('an own file’s capabilities', () => {
  it('sees pictures only once its server confirmed vision, and with a projector', () => {
    setLocalEnhancerOwnFilesInUse(ownList())
    // Before it was loaded: the header's pairing alone claims nothing.
    expect(localEnhancerModelFacts(SEES)).toMatchObject({ label: 'Gemma 3 Vision (mine)', supportsImage: false, supportsVideo: false, contextLength: 32_768 })

    setLocalEnhancerOwnFilesInUse(ownList({ [SEES]: VISION, [TEXT]: { ...VISION, contextLength: 8_192 } }))
    expect(localEnhancerModelFacts(SEES)).toMatchObject({ supportsImage: true, supportsVideo: true, contextLength: 32_768 })
    // A file with no projector never sees, whatever the server says.
    expect(localEnhancerModelFacts(TEXT)).toMatchObject({ supportsImage: false, supportsVideo: false, contextLength: 8_192 })
  })

  it('runs text-only once the server refused its projector', () => {
    setLocalEnhancerOwnFilesInUse(ownList({ [SEES]: { ...VISION, vision: false, picturesOff: true } }))
    expect(localEnhancerModelFacts(SEES)).toMatchObject({ supportsImage: false, supportsVideo: false })
  })

  it('has a thinking switch only by the measured rule, and never thinks on its own', () => {
    setLocalEnhancerOwnFilesInUse(ownList())
    expect(localEnhancerModelFacts(TEXT)).toMatchObject({ supportsThinking: false, supportsThinkingToggle: true })
    expect(localEnhancerModelFacts(SEES)).toMatchObject({ supportsThinking: false, supportsThinkingToggle: false })
  })

  it('knows no own file MAIN does not list, and leaves the catalogue’s answers as they were', () => {
    setLocalEnhancerOwnFilesInUse(ownList())
    expect(localEnhancerModelFacts(GONE)).toBeNull()
    setLocalEnhancerCatalogInUse(bundledLocalEnhancerCatalog())
    expect(localEnhancerModelFacts('gemma4_e4b')).toMatchObject({ supportsImage: true, contextLength: 131_072 })
    // A list that answers ids alone (an older stand-in) knows no own model.
    setLocalEnhancerOwnFilesInUse({ listed: ownList().listed })
    expect(localEnhancerModelFacts(SEES)).toBeNull()
  })
})

// ── The prompt writer's requests ─────────────────────────────────────────────

const SERVER: LocalEnhancerServer = { baseUrl: 'http://127.0.0.1:47124', apiKey: 'launch-key' }

function userMessage(content: string): Message {
  return { id: 'u1', role: 'user', content, displayContent: content } as Message
}

async function send(
  model: string,
  options: { thinking?: boolean; image?: boolean; video?: boolean; server?: LocalEnhancerServer | null } = {}
): Promise<{ body: Record<string, unknown> } | { refusal: string }> {
  let sent: string | null = null
  const fetchImpl = ((_input: string | URL | Request, init?: RequestInit) => {
    sent = String(init?.body ?? '')
    return Promise.resolve(new Response(JSON.stringify({ choices: [{ message: { content: 'ok' } }] }), { status: 200 }))
  }) as typeof fetch
  const dir = mkdtempSync(join(tmpdir(), 'apa-own-'))
  const picture = join(dir, 'picture.jpg')
  writeFileSync(picture, Buffer.from([0xff, 0xd8, 0x01, 0xff, 0xd9]))
  const localEnhancer: LocalEnhancerOptions = {
    server: options.server === undefined ? SERVER : options.server,
    ensureServer: () => Promise.resolve(options.server === undefined ? SERVER : options.server),
    generationOutputType: 'image',
    autoMode: true,
    customSystemPrompt: '',
    extractFrames: () => Promise.resolve([picture])
  }
  const client = new ApiClient({
    provider: LOCAL_ENHANCER_PROVIDER_ID,
    baseUrl: 'http://127.0.0.1:7860',
    providerConfig: {
      ...defaultConfig().providers[LOCAL_ENHANCER_PROVIDER_ID]!,
      selected_models: [model],
      local_enhancer_thinking: options.thinking ?? false
    },
    fetchImpl,
    localEnhancer
  })
  try {
    for await (const chunk of client.streamChat({
      model,
      messages: [userMessage('a lighthouse at dusk')],
      ...(options.image === true ? { imagePaths: [picture] } : {}),
      ...(options.video === true ? { videoPaths: [join(dir, 'clip.mp4')] } : {})
    })) {
      void chunk
    }
  } catch (error) {
    return { refusal: error instanceof Error ? error.message : String(error) }
  }
  if (sent === null) return { refusal: 'nothing was sent' }
  return { body: JSON.parse(sent) as Record<string, unknown> }
}

describe('an own file’s requests', () => {
  it('carries no thinking field without the switch, and the switch, on or off, with it', async () => {
    setLocalEnhancerOwnFilesInUse(ownList({ [SEES]: VISION, [TEXT]: TEXT_ONLY }))
    const plain = await send(SEES, { thinking: true })
    expect('body' in plain && plain.body).toBeTruthy()
    if (!('body' in plain)) return
    expect(plain.body).not.toHaveProperty('chat_template_kwargs')
    expect(plain.body).not.toHaveProperty('reasoning_budget')

    const off = await send(TEXT, { thinking: false })
    if (!('body' in off)) throw new Error(off.refusal)
    expect(off.body['chat_template_kwargs']).toEqual({ enable_thinking: false })
    expect(off.body['reasoning_budget']).toBe(0)
    const on = await send(TEXT, { thinking: true })
    if (!('body' in on)) throw new Error(on.refusal)
    expect(on.body['chat_template_kwargs']).toEqual({ enable_thinking: true })
    expect(on.body).not.toHaveProperty('reasoning_budget')
  })

  it('sends a picture to a file whose server confirmed vision, and refuses one to a file that does not see', async () => {
    setLocalEnhancerOwnFilesInUse(ownList({ [SEES]: VISION, [TEXT]: TEXT_ONLY }))
    const seen = await send(SEES, { image: true })
    if (!('body' in seen)) throw new Error(seen.refusal)
    expect(JSON.stringify(seen.body['messages'])).toContain('image_url')
    expect(await send(TEXT, { image: true })).toEqual({ refusal: LOCAL_ENHANCER_NO_PICTURES })
  })

  it('never says a file with a projector takes no pictures while another model’s server is the one running', async () => {
    // Not loaded this session (`confirmed` null): the server that is up is another model's, used as it is.
    setLocalEnhancerOwnFilesInUse(ownList())
    const sent = await send(SEES, { image: true })
    if (!('body' in sent)) throw new Error(sent.refusal)
    expect(JSON.stringify(sent.body['messages'])).toContain('image_url')
    // What is known stays refused: no projector, loaded or not, and a projector its server would not take.
    expect(await send(TEXT, { image: true })).toEqual({ refusal: LOCAL_ENHANCER_NO_PICTURES })
    setLocalEnhancerOwnFilesInUse(ownList({ [SEES]: { ...VISION, vision: false, picturesOff: true } }))
    expect(await send(SEES, { image: true })).toEqual({ refusal: LOCAL_ENHANCER_NO_PICTURES })
  })

  it('refuses a video to a file that does not see in words that name no model, and takes one that does', async () => {
    setLocalEnhancerOwnFilesInUse(ownList({ [SEES]: VISION, [TEXT]: TEXT_ONLY }))
    expect(await send(TEXT, { video: true })).toEqual({ refusal: LOCAL_ENHANCER_NO_VIDEO })
    expect(LOCAL_ENHANCER_NO_VIDEO).not.toMatch(/Qwen|Gemma/u)
    expect(LOCAL_ENHANCER_NO_VIDEO).toContain(`${LOCAL_ENHANCER_LABEL} models`)
    const video = await send(SEES, { video: true })
    expect('body' in video).toBe(true)
  })

  it('says a file gone or changed since it was listed in the app’s words, not "not running"', async () => {
    const changed = LOCAL_ENHANCER_OWN_FILE_SENTENCES.changed('Gemma 3 Vision (mine)')
    setLocalEnhancerOwnFilesInUse(ownList({}, { [SEES]: changed }))
    expect(await send(SEES, { server: null })).toEqual({ refusal: changed })
    expect(await send(GONE, { server: null })).toEqual({ refusal: LOCAL_ENHANCER_OWN_FILE_SENTENCES.gone })
    expect(await localEnhancerRequestProblem('gemma4_e4b')).toBeNull()
    // A catalogue model with no server keeps today's sentence.
    expect(await send('gemma4_e4b', { server: null })).toEqual({ refusal: `${LOCAL_ENHANCER_LABEL} is not running. Load a model first.` })
  })
})
