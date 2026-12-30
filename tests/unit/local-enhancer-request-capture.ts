import { mkdtempSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { defaultConfig, type AppConfig } from '@shared/config'
import type { Message } from '@shared/models'
import { ApiClient, type LocalEnhancerOptions } from '../../src/main/providers/api-client'

/**
 * the request bodies Built-in AI · Text's seven models are sent, captured from the code as it was before
 * the model id was opened (`tests/fixtures/local-enhancer/request-bodies.json`), so the catalogue's version of each
 * model can be held to sending them byte for byte.
 *
 * Every body is the exact string handed to `fetch`. A Chat request is a text message (thinking off, and on where the
 * model has a thinking control); a Bulk Analysis request is a video analysed for an image prompt (Bulk Analysis's
 * `generationOutputType: 'image'`), with two fixed frames.
 */

export const SEVEN_IDS = [
  'llama_joycaption_beta_one',
  'qwen35_4b_abliterated',
  'qwen35_9b_abliterated',
  'gemma4_e4b',
  'gemma4_26b_a4b',
  'gemma4_e4b_uncensored',
  'gemma4_26b_a4b_uncensored'
] as const

export type CapturedRequest =
  | { readonly url: string; readonly body: string; readonly frames: { maxFrames: number; fps: number } | null }
  | { readonly refusal: string }

export interface CapturedModel {
  readonly chat: CapturedRequest
  readonly chatThinking: CapturedRequest
  readonly bulkVideo: CapturedRequest
}

const SERVER = 'http://127.0.0.1:47123'

function providerConfig(thinking: boolean): AppConfig['providers'][string] {
  return {
    ...defaultConfig().providers['local_enhancer']!,
    local_enhancer_thinking: thinking,
    local_enhancer_seed: 7,
    local_enhancer_max_new_tokens: 900,
    local_enhancer_temperature: 0.5,
    local_enhancer_top_p: 0.8,
    local_enhancer_video_fps: 2
  }
}

function userMessage(content: string): Message {
  return { id: 'u1', role: 'user', content, displayContent: content } as Message
}

async function capture(
  model: string,
  options: { thinking: boolean; video: boolean }
): Promise<CapturedRequest> {
  let sent: { url: string; body: string } | null = null
  let frames: { maxFrames: number; fps: number } | null = null
  const fetchImpl = ((input: string | URL | Request, init?: RequestInit) => {
    sent = { url: String(input), body: String(init?.body ?? '') }
    return Promise.resolve(
      new Response(JSON.stringify({ choices: [{ message: { content: 'ok' } }] }), {
        status: 200,
        headers: { 'content-type': 'application/json' }
      })
    )
  }) as typeof fetch
  const localEnhancer: LocalEnhancerOptions = {
    server: { baseUrl: SERVER, apiKey: 'launch-key' },
    generationOutputType: options.video ? 'image' : 'video',
    autoMode: true,
    customSystemPrompt: '',
    extractFrames: (_path, asked) => {
      frames = { maxFrames: asked.maxFrames, fps: asked.fps }
      const dir = mkdtempSync(join(tmpdir(), 'apa-frames-'))
      return Promise.resolve(
        ['frame_0001.jpg', 'frame_0002.jpg'].map((name, index) => {
          const path = join(dir, name)
          writeFileSync(path, Buffer.from([0xff, 0xd8, index, 0xff, 0xd9]))
          return path
        })
      )
    }
  }
  const client = new ApiClient({
    provider: 'local_enhancer',
    baseUrl: 'http://127.0.0.1:7860',
    providerConfig: providerConfig(options.thinking),
    fetchImpl,
    localEnhancer
  })
  try {
    for await (const chunk of client.streamChat({
      model,
      messages: [userMessage(options.video ? '' : 'a lighthouse at dusk')],
      ...(options.video ? { videoPaths: ['C:/clip.mp4'] } : {})
    })) {
      void chunk
    }
  } catch (error) {
    return { refusal: error instanceof Error ? error.message : String(error) }
  }
  const request = sent as { url: string; body: string } | null
  if (request === null) return { refusal: 'nothing was sent' }
  return { url: request.url, body: request.body, frames }
}

/** What each of the seven is sent, keyed by id. */
export async function captureSevenRequests(): Promise<Record<string, CapturedModel>> {
  const out: Record<string, CapturedModel> = {}
  for (const id of SEVEN_IDS) {
    out[id] = {
      chat: await capture(id, { thinking: false, video: false }),
      chatThinking: await capture(id, { thinking: true, video: false }),
      bulkVideo: await capture(id, { thinking: false, video: true })
    }
  }
  return out
}
