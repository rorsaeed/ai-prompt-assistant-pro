import { createHash } from 'node:crypto'
import { mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import {
  LLAMA_FAKE_LAUNCH_PATH,
  LLAMA_FAKE_RELEASES_PATH,
  LLAMA_FAKE_STOP_PATH
} from '../../src/main/local-enhancer-isolation'
import { extractZip } from '../../src/main/zip'
import {
  FAKE_LLAMA_KEY_ERROR,
  FAKE_LLAMA_LAUNCH_PATH,
  FAKE_LLAMA_NO_VISION_ERROR,
  FAKE_LLAMA_RELEASES_PATH,
  FAKE_LLAMA_STOP_PATH,
  fakeLlamaFile,
  fakeLlamaRecordedTags,
  launchedModelFile,
  readFakeLlamaRecording,
  startFakeLlama,
  type FakeLlama,
  type FakeLlamaOptions
} from '../fixtures/local-enhancer/fake-llama'

/**
 * the fake llama-server against the measured recordings (and over-window refusal), and the hosts it
 * stands in for. What it derives is held to the shape the app reads.
 */

const fakes: FakeLlama[] = []
const folders: string[] = []

afterEach(async () => {
  for (const fake of fakes.splice(0)) await fake.close()
  for (const folder of folders.splice(0)) rmSync(folder, { recursive: true, force: true })
})

async function start(options: FakeLlamaOptions = {}): Promise<FakeLlama> {
  const fake = await startFakeLlama(options)
  fakes.push(fake)
  return fake
}

/** The key the fake takes now, as MAIN sends it. */
function keyOf(fake: FakeLlama): Record<string, string> {
  return { Authorization: `Bearer ${fake.apiKey ?? ''}` }
}

async function json(fake: FakeLlama, path: string, init?: RequestInit): Promise<{ status: number; body: Record<string, unknown> }> {
  const response = await fetch(`${fake.url}${path}`, { ...init, headers: { ...init?.headers, ...keyOf(fake) } })
  return { status: response.status, body: (await response.json()) as Record<string, unknown> }
}

function chat(fake: FakeLlama, body: Record<string, unknown>): Promise<{ status: number; body: Record<string, unknown> }> {
  return json(fake, '/v1/chat/completions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body)
  })
}

async function launch(fake: FakeLlama, args: readonly string[], build = 'b13677'): Promise<number> {
  const response = await fetch(`${fake.url}${FAKE_LLAMA_LAUNCH_PATH}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ build, args: [...args, '--api-key-file', 'key.txt'], apiKey: 'launch-key' })
  })
  await response.text()
  return response.status
}

function recorded(model: Parameters<typeof readFakeLlamaRecording>[0], name: string): Record<string, unknown> {
  const exchange = readFakeLlamaRecording(model).recordings.find((item) => item.name === name)
  if (exchange === undefined) throw new Error(`no recording ${name}`)
  return exchange.response
}

const FRANCE = 'In two sentences: what is the capital of France, and what is it known for?'
const RIDDLE = 'A farmer has 17 sheep. All but 9 run away. How many are left? Answer with the number and one short sentence.'
const OFF = { chat_template_kwargs: { enable_thinking: false }, reasoning_budget: 0 }
const ON = { chat_template_kwargs: { enable_thinking: true } }
const PICTURE = 'data:image/png;base64,iVBORw0KGgo='

function messageOf(body: Record<string, unknown>): Record<string, unknown> {
  const choices = body['choices'] as Record<string, unknown>[]
  return (choices[0]?.['message'] ?? {}) as Record<string, unknown>
}

describe('the paths it shares with MAIN', () => {
  it('names the launch, the stop and the release downloads as the isolation policy does', () => {
    expect(FAKE_LLAMA_LAUNCH_PATH).toBe(LLAMA_FAKE_LAUNCH_PATH)
    expect(FAKE_LLAMA_STOP_PATH).toBe(LLAMA_FAKE_STOP_PATH)
    expect(FAKE_LLAMA_RELEASES_PATH).toBe(LLAMA_FAKE_RELEASES_PATH)
  })
})

describe('as llama-server', () => {
  it('answers nothing until a launch, and nothing after a stop', async () => {
    const fake = await start()
    await expect(fetch(`${fake.url}/v1/models`)).rejects.toThrow()
    expect(await launch(fake, ['-m', 'C:\\m\\Qwen3.5-4B.Q4_K_M.gguf'])).toBe(200)
    expect(fake.serving).toBe(true)
    expect((await fetch(`${fake.url}/v1/models`, { headers: keyOf(fake) })).status).toBe(200)
    const stopped = await fetch(`${fake.url}${FAKE_LLAMA_STOP_PATH}`, { method: 'POST' })
    expect(stopped.status).toBe(200)
    expect(fake.stops).toBe(1)
    await expect(fetch(`${fake.url}/props`)).rejects.toThrow()
  })

  it('refuses every llama-server path without the key of its last launch, in llama.cpp’s words', async () => {
    const fake = await start()
    const paths: [string, string][] = [
      ['GET', '/v1/models'],
      ['GET', '/props'],
      ['POST', '/v1/chat/completions']
    ]
    const ask = async (key: string | null): Promise<number[]> => {
      const statuses: number[] = []
      for (const [method, path] of paths) {
        const response = await fetch(`${fake.url}${path}`, {
          method,
          headers: key === null ? {} : { Authorization: `Bearer ${key}` },
          ...(method === 'POST' ? { body: JSON.stringify({ messages: [{ role: 'user', content: FRANCE }], stream: false }) } : {})
        })
        const body: unknown = await response.json()
        if (response.status === 401) expect(body).toEqual(FAKE_LLAMA_KEY_ERROR)
        statuses.push(response.status)
      }
      return statuses
    }
    expect(await launch(fake, ['-m', 'a.gguf'])).toBe(200)
    expect(await ask(null)).toEqual([401, 401, 401])
    expect(await ask('another-key')).toEqual([401, 401, 401])
    expect(fake.lastChat()).toBeNull()
    expect(await ask('launch-key')).toEqual([200, 200, 200])
    expect(fake.refused).toHaveLength(6)
    // The key of the launch before is stale, and a launch that hands over no key file lets nobody in.
    await fetch(`${fake.url}${FAKE_LLAMA_LAUNCH_PATH}`, {
      method: 'POST',
      body: JSON.stringify({ build: 'b13677', args: ['-m', 'a.gguf', '--api-key-file', 'key.txt'], apiKey: 'second-key' })
    })
    expect(await ask('launch-key')).toEqual([401, 401, 401])
    expect(await ask('second-key')).toEqual([200, 200, 200])
    await fetch(`${fake.url}${FAKE_LLAMA_LAUNCH_PATH}`, {
      method: 'POST',
      body: JSON.stringify({ build: 'b13677', args: ['-m', 'a.gguf'], apiKey: 'second-key' })
    })
    expect(await ask('second-key')).toEqual([401, 401, 401])
  })

  it('records each launch, and refuses one as a server that exits while starting', async () => {
    const fake = await start({ fail: { launch: 'exit' } })
    const refused = await fetch(`${fake.url}${FAKE_LLAMA_LAUNCH_PATH}`, { method: 'POST', body: '{}' })
    expect(refused.status).toBe(500)
    expect(await refused.json()).toEqual({ code: 1 })
    expect(fake.launches).toEqual([])
    fake.set({ fail: {} })
    await launch(fake, ['-m', 'C:\\models\\a\\model.gguf', '-c', '8192'], 'b12921')
    // a launch that names no backend records none.
    expect(fake.launches).toEqual([{ build: 'b12921', backend: '', args: ['-m', 'C:\\models\\a\\model.gguf', '-c', '8192', '--api-key-file', 'key.txt'] }])
    expect(launchedModelFile(fake.launches[0]!)).toBe('model.gguf')
  })

  it('replays the recorded /props and /v1/models when it serves with no launch', async () => {
    const fake = await start({ serving: true })
    const props = await json(fake, '/props')
    const recordedProps = recorded('qwen35-4b', 'props')['body'] as Record<string, unknown>
    expect(props.status).toBe(200)
    expect(props.body).toEqual(recordedProps)
    const models = await json(fake, '/v1/models')
    expect(models.body).toMatchObject({ object: 'list' })
    const data = (models.body['data'] as Record<string, unknown>[])[0] ?? {}
    expect((data['meta'] as Record<string, unknown>)['n_ctx']).toBe(32768)
    expect((data['meta'] as Record<string, unknown>)['n_ctx_train']).toBe(262144)
    expect(data['architecture']).toEqual({ input_modalities: ['text', 'image', 'video'], output_modalities: ['text'] })
  })

  it('reports what the launch made it: the window of -c, no picture without a projector, the file of -m, the build', async () => {
    const fake = await start()
    await launch(fake, ['-m', 'D:\\x\\model.gguf', '--host', '127.0.0.1', '-c', '8192'], 'b12921')
    const props = (await json(fake, '/props')).body
    expect((props['default_generation_settings'] as Record<string, unknown>)['n_ctx']).toBe(8192)
    expect(props['modalities']).toEqual({ vision: false, video: false, audio: false })
    expect(props['model_path']).toBe('D:\\x\\model.gguf')
    expect(props['build_info']).toBe('b12921-08dc1cea9')
    const models = (await json(fake, '/v1/models')).body
    const first = (models['data'] as Record<string, unknown>[])[0] ?? {}
    expect(first['id']).toBe('D:\\x\\model.gguf')
    expect((models['models'] as Record<string, unknown>[])[0]?.['capabilities']).toEqual(['completion'])

    await launch(fake, ['-m', 'D:\\x\\model.gguf', '--mmproj', 'D:\\x\\mmproj.gguf', '-c', '32768'])
    const withProjector = (await json(fake, '/props')).body
    expect(withProjector['modalities']).toEqual({ vision: true, video: true, audio: false })
    expect(withProjector['build_info']).toBe('b13677-bbc3aab97')
  })

  it('reports the window and the modalities a test sets over the launch’s', async () => {
    const fake = await start({ model: 'gemma4-26b' })
    await launch(fake, ['-m', 'C:\\m.gguf', '--mmproj', 'C:\\p.gguf', '-c', '262144'])
    fake.set({ nCtx: 4096, modalities: { vision: true, video: true, audio: true } })
    const props = (await json(fake, '/props')).body
    expect((props['default_generation_settings'] as Record<string, unknown>)['n_ctx']).toBe(4096)
    expect(props['modalities']).toEqual({ vision: true, video: true, audio: true })
  })
})

describe('chat completions', () => {
  it('answers a text request with thinking off as recorded, in the envelope the app reads', async () => {
    const fake = await start({ serving: true })
    const answer = await chat(fake, { model: 'm', messages: [{ role: 'system', content: 'Be brief.' }, { role: 'user', content: 'Hello' }], stream: false, ...OFF })
    expect(answer.status).toBe(200)
    const text = recorded('qwen35-4b', 'text')
    expect(messageOf(answer.body)).toEqual({ role: 'assistant', content: text['answer'] })
    expect(answer.body).toMatchObject({
      object: 'chat.completion',
      system_fingerprint: 'b13677-bbc3aab97',
      usage: text['usage']
    })
    expect((answer.body['choices'] as Record<string, unknown>[])[0]?.['finish_reason']).toBe('stop')
    const timings = answer.body['timings'] as Record<string, number>
    expect(timings['predicted_n']).toBe(37)
    expect(timings['predicted_per_second']).toBeCloseTo(151.3)
    expect(fake.lastChat()).toMatchObject({ model: 'm', stream: false })
  })

  it('answers a recorded question with its own recorded answer', async () => {
    const fake = await start({ serving: true })
    const riddle = await chat(fake, { messages: [{ role: 'user', content: RIDDLE }], ...OFF })
    expect(messageOf(riddle.body)['content']).toBe('8')
    const france = await chat(fake, { messages: [{ role: 'user', content: FRANCE }], ...OFF })
    expect(messageOf(france.body)['content']).toBe(recorded('qwen35-4b', 'text')['answer'])
  })

  it('thinks when asked, and when nothing is said, with the recorded reasoning’s opening', async () => {
    const fake = await start({ serving: true })
    const on = await chat(fake, { messages: [{ role: 'user', content: 'Why?' }], ...ON })
    const message = messageOf(on.body)
    expect(String(message['reasoning_content'])).toMatch(/^Thinking Process:\n\n1\. {2}\*\*Analyze the Request:\*\*/u)
    expect(message['content']).toBe('')
    expect((on.body['choices'] as Record<string, unknown>[])[0]?.['finish_reason']).toBe('length')
    const unset = await chat(fake, { messages: [{ role: 'user', content: 'Why?' }] })
    expect(String(messageOf(unset.body)['reasoning_content'])).toMatch(/^Thinking Process:/u)
    fake.set({ model: 'gemma4-26b' })
    const gemma = await chat(fake, { messages: [{ role: 'user', content: RIDDLE }], ...ON })
    expect(messageOf(gemma.body)['content']).toBe('9. There are 9 left.')
    expect(String(messageOf(gemma.body)['reasoning_content']).length).toBeGreaterThan(0)
  })

  it('describes a picture as recorded, and refuses one with no projector', async () => {
    const fake = await start()
    await launch(fake, ['-m', 'C:\\m.gguf', '--mmproj', 'C:\\p.gguf'])
    const body = {
      messages: [{ role: 'user', content: [{ type: 'text', text: 'What is this?' }, { type: 'image_url', image_url: { url: PICTURE } }] }],
      ...OFF
    }
    const seen = await chat(fake, body)
    expect(messageOf(seen.body)['content']).toBe(recorded('qwen35-4b', 'image')['answer'])
    await launch(fake, ['-m', 'C:\\m.gguf'])
    const blind = await chat(fake, body)
    expect(blind.status).toBe(500)
    expect(blind.body).toEqual(FAKE_LLAMA_NO_VISION_ERROR)
  })

  it('streams the same answer as server-sent events, with the timings on the finish chunk', async () => {
    const fake = await start({ serving: true, model: 'gemma4-26b' })
    const response = await fetch(`${fake.url}/v1/chat/completions`, {
      method: 'POST',
      headers: keyOf(fake),
      body: JSON.stringify({ messages: [{ role: 'user', content: RIDDLE }], stream: true, ...ON })
    })
    expect(response.headers.get('content-type')).toBe('text/event-stream')
    const events = (await response.text())
      .split('\n\n')
      .filter((line) => line.startsWith('data: '))
      .map((line) => line.slice('data: '.length))
    expect(events.at(-1)).toBe('[DONE]')
    const chunks = events.slice(0, -1).map((event) => JSON.parse(event) as Record<string, unknown>)
    const deltas = chunks.map((chunk) => ((chunk['choices'] as Record<string, unknown>[])[0]?.['delta'] ?? {}) as Record<string, unknown>)
    const content = deltas.map((delta) => (typeof delta['content'] === 'string' ? delta['content'] : '')).join('')
    const reasoning = deltas.map((delta) => (typeof delta['reasoning_content'] === 'string' ? delta['reasoning_content'] : '')).join('')
    expect(content).toBe('9. There are 9 left.')
    expect(reasoning.length).toBeGreaterThan(0)
    const finish = chunks.at(-1) ?? {}
    expect((finish['choices'] as Record<string, unknown>[])[0]).toEqual({ finish_reason: 'stop', index: 0 })
    expect(finish['object']).toBe('chat.completion.chunk')
    expect(finish['timings']).toBeDefined()
  })

  it('refuses a request over the window as llama-server does, when told to or when the window is checked', async () => {
    const fake = await start({ serving: true, fail: { chat: 'over-window' } })
    const refused = await chat(fake, { messages: [{ role: 'user', content: 'Hi' }] })
    expect(refused.status).toBe(400)
    const error = refused.body['error'] as Record<string, unknown>
    expect(error).toMatchObject({ code: 400, type: 'exceed_context_size_error', n_ctx: 32768 })
    expect(error['message']).toMatch(/^request \(\d+ tokens\) exceeds the available context size \(32768 tokens\), try increasing it$/u)
    expect(refused.body['choices']).toEqual([])

    fake.set({ fail: {}, windowCheck: true, nCtx: 100 })
    const small = await chat(fake, { messages: [{ role: 'user', content: 'x'.repeat(1000) }] })
    expect(small.status).toBe(400)
    expect((small.body['error'] as Record<string, unknown>)['n_ctx']).toBe(100)
    const fits = await chat(fake, { messages: [{ role: 'user', content: 'Hi' }], ...OFF })
    expect(fits.status).toBe(200)
  })

  it('fails as told: the recorded server error, or no answer at all', async () => {
    const fake = await start({ serving: true, fail: { chat: 'error' } })
    const failed = await chat(fake, { messages: [{ role: 'user', content: 'Hi' }] })
    expect(failed.status).toBe(500)
    expect(failed.body['error']).toMatchObject({ code: 500, type: 'server_error' })
    fake.set({ fail: { chat: 'drop', props: 'error' } })
    await expect(chat(fake, { messages: [] })).rejects.toThrow()
    expect((await fetch(`${fake.url}/props`, { headers: keyOf(fake) })).status).toBe(500)
  })

  it('answers with a test’s own text when given one', async () => {
    const fake = await start({ serving: true, answer: 'A lighthouse at dusk, rendered in oils.' })
    const answer = await chat(fake, { messages: [{ role: 'user', content: 'Hi' }], ...OFF })
    expect(messageOf(answer.body)['content']).toBe('A lighthouse at dusk, rendered in oils.')
  })
})

describe('as GitHub', () => {
  it('lists the recorded 30 builds in GitHub’s shape, the archives’ sizes and digests their served bytes’', async () => {
    const fake = await start()
    const response = await fetch(`${fake.url}/repos/ggml-org/llama.cpp/releases?per_page=30`)
    const listing = (await response.json()) as { tag_name: string; prerelease: boolean; draft: boolean; assets: { name: string; size: number; digest: string }[] }[]
    expect(listing.map((release) => release.tag_name)).toEqual(fakeLlamaRecordedTags())
    expect(listing).toHaveLength(30)
    const newest = listing[0]!
    expect(newest).toMatchObject({ tag_name: 'b13677', prerelease: true, draft: false })
    expect(newest.assets.map((asset) => asset.name)).toContain('llama-b13677-bin-win-vulkan-x64.zip')
    expect(newest.assets.map((asset) => asset.name)).toContain('cudart-llama-bin-win-cuda-13.5-x64.zip')
    for (const asset of newest.assets.slice(0, 3)) {
      const served = Buffer.from(await (await fetch(`${fake.url}${FAKE_LLAMA_RELEASES_PATH}/b13677/${asset.name}`)).arrayBuffer())
      expect(served.length).toBe(asset.size)
      expect(`sha256:${createHash('sha256').update(served).digest('hex')}`).toBe(asset.digest)
    }
  })

  it('reads one release by its tag, the installed build’s too, and 404s an unknown one', async () => {
    const fake = await start()
    const installed = await json(fake, '/repos/ggml-org/llama.cpp/releases/tags/b12921')
    expect(installed.status).toBe(200)
    expect((installed.body['assets'] as { name: string }[]).map((asset) => asset.name)).toContain(
      'llama-b12921-bin-win-cuda-13.5-x64.zip'
    )
    expect((await fetch(`${fake.url}/repos/ggml-org/llama.cpp/releases/tags/b1`)).status).toBe(404)
    expect((await fetch(`${fake.url}${FAKE_LLAMA_RELEASES_PATH}/b12921/llama-b12921-bin-win-nothing-x64.zip`)).status).toBe(404)
  })

  it('serves an archive that extracts to a stub llama-server.exe, resumes from a range, and comes short when told', async () => {
    const fake = await start()
    const name = 'llama-b13677-bin-win-cpu-x64.zip'
    const asset = fake.asset('b13677', name)!
    const folder = mkdtempSync(join(tmpdir(), 'apa-fake-llama-'))
    folders.push(folder)
    const zip = join(folder, name)
    writeFileSync(zip, Buffer.from(await (await fetch(`${fake.url}${FAKE_LLAMA_RELEASES_PATH}/b13677/${name}`)).arrayBuffer()))
    await extractZip(zip, join(folder, 'out'))
    expect(readdirSync(join(folder, 'out')).sort()).toEqual(['ggml.dll', 'llama-server.exe'])
    expect(readFileSync(join(folder, 'out', 'llama-server.exe'), 'utf8')).toContain('not a program')

    const resumed = await fetch(`${fake.url}${FAKE_LLAMA_RELEASES_PATH}/b13677/${name}`, { headers: { Range: 'bytes=10-' } })
    expect(resumed.status).toBe(206)
    expect(Buffer.from(await resumed.arrayBuffer())).toEqual(asset.body.subarray(10))

    fake.set({ fail: { archive: 'short' } })
    await expect(
      fetch(`${fake.url}${FAKE_LLAMA_RELEASES_PATH}/b13677/${name}`).then((response) => response.arrayBuffer())
    ).rejects.toThrow()
    fake.set({ fail: { releases: 'not-found' } })
    expect((await fetch(`${fake.url}/repos/ggml-org/llama.cpp/releases`)).status).toBe(404)
  })

})

describe('as Hugging Face', () => {
  it('serves a file at resolve/<revision>/<path> with its size and sha256, from a range too', async () => {
    const file = fakeLlamaFile('unsloth/gemma-4-E4B-it-GGUF', '0123456789abcdef0123456789abcdef01234567', 'sub/gemma-4-E4B-it-Q4_K_M.gguf', 200_000)
    const fake = await start({ files: [file] })
    const served = fake.file(file.repository, file.revision, file.path)!
    expect(served.size).toBe(200_000)
    expect(served.sha256).toBe(createHash('sha256').update(file.body).digest('hex'))
    const url = `${fake.url}/unsloth/gemma-4-E4B-it-GGUF/resolve/${file.revision}/sub/gemma-4-E4B-it-Q4_K_M.gguf`
    const whole = await fetch(url)
    expect(whole.headers.get('content-length')).toBe('200000')
    expect(Buffer.from(await whole.arrayBuffer())).toEqual(file.body)
    const tail = await fetch(url, { headers: { Range: 'bytes=199000-' } })
    expect(tail.status).toBe(206)
    expect(Buffer.from(await tail.arrayBuffer())).toEqual(file.body.subarray(199_000))
    expect((await fetch(`${fake.url}/unsloth/gemma-4-E4B-it-GGUF/resolve/main/sub/gemma-4-E4B-it-Q4_K_M.gguf`)).status).toBe(404)
    // The same bytes for the same name, so a test can know a file's sha256 before the fake serves it.
    expect(fakeLlamaFile(file.repository, file.revision, file.path, 200_000).body).toEqual(file.body)
  })

  it('fails a file as told', async () => {
    const file = fakeLlamaFile('a/b', 'main', 'c.gguf', 100_000)
    const fake = await start({ files: [file], fail: { file: 'not-found' } })
    expect((await fetch(`${fake.url}/a/b/resolve/main/c.gguf`)).status).toBe(404)
    fake.set({ fail: { file: 'short' } })
    await expect(fetch(`${fake.url}/a/b/resolve/main/c.gguf`).then((response) => response.arrayBuffer())).rejects.toThrow()
    fake.set({ fail: { file: 'drop' } })
    await expect(fetch(`${fake.url}/a/b/resolve/main/c.gguf`)).rejects.toThrow()
  })

  it('records every request with its path and body', async () => {
    const fake = await start({ serving: true })
    await chat(fake, { messages: [{ role: 'user', content: 'Hi' }] })
    expect(fake.lastRequest()).toMatchObject({ method: 'POST', path: '/v1/chat/completions' })
    expect(JSON.parse(fake.lastRequest()?.body ?? '{}')).toEqual({ messages: [{ role: 'user', content: 'Hi' }] })
  })
})
