import { readFileSync, readdirSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import { IPC } from '@shared/ipc'

/**
 * The allow-list audit.
 *
 * The IPC surface is spread over three files that nothing but convention keeps
 * in step: the channel constants in `src/shared/ipc/`, the handlers in
 * `src/main/ipc/`, and the bridge in `src/preload/index.ts`. A channel that
 * loses its handler becomes a call that rejects at runtime; one that loses its
 * preload method becomes dead weight in the allow-list; a preload method no
 * renderer calls is attack surface with no user.
 *
 * This is a source-text audit rather than a runtime one on purpose. Loading the
 * preload needs a real `contextBridge`, and loading every main module needs a
 * real `app` — and neither would tell us whether the *renderer* actually calls
 * what the bridge offers.
 */

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), '..', '..')

function read(...parts: string[]): string {
  return readFileSync(join(repoRoot, ...parts), 'utf8')
}

function sourcesIn(...parts: string[]): { path: string; text: string }[] {
  const dir = join(repoRoot, ...parts)
  return readdirSync(dir, { withFileTypes: true })
    .filter((entry) => entry.isFile() && entry.name.endsWith('.ts'))
    .map((entry) => ({ path: entry.name, text: readFileSync(join(dir, entry.name), 'utf8') }))
}

function walk(dir: string, acc: string[] = []): string[] {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name)
    if (entry.isDirectory()) walk(full, acc)
    else if (/\.tsx?$/.test(entry.name)) acc.push(full)
  }
  return acc
}

/** Every `IPC.<key>` mentioned in `text`, whatever it is doing with it. */
function channelRefs(text: string): Set<string> {
  return new Set([...text.matchAll(/\bIPC\.([A-Za-z0-9_]+)/g)].map((m) => m[1] as string))
}

/**
 * Every `IPC.<key>` reached through `pattern`, e.g. `handle(` or `invoke(`.
 *
 * Matched against whitespace-stripped source so a call broken over four lines
 * reads the same as a one-liner, and captured as a whole identifier so
 * `storyboardDetect` is not found inside `storyboardDetectProgress`.
 */
function channelRefsVia(text: string, pattern: string): Set<string> {
  const squeezed = text.replace(/\s+/g, '')
  const escaped = pattern.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const matches = squeezed.matchAll(new RegExp(`${escaped}IPC\\.([A-Za-z0-9_]+)`, 'g'))
  return new Set([...matches].map((m) => m[1] as string))
}

const channelKeys = Object.keys(IPC).sort()

const mainIpcText = sourcesIn('src', 'main', 'ipc')
  .map((f) => f.text)
  .join('\n')
/** The push channels are sent from the app shell, not from a domain module. */
const mainIndexText = read('src', 'main', 'index.ts')
const mainText = `${mainIpcText}\n${mainIndexText}`
const preloadText = read('src', 'preload', 'index.ts')

const rendererFiles = walk(join(repoRoot, 'src', 'renderer', 'src')).map((path) => ({
  path,
  squeezed: readFileSync(path, 'utf8').replace(/\s+/g, '')
}))

describe('the IPC channel table', () => {
  it('has at least one channel per registered domain', () => {
    // A sanity floor, so a parsing mistake that finds nothing cannot make every
    // assertion below vacuously true.
    expect(channelKeys.length).toBeGreaterThan(100)
  })

  it('gives every channel a main-side registration', () => {
    const referenced = channelRefs(mainText)
    const orphans = channelKeys.filter((key) => !referenced.has(key))
    expect(orphans).toEqual([])
  })

  it('gives every channel a preload method', () => {
    const referenced = channelRefs(preloadText)
    const orphans = channelKeys.filter((key) => !referenced.has(key))
    expect(orphans).toEqual([])
  })

  it('pairs each channel the same way on both sides', () => {
    // A channel is either a request the renderer invokes and MAIN handles, or
    // an event MAIN sends and the renderer subscribes to. Mixing the two halves
    // — `handle` on one side, `ipcRenderer.on` on the other — is a channel that
    // can never fire, and it typechecks perfectly.
    const handled = channelRefsVia(mainText, 'handle(')
    // MAIN pushes through two shapes: `webContents.send` and a captured
    // `sender.send`. Both end in `send(`.
    const pushed = new Set(channelRefsVia(mainText, 'send('))
    const invoked = channelRefsVia(preloadText, 'invoke(')
    const subscribed = new Set([
      ...channelRefsVia(preloadText, 'ipcRenderer.on('),
      ...channelRefsVia(preloadText, 'removeListener(')
    ])

    const mismatched = channelKeys.filter((key) => {
      const isRequest = handled.has(key) && invoked.has(key)
      const isEvent = pushed.has(key) && subscribed.has(key)
      return !isRequest && !isEvent
    })
    expect(mismatched).toEqual([])

    // And no channel is both, which would mean two unrelated meanings sharing
    // one string.
    expect(channelKeys.filter((key) => handled.has(key) && pushed.has(key))).toEqual([])
  })

  it('registers every handler through the one wrapper', () => {
    // `handle()` in src/main/ipc/handle.ts is the only place `ipcMain.handle`
    // may be called, because it is where both directions get Zod-validated.
    const callers = sourcesIn('src', 'main', 'ipc')
      .filter((f) => f.path !== 'handle.ts' && /ipcMain\.handle\s*\(/.test(f.text))
      .map((f) => f.path)
    expect(callers).toEqual([])
  })
})

describe('the preload bridge', () => {
  /** `<namespace>.<method>` for every entry in the exposed object literal. */
  const bridgeMethods = ((): { namespace: string; method: string }[] => {
    const start = preloadText.indexOf('\nconst api = {')
    const end = preloadText.indexOf('\n} as const')
    expect(start).toBeGreaterThan(-1)
    expect(end).toBeGreaterThan(start)

    const methods: { namespace: string; method: string }[] = []
    let namespace: string | null = null
    for (const line of preloadText.slice(start, end).split('\n')) {
      const opened = /^ {2}([A-Za-z0-9_]+): \{/.exec(line)
      if (opened) {
        namespace = opened[1] as string
        continue
      }
      if (/^ {2}\},?\s*$/.test(line)) {
        namespace = null
        continue
      }
      if (namespace === null) continue
      const member = /^ {4}([A-Za-z0-9_]+)[:(]/.exec(line)
      if (member) methods.push({ namespace, method: member[1] as string })
    }
    return methods
  })()

  it('parses as a flat table of named domain namespaces', () => {
    expect(bridgeMethods.length).toBeGreaterThan(100)
    expect(new Set(bridgeMethods.map((m) => m.namespace)).size).toBeGreaterThan(12)
  })

  it('has a renderer caller for every method it exposes', () => {
    const unused = bridgeMethods.filter(({ namespace, method }) => {
      const direct = `window.api.${namespace}.${method}`
      const optional = `window.api.${namespace}?.${method}`
      return !rendererFiles.some(({ squeezed }) => {
        if (squeezed.includes(direct) || squeezed.includes(optional)) return true
        // A store may narrow the bridge to one namespace first and call through
        // the local binding (`stores/prompt-library.ts`). Accept that only in a
        // file that both reaches `window.api` and names the namespace.
        const reachesBridge = /window\??\.api/.test(squeezed) && squeezed.includes(`.${namespace}`)
        return (
          reachesBridge &&
          (squeezed.includes(`.${method}(`) || squeezed.includes(`.${method}?.(`))
        )
      })
    })
    expect(unused.map((m) => `${m.namespace}.${m.method}`)).toEqual([])
  })

  it('is the only place the bridge is exposed, and exposes nothing raw', () => {
    expect(preloadText.match(/contextBridge\.exposeInMainWorld\(/g)).toHaveLength(1)
    // The renderer never receives the transport itself, nor a way to name a
    // channel of its own.
    expect(preloadText).not.toMatch(/exposeInMainWorld\([^)]*ipcRenderer/)
    expect(preloadText).not.toMatch(/invoke:\s*\(channel/)
    for (const { squeezed } of rendererFiles) {
      expect(squeezed).not.toMatch(/window\.api\.invoke\(/)
      expect(squeezed).not.toMatch(/window\.api\.ipcRenderer/)
    }
  })
})
