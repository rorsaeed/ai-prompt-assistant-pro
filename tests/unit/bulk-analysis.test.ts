import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import type { AppConfig, ProviderConfig, RedactedConfig } from '@shared/config'
import {
  compareImagePathsOrdinal,
  detectImages,
  readThumbnailDataUrl,
  saveTextFile,
  siblingTextPath
} from '../../src/main/bulk-analysis'
import { localEnhancerOptionsFor } from '../../src/main/ipc/providers'
import type { IpcContext } from '../../src/main/ipc/context'
import {
  buildAnalysisMessages,
  BULK_ANALYSIS_USER_PROMPT,
  firstSelectedModel
} from '../../src/renderer/src/components/bulk-analysis/analyze'

/**
 * Bulk Analysis's pure logic: the recursive scan (extension filter, sort,
 * event-loop yielding), the sibling `.txt` writer, the message pair built per
 * image, the first-selected-model rule, and the Local Enhancer's
 * auto-system-prompt override — the same rule Chat's Wan2GP branch uses,
 * proven here against the exact call shape Bulk Analysis makes.
 */

let root: string

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'apa-bulk-analysis-'))
})

afterEach(() => {
  rmSync(root, { recursive: true, force: true })
})

describe('detectImages', () => {
  it('keeps every one of the eight image extensions, case-insensitively, and rejects the rest', async () => {
    const names = [
      'a.png',
      'b.JPG',
      'c.jpeg',
      'd.webp',
      'e.gif',
      'f.BMP',
      'g.tif',
      'h.TIFF',
      // Rejected: not in `_isImageFile`'s list.
      'i.mp4',
      'j.txt',
      'k.psd',
      'l'
    ]
    for (const name of names) writeFileSync(join(root, name), '')

    const images = await detectImages(root)

    expect(images.map((p) => p.split(/[/\\]/).pop())).toEqual(
      ['a.png', 'b.JPG', 'c.jpeg', 'd.webp', 'e.gif', 'f.BMP', 'g.tif', 'h.TIFF'].sort(
        compareImagePathsOrdinal
      )
    )
  })

  it('recurses into nested subdirectories', async () => {
    mkdirSync(join(root, 'nested', 'deeper'), { recursive: true })
    writeFileSync(join(root, 'top.png'), '')
    writeFileSync(join(root, 'nested', 'mid.png'), '')
    writeFileSync(join(root, 'nested', 'deeper', 'bottom.png'), '')

    const images = await detectImages(root)

    expect(images).toHaveLength(3)
    expect(images.some((p) => p.endsWith('bottom.png'))).toBe(true)
  })

  it('returns an empty list for a folder that does not exist, not an error', async () => {
    await expect(detectImages(join(root, 'nope'))).resolves.toEqual([])
  })

  it('sorts case-insensitively by full path, ordinally rather than by locale', () => {
    const paths = ['/dir/Banana.png', '/dir/apple.png', '/dir/_underscore.png', '/dir/Cherry.png']
    const sorted = [...paths].sort(compareImagePathsOrdinal)
    // Both sides are lower-cased before comparing, and `_` (0x5F) sits below
    // `a` (0x61) in UTF-16 — so the ordinal compare puts it first. A
    // locale-aware compare (`localeCompare`) collates `_` differently, often
    // after the letters it precedes here.
    expect(sorted).toEqual([
      '/dir/_underscore.png',
      '/dir/apple.png',
      '/dir/Banana.png',
      '/dir/Cherry.png'
    ])
  })

  it('does not block the event loop scanning a large folder', async () => {
    const COUNT = 1200
    for (let i = 0; i < COUNT; i += 1) {
      writeFileSync(join(root, `img_${String(i).padStart(5, '0')}.png`), '')
    }

    let heartbeats = 0
    let stopped = false
    const tick = (): void => {
      if (stopped) return
      heartbeats += 1
      setImmediate(tick)
    }
    tick()

    const progressCalls: number[] = []
    const images = await detectImages(root, (scanned) => progressCalls.push(scanned))
    stopped = true

    expect(images).toHaveLength(COUNT)
    // 1200 files at a 200-file chunk size is 6 progress pushes, each followed
    // by a real `setImmediate` yield.
    expect(progressCalls.length).toBeGreaterThanOrEqual(6)
    // Proof the scan actually yielded control rather than running as one
    // synchronous pass: an independent `setImmediate` chain queued before the
    // scan got to run multiple times while the scan was still in flight.
    expect(heartbeats).toBeGreaterThan(1)
  }, 20_000)
})

describe('siblingTextPath / saveTextFile', () => {
  it('replaces the extension with a lowercase .txt, preserving the original case elsewhere', () => {
    expect(siblingTextPath('C:\\photos\\shoot1\\photo.JPG')).toBe(
      'C:\\photos\\shoot1\\photo.txt'
    )
    expect(siblingTextPath('/mnt/photos/IMAGE.PNG')).toBe('/mnt/photos/IMAGE.txt')
  })

  it('writes the prompt to a sibling .txt file next to the image', async () => {
    const imagePath = join(root, 'photo.JPG')
    writeFileSync(imagePath, '')

    await saveTextFile(imagePath, 'a detailed description')

    const written = readFileSync(join(root, 'photo.txt'), 'utf8')
    expect(written).toBe('a detailed description')
  })
})

describe('readThumbnailDataUrl', () => {
  it('reads a supported extension as a data URL', async () => {
    const imagePath = join(root, 'thumb.png')
    writeFileSync(imagePath, Buffer.from([1, 2, 3]))

    const url = await readThumbnailDataUrl(imagePath)

    expect(url).toBe(`data:image/png;base64,${Buffer.from([1, 2, 3]).toString('base64')}`)
  })

  it('returns null for an unreadable path and for an unsupported extension', async () => {
    await expect(readThumbnailDataUrl(join(root, 'missing.png'))).resolves.toBeNull()
    const svgPath = join(root, 'vector.svg')
    writeFileSync(svgPath, '<svg/>')
    await expect(readThumbnailDataUrl(svgPath)).resolves.toBeNull()
  })
})

describe('buildAnalysisMessages', () => {
  it('builds the system/user pair with the hard-coded user prompt and the attached image', () => {
    const messages = buildAnalysisMessages('/photos/cat.png', 'Describe the scene in one line.')

    expect(messages).toHaveLength(2)
    expect(messages[0]?.role).toBe('system')
    expect(messages[0]?.content).toBe('Describe the scene in one line.')
    expect(messages[1]?.role).toBe('user')
    expect(messages[1]?.content).toBe(BULK_ANALYSIS_USER_PROMPT)
    expect(messages[1]?.images).toEqual([{ path: '/photos/cat.png', name: 'cat.png' }])
  })
})

describe('firstSelectedModel', () => {
  it('uses only the first selected model, even when several are selected', () => {
    const config = {
      providers: { Google: { selected_models: ['model-a', 'model-b'] } }
    } as unknown as RedactedConfig

    expect(firstSelectedModel(config, 'Google')).toBe('model-a')
  })

  it('is null when the provider has no selected models', () => {
    const config = { providers: {} } as unknown as RedactedConfig
    expect(firstSelectedModel(config, 'Google')).toBeNull()
  })
})

describe('localEnhancerOptionsFor — Bulk Analysis call shape', () => {
  function fakeCtx(spec: { autoSystemPrompt: boolean }): IpcContext {
    const config = {
      generation_output_type: 'video',
      auto_system_prompt: spec.autoSystemPrompt,
      google_api_key: null,
      providers: {},
      custom_providers: {}
    } as unknown as AppConfig
    return {
      config: {
        get: () => config,
        providerConfig: () => ({ api_base_url: '', selected_models: [] }) as ProviderConfig
      },
      localEnhancer: { server: null }
    } as unknown as IpcContext
  }

  it('sends an empty custom system prompt when auto-system-prompt is on', () => {
    const messages = buildAnalysisMessages('/photos/cat.png', 'my current prompt')
    const options = localEnhancerOptionsFor(fakeCtx({ autoSystemPrompt: true }), messages, 'image')

    expect(options.customSystemPrompt).toBe('')
    // Bulk Analysis's hard-coded override, independent of the auto-prompt flag.
    expect(options.generationOutputType).toBe('image')
  })

  it('sends the current prompt content when auto-system-prompt is off', () => {
    const messages = buildAnalysisMessages('/photos/cat.png', 'my current prompt')
    const options = localEnhancerOptionsFor(fakeCtx({ autoSystemPrompt: false }), messages, 'image')

    expect(options.customSystemPrompt).toBe('my current prompt')
  })
})
