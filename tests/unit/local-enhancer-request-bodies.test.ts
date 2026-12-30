import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { afterEach, describe, expect, it } from 'vitest'
import {
  localEnhancerModels,
  setLocalEnhancerCatalogInUse
} from '../../src/main/local-enhancer-models'
import { SEVEN_IDS, captureSevenRequests, type CapturedModel } from './local-enhancer-request-capture'
import { bundledLocalEnhancerCatalog } from './local-enhancer-test-catalog'

/**
 * What the first seven models are sent, byte for byte: every Chat request body (thinking off, and on) and every Bulk
 * Analysis video request (its frames, and the refusal for the one model that takes no video).
 */

const fixture = (name: string): unknown =>
  JSON.parse(readFileSync(fileURLToPath(new URL(`../fixtures/local-enhancer/${name}`, import.meta.url)), 'utf8')) as unknown

const BODIES = fixture('request-bodies.json') as Record<string, CapturedModel>

afterEach(() => setLocalEnhancerCatalogInUse(null))

describe('the seven’s requests are what they were before the catalogue', () => {
  it('holds a capture of every request', () => {
    expect(Object.keys(BODIES)).toEqual([...SEVEN_IDS])
    // JoyCaption takes no video: its Bulk Analysis request is refused, in the app's words, as it was.
    expect(BODIES['llama_joycaption_beta_one']?.bulkVideo).toEqual({
      refusal: 'This model does not support video input. Choose one that takes video in Built-in AI · Text models.'
    })
  })

  it('sends the same bodies when MAIN answers from the bundled catalogue', async () => {
    setLocalEnhancerCatalogInUse(bundledLocalEnhancerCatalog())
    expect(localEnhancerModels().revision).toBe(bundledLocalEnhancerCatalog().revision)
    expect(await captureSevenRequests()).toEqual(BODIES)
  })
})
