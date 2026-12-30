import { describe, expect, it } from 'vitest'
import { join } from 'node:path'
import {
  isInside,
  pathsForRoot,
} from '../../src/main/paths'

/**
 * The thunk assertion is what keeps every other suite and every e2e launch from touching a real
 * Documents folder.
 */
describe('pathsForRoot', () => {
  it('puts every field where the layout says', () => {
    const p = pathsForRoot(join('C:', 'x'))
    const r = (...parts: string[]): string => join('C:', 'x', ...parts)

    expect(p).toEqual({
      root: r(),
      dataDir: r('data'),
      tempImagesDir: r('temp_images'),
      tempVideosDir: r('temp_videos'),
      mediaToolsDir: r('media_tools'),
      appSupportDir: r('data', 'support'),
      databaseFile: r('data', 'conversations.db'),
      configFile: r('data', 'config.json'),
      systemPromptsFile: r('data', 'system_prompts.json'),
      systemPromptUsageFile: r('data', 'system_prompt_usage.json'),
      promptFavoritesFile: r('data', 'prompt_favorites.json')
    })
  })
})

describe('isInside', () => {
  it('accepts the root itself and a descendant', () => {
    expect(isInside(join('C:', 'a'), join('C:', 'a'))).toBe(true)
    expect(isInside(join('C:', 'a'), join('C:', 'a', 'b', 'c.txt'))).toBe(true)
  })

  it('rejects a sibling whose name merely starts with the root', () => {
    expect(isInside(join('C:', 'a'), join('C:', 'ab'))).toBe(false)
    expect(isInside(join('C:', 'a'), join('C:', 'ab', 'c.txt'))).toBe(false)
  })

  it('rejects a path that escapes with ..', () => {
    expect(isInside(join('C:', 'a'), join('C:', 'a', '..', 'b.txt'))).toBe(false)
  })

  it.runIf(process.platform === 'win32')('compares case-insensitively on Windows', () => {
    expect(isInside('C:\\Users\\Me\\Documents', 'c:\\users\\me\\documents\\x.png')).toBe(true)
  })
})
