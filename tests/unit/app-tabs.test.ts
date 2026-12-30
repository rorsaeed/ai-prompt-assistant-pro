import { describe, expect, it } from 'vitest'
import {
  APP_TAB_LABELS,
  APP_TAB_ROUTES,
  AppTabs,
  TAB_SHORTCUT_COUNT,
  tabIndexForPath
} from '@shared/app-tabs'
import { matchTabShortcut } from '@/shortcuts'

/**
 * `matchTabShortcut` reads six fields off the event and nothing else. The unit
 * project runs in Node, which has no `KeyboardEvent` constructor, so the six are
 * supplied directly; `tests/component/storyboard.test.tsx` drives the same
 * bindings through real DOM events in the running shell.
 */
function keyEvent(fields: {
  code: string
  ctrlKey?: boolean
  altKey?: boolean
  metaKey?: boolean
  shiftKey?: boolean
}): KeyboardEvent {
  return {
    type: 'keydown',
    code: fields.code,
    ctrlKey: fields.ctrlKey ?? false,
    altKey: fields.altKey ?? false,
    metaKey: fields.metaKey ?? false,
    shiftKey: fields.shiftKey ?? false
  } as unknown as KeyboardEvent
}

function ctrlDigit(index: number): KeyboardEvent {
  return keyEvent({ code: `Digit${index + 1}`, ctrlKey: true })
}

describe('the tab table', () => {
  it('puts the Studio at 2, Song Storyboard at 3 and Video Storyboard at 4, and counts nine tabs', () => {
    expect(AppTabs.count).toBe(9)
    expect(APP_TAB_LABELS.slice(0, 5)).toEqual(['Home', 'Chat', 'Studio', 'Song Storyboard', 'Video Storyboard'])
    expect(APP_TAB_ROUTES.slice(0, 5)).toEqual(['/', '/chat', '/studio', '/song-storyboard', '/storyboard'])
    expect(AppTabs.studio).toBe(2)
    expect(AppTabs.songStoryboard).toBe(3)
    expect(AppTabs.storyboard).toBe(4)
  })

  it('keeps labels and routes the same length as count', () => {
    expect(APP_TAB_LABELS).toHaveLength(AppTabs.count)
    expect(APP_TAB_ROUTES).toHaveLength(AppTabs.count)
    expect(new Set(APP_TAB_ROUTES).size).toBe(AppTabs.count)
  })

  it('keeps everything after Storyboard in the original order', () => {
    expect(APP_TAB_LABELS.slice(AppTabs.svgStudio)).toEqual([
      'SVG Studio',
      'PromptFill',
      'Prompts',
      'Bulk Analysis'
    ])
  })

  it('resolves every route back to its own index', () => {
    for (let index = 0; index < AppTabs.count; index++) {
      expect(tabIndexForPath(APP_TAB_ROUTES[index]!)).toBe(index)
    }
    expect(tabIndexForPath('/nothing-here')).toBe(AppTabs.home)
  })
})

describe('Ctrl+digit tab shortcuts', () => {
  it('maps Ctrl+1..Ctrl+9 to indices 0..8', () => {
    for (let index = 0; index < TAB_SHORTCUT_COUNT; index++) {
      expect(matchTabShortcut(ctrlDigit(index))).toBe(index)
    }
  })

  it('reaches the Studio with Ctrl+3, Song Storyboard with Ctrl+4 and Video Storyboard with Ctrl+5', () => {
    expect(matchTabShortcut(keyEvent({ code: 'Digit3', ctrlKey: true }))).toBe(AppTabs.studio)
    expect(matchTabShortcut(keyEvent({ code: 'Digit4', ctrlKey: true }))).toBe(AppTabs.songStoryboard)
    expect(matchTabShortcut(keyEvent({ code: 'Digit5', ctrlKey: true }))).toBe(AppTabs.storyboard)
  })

  it('gives every tab a chord, and stops at nine', () => {
    // With nine tabs the ceiling and the table finally coincide: no tab is
    // mouse-only. The constant stays separate so a tenth tab could not make the
    // cheatsheet advertise a Ctrl+10 that does not exist.
    expect(TAB_SHORTCUT_COUNT).toBe(9)
    expect(AppTabs.count).toBe(TAB_SHORTCUT_COUNT)
    expect(matchTabShortcut(ctrlDigit(AppTabs.bulkAnalysis))).toBe(AppTabs.bulkAnalysis)
    // No tab has Ctrl+0 (it resets the interface size) and there is no Ctrl+10.
    expect(matchTabShortcut(keyEvent({ code: 'Digit0', ctrlKey: true }))).toBe(null)
    expect(matchTabShortcut(ctrlDigit(TAB_SHORTCUT_COUNT))).toBe(null)
  })

  it('accepts the numpad equivalents and refuses modified chords', () => {
    expect(matchTabShortcut(keyEvent({ code: 'Numpad5', ctrlKey: true }))).toBe(AppTabs.storyboard)
    expect(
      matchTabShortcut(keyEvent({ code: 'Digit5', ctrlKey: true, shiftKey: true }))
    ).toBe(null)
    expect(matchTabShortcut(keyEvent({ code: 'Digit5', ctrlKey: true, altKey: true }))).toBe(null)
  })
})
