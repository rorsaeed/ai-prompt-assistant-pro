import { describe, expect, it } from 'vitest'
import { matchAppShortcut, matchTabShortcut, shortcutLabel } from '@/shortcuts'

/**
 * Ctrl+, opens the Settings page: a bare Ctrl chord on the comma's physical
 * key, like every other app shortcut, and labelled for the tooltips and the shortcuts sheet.
 */

function keydown(code: string, modifiers: Partial<Pick<KeyboardEvent, 'ctrlKey' | 'shiftKey' | 'altKey' | 'metaKey'>>): KeyboardEvent {
  const event = {
    type: 'keydown',
    code,
    key: code === 'Comma' ? ',' : code,
    ctrlKey: false,
    shiftKey: false,
    altKey: false,
    metaKey: false,
    ...modifiers
  }
  return event as KeyboardEvent
}

describe('the Settings chord', () => {
  it('matches Ctrl+Comma', () => {
    expect(matchAppShortcut(keydown('Comma', { ctrlKey: true }))).toBe('openSettings')
  })

  it('is labelled Ctrl+,', () => {
    expect(shortcutLabel('openSettings')).toBe('Ctrl+,')
  })

  it('leaves Ctrl+Shift+Comma, Ctrl+Alt+Comma, Ctrl+Meta+Comma and a bare comma alone', () => {
    expect(matchAppShortcut(keydown('Comma', { ctrlKey: true, shiftKey: true }))).toBeNull()
    expect(matchAppShortcut(keydown('Comma', { ctrlKey: true, altKey: true }))).toBeNull()
    expect(matchAppShortcut(keydown('Comma', { ctrlKey: true, metaKey: true }))).toBeNull()
    expect(matchAppShortcut(keydown('Comma', {}))).toBeNull()
  })

  it('is not a tab chord', () => {
    expect(matchTabShortcut(keydown('Comma', { ctrlKey: true }))).toBeNull()
  })
})
