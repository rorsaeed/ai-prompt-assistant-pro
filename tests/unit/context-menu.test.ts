import { describe, expect, it, vi } from 'vitest'
import type { ContextMenuParams, EditFlags, MenuItemConstructorOptions } from 'electron'

/**
 * The right-click menu of a text field or a selection: Electron shows none of its own, so MAIN
 * builds it from Chromium's facts about what was clicked.
 */

const electron = vi.hoisted(() => {
  const popups: { template: MenuItemConstructorOptions[]; options: unknown }[] = []
  const window = { id: 1 }
  return { popups, window }
})

vi.mock('electron', () => ({
  BrowserWindow: { fromWebContents: () => electron.window },
  Menu: {
    buildFromTemplate: (template: MenuItemConstructorOptions[]) => ({
      popup: (options: unknown) => electron.popups.push({ template, options })
    })
  }
}))

import { attachContextMenu, buildContextMenuTemplate, type ContextMenuFacts } from '../../src/main/context-menu'

const ALL: EditFlags = {
  canUndo: true,
  canRedo: true,
  canCut: true,
  canCopy: true,
  canPaste: true,
  canDelete: true,
  canSelectAll: true,
  canEditRichly: false
}

function facts(extra: Partial<ContextMenuFacts> = {}): ContextMenuFacts {
  return {
    isEditable: false,
    editFlags: ALL,
    selectionText: '',
    misspelledWord: '',
    dictionarySuggestions: [],
    ...extra
  }
}

const roles = (template: MenuItemConstructorOptions[]): (string | undefined)[] =>
  template.map((item) => item.role ?? item.type ?? item.label)

describe('buildContextMenuTemplate', () => {
  it('offers the edit commands in a text field, enabled by what Chromium says can be done', () => {
    const template = buildContextMenuTemplate(
      facts({ isEditable: true, editFlags: { ...ALL, canUndo: false, canCut: false, canCopy: false } }),
      () => undefined
    )
    expect(roles(template)).toEqual(['undo', 'redo', 'separator', 'cut', 'copy', 'paste', 'separator', 'selectAll'])
    const enabled: Record<string, boolean | undefined> = {}
    for (const item of template) if (item.role !== undefined) enabled[item.role] = item.enabled
    expect(enabled).toEqual({ undo: false, redo: true, cut: false, copy: false, paste: true, selectAll: true })
  })

  it('puts spelling suggestions first, and each one replaces the misspelled word', () => {
    const replaced: string[] = []
    const template = buildContextMenuTemplate(
      facts({ isEditable: true, misspelledWord: 'promt', dictionarySuggestions: ['prompt', 'prom'] }),
      (word) => replaced.push(word)
    )
    expect(roles(template).slice(0, 4)).toEqual(['prompt', 'prom', 'separator', 'undo'])
    const first = template[0]
    first?.click?.({} as never, undefined, {} as never)
    expect(replaced).toEqual(['prompt'])
  })

  it('offers Copy on selected text outside a field', () => {
    expect(roles(buildContextMenuTemplate(facts({ selectionText: 'some words' }), () => undefined))).toEqual([
      'copy',
      'separator',
      'selectAll'
    ])
  })

  it('offers nothing where there is nothing to edit or copy', () => {
    expect(buildContextMenuTemplate(facts({ selectionText: '   ' }), () => undefined)).toEqual([])
  })
})

describe('attachContextMenu', () => {
  type Listener = (event: unknown, params: ContextMenuParams) => void

  function fakeContents(): { contents: Parameters<typeof attachContextMenu>[0]; fire: Listener; replaced: string[] } {
    let listener: Listener = () => undefined
    const replaced: string[] = []
    const contents = {
      on: (channel: string, handler: Listener) => {
        if (channel === 'context-menu') listener = handler
      },
      replaceMisspelling: (word: string) => replaced.push(word)
    } as unknown as Parameters<typeof attachContextMenu>[0]
    return { contents, fire: (event, params) => listener(event, params), replaced }
  }

  it('pops the menu up over its window on a right-click in a field, and stays quiet elsewhere', () => {
    electron.popups.length = 0
    const { contents, fire } = fakeContents()
    attachContextMenu(contents)

    fire({}, facts() as ContextMenuParams)
    expect(electron.popups).toHaveLength(0)

    fire({}, facts({ isEditable: true }) as ContextMenuParams)
    expect(electron.popups).toHaveLength(1)
    expect(electron.popups[0]?.options).toEqual({ window: electron.window })
    expect(roles(electron.popups[0]?.template ?? [])).toContain('paste')
  })
})
