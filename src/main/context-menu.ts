import { BrowserWindow, Menu } from 'electron'
import type { ContextMenuParams, MenuItemConstructorOptions, WebContents } from 'electron'

/**
 * The right-click menu of a text field or a selection.
 *
 * Electron shows no context menu of its own: without this, no input in the app offered Cut,
 * Copy, Paste or Select all on a right-click. The items are Electron's built-in roles, so they
 * act on whatever the renderer has focused, and their `enabled` follows Chromium's edit flags.
 * A renderer handler that calls `preventDefault` (the PromptFill bank chips, the storyboard
 * shot menu) stops Chromium from raising `context-menu`, so those keep their own menus.
 */
export type ContextMenuFacts = Pick<
  ContextMenuParams,
  'isEditable' | 'editFlags' | 'selectionText' | 'misspelledWord' | 'dictionarySuggestions'
>

export function buildContextMenuTemplate(
  params: ContextMenuFacts,
  replaceMisspelling: (word: string) => void
): MenuItemConstructorOptions[] {
  const flags = params.editFlags
  if (params.isEditable) {
    const suggestions: MenuItemConstructorOptions[] =
      params.misspelledWord.length > 0 && params.dictionarySuggestions.length > 0
        ? [
            ...params.dictionarySuggestions.map(
              (word): MenuItemConstructorOptions => ({ label: word, click: () => replaceMisspelling(word) })
            ),
            { type: 'separator' }
          ]
        : []
    return [
      ...suggestions,
      { role: 'undo', label: 'Undo', enabled: flags.canUndo },
      { role: 'redo', label: 'Redo', enabled: flags.canRedo },
      { type: 'separator' },
      { role: 'cut', label: 'Cut', enabled: flags.canCut },
      { role: 'copy', label: 'Copy', enabled: flags.canCopy },
      { role: 'paste', label: 'Paste', enabled: flags.canPaste },
      { type: 'separator' },
      { role: 'selectAll', label: 'Select all', enabled: flags.canSelectAll }
    ]
  }
  if (params.selectionText.trim().length > 0) {
    return [
      { role: 'copy', label: 'Copy', enabled: flags.canCopy },
      { type: 'separator' },
      { role: 'selectAll', label: 'Select all', enabled: flags.canSelectAll }
    ]
  }
  return []
}

/** Shows the menu above on every right-click in `webContents` that has something to offer. */
export function attachContextMenu(webContents: WebContents): void {
  webContents.on('context-menu', (_event, params) => {
    const template = buildContextMenuTemplate(params, (word) => webContents.replaceMisspelling(word))
    if (template.length === 0) return
    const window = BrowserWindow.fromWebContents(webContents) ?? undefined
    Menu.buildFromTemplate(template).popup(window === undefined ? {} : { window })
  })
}
