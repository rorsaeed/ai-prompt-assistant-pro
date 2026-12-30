import { useEffect, useMemo, useRef, useState } from 'react'
import { APP_TAB_LABELS, AppTabs } from '@shared/app-tabs'

import { CUSTOM_THEME_NAME } from '@shared/config'
import {
  UI_ZOOM_DEFAULT,
  UI_ZOOM_PRESETS,
  UI_ZOOM_SHORTCUTS,
  stepUiZoom,
  uiZoomLabel
} from '@shared/ui-zoom'

import { openWriterConversation, startNewConversation } from '../../stores/chat-mode'
import { useConfigStore } from '../../stores/config'

import { useGlobalDialogStore } from '../../stores/global-dialogs'
import { useLocalEnhancerOwnNames } from '../../stores/local-enhancer-models'

import { useShellStore } from '../../stores/shell'

import { DESIGN_CHOICES, DESIGN_LABELS, useDesignChoice, type DesignChoice } from '../../theme/design'
import { useUiZoom } from '../shell/InterfaceSize'
import { LOCAL_ENHANCER_MODELS_TITLE } from '../local-enhancer/LocalEnhancerModelsDialog'
import { visibleSettingsSections, type SettingsSectionId } from '../settings/settings-registry'
import { shortcutLabel } from '../../shortcuts'
import { nextThemeMode } from '../shell/NavPane'
import {
  BoltIcon,
  ChatBubbleOutlineIcon,
  MosaicIcon,
  SearchIcon
} from '../icons'
import { CUSTOM_THEME_LABEL, customAccentSeed } from '../../theme/custom-accent'
import { DESIGN_THEME_IDS, DESIGN_THEME_LABELS, type DesignThemeId } from '../../theme/design-tokens'
import { useResolvedColors } from '../../theme/ThemeProvider'
import { PALETTE_LAYOUT, type PaletteLayout } from '../../theme/layout'
import { patchAppearance } from '../../theme/theme-transition'
import { RippleSurface } from '../Ripple'
import { Dialog } from '../ui/Dialog'
import { Kbd } from '../ui/controls'

/**
 * The original searches conversations plus image, video and skill sessions at
 * once (`_load`); Skills left the app, so the three that
 * remain are indexed.
 *
 * Two kinds are additions: every implemented tab, and the shell's global
 * actions. They are deliberately **query-gated** — with an empty box the
 * palette is still the original's "jump to something recent" view of the
 * fifteen newest sessions, and a tab or an action only appears once it is
 * typed for.
 *
 * It is the kit's `Dialog` with the `kit-palette` chrome (dialogs.css), so it
 * shares the kit's focus trap, focus return and modal registration. One look in every design
 * (Signal's): a 640px sheet with a 52px input row, an Esc keycap, glyph tiles and
 * a footer of key hints, the rows grouped (Recent; or Sessions, Go to, Actions) under small
 * captions. Row and header heights come from `PALETTE_LAYOUT`, and the scroll-into-view
 * arithmetic reads the same numbers (`rowTop`, `scrollToShow`).
 */

const RECENT_LIMIT = 15
const DEBOUNCE_MS = 150

type EntryKind = 'chat' | 'tab' | 'action'

export interface CommandEntry {
  id: string
  label: string
  /** Null for an action that does not change tab. */
  tabIndex: number | null
  subtitle: string | null
  /** More words a search finds it by: what the subtitle says of a model before its id was read as its name. */
  words?: string
  sortKey: number
  kind: EntryKind
  invoke: () => Promise<void>
}

/** `relativeTime`. */
export function relativeTime(when: Date, now: Date = new Date()): string {
  const day = Date.UTC(when.getFullYear(), when.getMonth(), when.getDate())
  const today = Date.UTC(now.getFullYear(), now.getMonth(), now.getDate())
  const days = Math.round((today - day) / 86_400_000)

  if (days <= 0) return 'today'
  if (days === 1) return 'yesterday'
  if (days < 7) return `${days}d ago`
  if (days < 30) return `${Math.floor(days / 7)}w ago`
  if (days < 365) return `${Math.floor(days / 30)}mo ago`
  return `${Math.floor(days / 365)}y ago`
}

function subtitleOf(parts: (string | null | undefined)[]): string | null {
  const kept = parts.filter((p): p is string => typeof p === 'string' && p.length > 0)
  return kept.length === 0 ? null : kept.join(' · ')
}

function messageCountLabel(count: number): string {
  return count === 1 ? '1 message' : `${count} messages`
}

const NOOP = async (): Promise<void> => undefined

/**
 * An action's subtitle naming its chord. The left-to-right mark after the chord keeps one
 * that ends in a symbol ("Ctrl+=") in order when the window is right to left.
 */
function chordSubtitle(chord: string): string {
  return `Action · ${chord}\u200E`
}

/**
 * Every implemented tab, as a jump target. Ordered by `AppTabs`, so a query
 * matching two of them keeps the rail's order.
 */
function tabEntries(): CommandEntry[] {
  return Array.from({ length: AppTabs.count }, (_, index) => ({
    id: `tab:${index}`,
    label: APP_TAB_LABELS[index]!,
    tabIndex: index,
    kind: 'tab' as const,
    subtitle: 'Go to tab',
    sortKey: -index,
    invoke: NOOP
  }))
}

/**
 * The shell's global actions — everything the nav footer, the title bar and the
 * app-level accelerators can do, reachable by name.
 */
function actionEntries(
  onOpenShortcuts: () => void,
  choice: DesignChoice,
  /** The theme in use: a preset's id (an unknown stored name reads as `signature`), or `null` while the custom theme is. */
  themeName: DesignThemeId | null,
  /** The colour the custom theme starts from (`customAccentSeed`). */
  customSeed: string,
  /** The interface size in use, `ui_zoom`. */
  uiZoom: number,
  /** Opens the Settings page, at a section when one is named. */
  onOpenSettings: (section?: SettingsSectionId) => void,
  /** "Toggle Settings Sidebar": the shell's, which changes nothing on the Settings page. */
  onToggleSettings: () => void,
): CommandEntry[] {
  const action = (
    id: string,
    label: string,
    tabIndex: number | null,
    run: () => void,
    subtitle = 'Action'
  ): CommandEntry => ({
    id: `action:${id}`,
    label,
    tabIndex,
    kind: 'action',
    subtitle,
    sortKey: -1_000,
    invoke: async () => {
      run()
    }
  })

  return [
    action('new-chat', 'New Chat', AppTabs.chat, () => {
      startNewConversation()
    }),
    action('recommended-models', 'Recommended Models', null, () => {
      useGlobalDialogStore.getState().openRecommendedModels()
    }),
    // Every text model of the app's own engine: what is here, what can be downloaded, the user's files.
    action('text-models', LOCAL_ENHANCER_MODELS_TITLE, null, () => {
      useGlobalDialogStore.getState().openTextModels()
    }),
    action('shortcuts', 'Keyboard Shortcuts', null, onOpenShortcuts),
    // The Settings page, and each of its sections that has settings, by name.
    action('open-settings', 'Open Settings', null, () => onOpenSettings(), chordSubtitle(shortcutLabel('openSettings'))),
    action('about', 'About', null, () => {
      useGlobalDialogStore.getState().openAbout()
    }),
    action('toggle-history', 'Toggle History Panel', null, () => {
      useShellStore.getState().toggleHistory()
    }),
    action('toggle-settings', 'Toggle Settings Sidebar', null, onToggleSettings),
    // The sections come after the actions above: the palette keeps this order for
    // what a query matches, and a section's name ("Storage & data") must not take the first
    // place, and Enter, from an action it matches less well.
    ...visibleSettingsSections().map((section) =>
      action(`settings-${section.id}`, `Settings: ${section.label}`, null, () => onOpenSettings(section.id), 'Settings section')
    ),
    action('cycle-theme', 'Cycle Theme Mode', null, () => {
      const config = useConfigStore.getState()
      // No control to grow from once the palette has closed: the window cross-fades.
      void patchAppearance({ theme_mode: nextThemeMode(config.config?.theme_mode ?? 'system') }, null)
    }),
    // One entry per visual identity and skin, so each is
    // reachable by name. The subtitle marks the one in use; choosing it again is a no-op.
    ...DESIGN_CHOICES.map((id) =>
      action(
        `design-${id}`,
        `Design: ${DESIGN_LABELS[id]}`,
        null,
        () => {
          if (id !== choice) void patchAppearance({ design_style: id }, null)
        },
        id === choice ? 'Action · Current design' : 'Action'
      )
    ),
    // And one per theme, so a palette of colours is reachable by name too.
    ...DESIGN_THEME_IDS.map((id) =>
      action(
        `theme-${id}`,
        `Theme: ${DESIGN_THEME_LABELS[id]}`,
        null,
        () => {
          if (id !== themeName) void patchAppearance({ theme_name: id }, null)
        },
        id === themeName ? 'Action · Current theme' : 'Action'
      )
    ),
    // The custom theme: the stored colour, or the accent in use until one is picked.
    action(
      'theme-custom',
      `Theme: ${CUSTOM_THEME_LABEL}`,
      null,
      () => {
        if (themeName !== null) {
          void patchAppearance({ theme_name: CUSTOM_THEME_NAME, custom_accent_color: customSeed }, null)
        }
      },
      themeName === null ? 'Action · Current theme' : 'Action'
    ),
    // The interface size: a step either way, the default, and each preset by name.
    action(
      'zoom-in',
      'Zoom In',
      null,
      () => setUiZoom(stepUiZoom(uiZoom, 'in')),
      chordSubtitle(UI_ZOOM_SHORTCUTS.in)
    ),
    action(
      'zoom-out',
      'Zoom Out',
      null,
      () => setUiZoom(stepUiZoom(uiZoom, 'out')),
      chordSubtitle(UI_ZOOM_SHORTCUTS.out)
    ),
    action(
      'zoom-reset',
      'Reset Zoom',
      null,
      () => setUiZoom(UI_ZOOM_DEFAULT),
      chordSubtitle(UI_ZOOM_SHORTCUTS.reset)
    ),
    ...UI_ZOOM_PRESETS.map((preset) =>
      action(
        `ui-zoom-${String(preset)}`,
        `Interface Size: ${uiZoomLabel(preset)}`,
        null,
        () => setUiZoom(preset),
        preset === uiZoom ? 'Action · Current size' : 'Action'
      )
    )
  ]

  /** Stores a size; the same size again, or a step past a limit, is a no-op. */
  function setUiZoom(next: number): void {
    if (next !== uiZoom) void useConfigStore.getState().patch({ ui_zoom: next })
  }
}

/** A run of rows under one caption. `start` is the index of its first row in the flat list. */
export interface PaletteGroup {
  readonly key: string
  readonly title: string
  readonly start: number
  readonly count: number
}

const GROUP_TITLES: Record<'recent' | 'sessions' | 'tabs' | 'actions', string> = {
  recent: 'Recent',
  sessions: 'Sessions',
  tabs: 'Go to',
  actions: 'Actions'
}

function groupKeyOf(kind: EntryKind, queried: boolean): keyof typeof GROUP_TITLES {
  if (kind === 'tab') return 'tabs'
  if (kind === 'action') return 'actions'
  return queried ? 'sessions' : 'recent'
}

/**
 * The visible rows cut into their groups. The rows arrive already ordered sessions, tabs,
 * actions (`visible`), so each group is one contiguous run.
 */
export function groupEntries(entries: readonly CommandEntry[], queried: boolean): PaletteGroup[] {
  const groups: PaletteGroup[] = []
  entries.forEach((entry, index) => {
    const key = groupKeyOf(entry.kind, queried)
    const last = groups[groups.length - 1]
    if (last !== undefined && last.key === key) {
      groups[groups.length - 1] = { ...last, count: last.count + 1 }
    } else {
      groups.push({ key, title: GROUP_TITLES[key], start: index, count: 1 })
    }
  })
  return groups
}

/** The top of row `index` inside the list's scrolling box, px. */
export function rowTop(index: number, groups: readonly PaletteGroup[], layout: PaletteLayout): number {
  let top = layout.listPaddingBlock
  for (const group of groups) {
    top += layout.groupHeaderHeight
    if (index < group.start + group.count) return top + (index - group.start) * layout.rowHeight
    top += group.count * layout.rowHeight
  }
  return top
}

/**
 * The scroll offset that brings row `index` fully into a box `clientHeight` tall, scrolled to
 * `scrollTop` now, moving as little as possible. The first row of a group brings its caption
 * along, and the first and last rows bring the list's padding along.
 */
export function scrollToShow(
  index: number,
  groups: readonly PaletteGroup[],
  layout: PaletteLayout,
  scrollTop: number,
  clientHeight: number,
  rowCount: number
): number {
  const top = rowTop(index, groups, layout)
  const leading =
    index === 0 ? 0 : groups.some((g) => g.start === index) ? top - layout.groupHeaderHeight : top
  const bottom = top + layout.rowHeight + (index === rowCount - 1 ? layout.listPaddingBlock : 0)
  if (leading < scrollTop) return leading
  if (bottom > scrollTop + clientHeight) return Math.max(0, bottom - clientHeight)
  return scrollTop
}

function KindIcon({ kind, size }: { kind: EntryKind; size: number }): React.JSX.Element {
  if (kind === 'tab') return <MosaicIcon size={size} />
  if (kind === 'action') return <BoltIcon size={size} />
  return <ChatBubbleOutlineIcon size={size} />
}

export function CommandPalette({
  open,
  onClose,
  onNavigate,
  onOpenShortcuts,
  onOpenSettings,
  onToggleSettings,
  entriesOverride
}: {
  open: boolean
  onClose: () => void
  onNavigate: (tabIndex: number) => void
  onOpenShortcuts?: () => void
  /** Opens the Settings page, at a section when one is named. */
  onOpenSettings?: (section?: SettingsSectionId) => void
  /**
   * "Toggle Settings Sidebar": the shell's handler, which leaves the stored flag
   * alone on the Settings page. Without one, the stored flag flips, as it always has.
   */
  onToggleSettings?: () => void
  /** Supplied by tests so they need no database. */
  entriesOverride?: CommandEntry[]
}): React.JSX.Element {
  // No store subscription here: one re-ran the load below (emptying the query and the list) on
  // every change, which a studio's progress makes several times a second during a long local run
  //, and a chat's stream on every token.
  const [entries, setEntries] = useState<CommandEntry[] | null>(entriesOverride ?? null)
  const [rawQuery, setRawQuery] = useState('')
  const [query, setQuery] = useState('')
  const [selected, setSelected] = useState(0)
  const inputRef = useRef<HTMLInputElement | null>(null)
  const listRef = useRef<HTMLDivElement | null>(null)
  const debounce = useRef<ReturnType<typeof setTimeout> | null>(null)
  const mounted = useRef(true)

  // The load below awaits four IPC round trips; the palette can close, and in a
  // test the whole tree can go away, before they land.
  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
      if (debounce.current !== null) clearTimeout(debounce.current)
    }
  }, [])

  useEffect(() => {
    if (!open || entriesOverride !== undefined) return
    setEntries(null)
    setRawQuery('')
    setQuery('')
    setSelected(0)
    void (async () => {
      const [conversations, stats] = await Promise.all([
        window.api.conversations.list(),
        window.api.conversations.stats()
      ])
      if (!mounted.current) return
      setEntries([
        ...conversations.map((c): CommandEntry => ({
          id: `chat:${c.id}`,
          label: c.title,
          tabIndex: AppTabs.chat,
          kind: 'chat',
          subtitle: subtitleOf([
            stats[c.id]?.model,
            messageCountLabel(stats[c.id]?.messageCount ?? 0),
            relativeTime(new Date(c.modifiedAt))
          ]),
          sortKey: c.modifiedAt,
          invoke: () => openWriterConversation(c.id)
        }))
      ])
    })()
  }, [open, entriesOverride])

  const choice = useDesignChoice()
  const active = useResolvedColors()
  const themeName = active.customAccent === null ? active.themeId : null
  const customSeed = customAccentSeed(
    useConfigStore((s) => s.config?.custom_accent_color),
    active.colors.accent
  )
  const uiZoom = useUiZoom()
  const layout = PALETTE_LAYOUT
  const commands = useMemo(
    () => [
      ...tabEntries(),
      ...actionEntries(
        onOpenShortcuts ?? (() => undefined),
        choice,
        themeName,
        customSeed,
        uiZoom,
        onOpenSettings ?? (() => undefined),
        onToggleSettings ?? (() => useShellStore.getState().toggleSettingsCollapse())
      )
    ],
    [onOpenShortcuts, onOpenSettings, onToggleSettings, choice, themeName, customSeed, uiZoom]
  )

  // A conversation answered by one of the user's own files names the file, never its id. Here and not in the
  // load above, so a name read while the palette is open takes its place without emptying the query or the list.
  const ownNames = useLocalEnhancerOwnNames()
  const named = useMemo(
    () => (entries ?? []).map((e) => (e.subtitle === null ? e : { ...e, subtitle: ownNames(e.subtitle), words: e.subtitle })),
    [entries, ownNames]
  )

  const visible = useMemo(() => {
    const all = named
    const q = query.toLowerCase()
    const matches = (e: CommandEntry): boolean =>
      [e.label, e.subtitle, e.words].some((text) => text?.toLowerCase().includes(q) === true)

    const sessions = all
      .filter((e) => q.length === 0 || matches(e))
      .sort((a, b) => b.sortKey - a.sortKey)

    // An empty query is a "jump to something recent" view, not a dump of
    // everything the user has ever created — and not a list of every tab.
    if (query.length === 0) {
      return sessions.length > RECENT_LIMIT ? sessions.slice(0, RECENT_LIMIT) : sessions
    }
    return [...sessions, ...commands.filter(matches)]
  }, [named, query, commands])

  const groups = useMemo(() => groupEntries(visible, query.length > 0), [visible, query])
  const current = visible.length === 0 ? -1 : Math.min(Math.max(selected, 0), visible.length - 1)

  const move = (delta: number): void => {
    if (visible.length === 0) return
    const next = (current + delta + visible.length) % visible.length
    const container = listRef.current
    if (container !== null) {
      container.scrollTop = scrollToShow(
        next,
        groups,
        layout,
        container.scrollTop,
        container.clientHeight,
        visible.length
      )
    }
    setSelected(next)
  }

  const invoke = (index: number): void => {
    const entry = visible[index]
    if (entry === undefined) return
    if (entry.tabIndex !== null) onNavigate(entry.tabIndex)
    onClose()
    void entry.invoke()
  }

  const glyphSize = 16
  const optionId = (index: number): string => `command-palette-option-${index}`

  return (
    <Dialog
      open={open}
      onClose={onClose}
      label="Search everything"
      testId="command-palette"
      className="kit-palette"
      maxWidth={layout.width}
      maxHeight={layout.maxHeight}
      initialFocus={inputRef}
    >
      <div className="pal-search">
        <SearchIcon size={20} className="pal-search-glyph" />
        <input
          ref={inputRef}
          data-testid="command-palette-input"
          aria-label="Search everything"
          role="combobox"
          aria-expanded="true"
          aria-controls="command-palette-list"
          aria-autocomplete="list"
          aria-activedescendant={current < 0 ? undefined : optionId(current)}
          placeholder="Type to search…"
          dir="auto"
          value={rawQuery}
          className="pal-input"
          onChange={(event) => {
            const value = event.target.value
            setRawQuery(value)
            if (debounce.current !== null) clearTimeout(debounce.current)
            debounce.current = setTimeout(() => {
              debounce.current = null
              if (!mounted.current) return
              setQuery(value)
              setSelected(0)
              if (listRef.current !== null) listRef.current.scrollTop = 0
            }, DEBOUNCE_MS)
          }}
          onKeyDown={(event) => {
            // Arrow keys and Enter are handled here rather than by the
            // global handler so they move the selection instead of the text
            // caret while the field keeps focus.
            if (event.key === 'ArrowDown') {
              event.preventDefault()
              move(1)
            } else if (event.key === 'ArrowUp') {
              event.preventDefault()
              move(-1)
            } else if (event.key === 'Enter') {
              event.preventDefault()
              invoke(current)
            }
          }}
        />
        <Kbd className="pal-esc">Esc</Kbd>
      </div>
      <div
        ref={listRef}
        id="command-palette-list"
        role="listbox"
        aria-label="Results"
        data-testid="command-palette-list"
        className="pal-list"
        style={{ paddingBlock: layout.listPaddingBlock }}
      >
        {entries === null ? (
          <p className="pal-empty" role="status">
            Loading…
          </p>
        ) : visible.length === 0 ? (
          <p className="pal-empty" role="status">
            {query.length === 0 ? 'Nothing recent yet' : `Nothing matches “${query}”`}
          </p>
        ) : (
          groups.map((group) => (
            <div key={group.key} role="group" aria-label={group.title}>
              <div className="pal-group" aria-hidden="true" style={{ height: layout.groupHeaderHeight }}>
                {group.title}
              </div>
              {visible.slice(group.start, group.start + group.count).map((entry, offset) => {
                const index = group.start + offset
                return (
                  <RippleSurface
                    key={entry.id}
                    id={optionId(index)}
                    role="option"
                    aria-selected={index === current}
                    data-testid={`palette-row-${entry.id}`}
                    className="pal-row"
                    style={{ height: layout.rowHeight }}
                    onMouseEnter={() => setSelected(index)}
                    onClick={() => invoke(index)}
                  >
                    <span className="pal-row-glyph" aria-hidden="true">
                      <KindIcon kind={entry.kind} size={glyphSize} />
                    </span>
                    <span className="pal-row-text">
                      <span className="pal-row-label" dir="auto">
                        {entry.label}
                      </span>
                      {entry.subtitle !== null ? <span className="pal-row-sub">{entry.subtitle}</span> : null}
                    </span>
                  </RippleSurface>
                )
              })}
            </div>
          ))
        )}
      </div>
      <div className="pal-foot" aria-hidden="true">
        <span>
          <Kbd>↑</Kbd>
          <Kbd>↓</Kbd>
          navigate
        </span>
        <span>
          <Kbd>↵</Kbd>
          open
        </span>
        <span>
          <Kbd>Esc</Kbd>
          close
        </span>
      </div>
    </Dialog>
  )
}
