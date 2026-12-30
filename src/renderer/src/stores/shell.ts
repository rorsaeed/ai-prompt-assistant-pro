import { create } from 'zustand'
import { AppTabs } from '@shared/app-tabs'
import type { DesignStyle } from '@shared/config'
import { clampPanelWidth, layoutFor, type PanelWidth } from '../theme/layout'
import { useConfigStore } from './config'

/**
 * Shell layout mirrors. `_MainScreenState` keeps the persisted widths in local
 * fields, updates them every drag frame, and only writes to disk once the drag
 * ends — with a 400 ms debounce on top so a burst of Ctrl+H presses collapses
 * into one write.
 *
 * Every size the shell lays out at comes from the per-design layout table
 * (`theme/layout.ts`, `DESIGN_LAYOUT[design].shell`). What stays here
 * is design-independent: the two stored widths' defaults, which are the
 * `config.json` defaults in `src/shared/config.ts` and fall inside both designs'
 * ranges.
 */
export const LAYOUT = {
  /** `settings_sidebar_width`'s default. */
  sidebarWidth: 380,
  /** `history_panel_width`'s default. */
  historyPanelWidth: 300
} as const

interface ShellState {
  /**
   * The tab on screen, or null while a page that is not a tab is open: the Settings page
   * selects no tab, and no tab-specific shell behaviour runs on it.
   */
  selectedIndex: number | null
  settingsCollapsed: boolean
  /** The stored `settings_sidebar_width`, as written. Read it through `effectiveSettingsWidth`. */
  settingsWidth: number
  settingsResizing: boolean
  historyVisible: boolean
  /** The stored `history_panel_width`, as written. Read it through `effectiveHistoryWidth`. */
  historyWidth: number
  historyResizing: boolean
  /** `nav_pane_collapsed`: the navigation drawn as its rail by choice. */
  navCollapsed: boolean
  layoutSeeded: boolean
  isMaximized: boolean
  narrowHistoryOpen: boolean
  narrowSettingsOpen: boolean
  /**
   * How many dialogs are open. Stands in for `ModalRoute.of(context).isCurrent`
   * — "anything modal on top owns the keyboard; do
   * not act behind it". A counter rather than a flag because a dialog can open
   * a second one over itself (the browser's delete confirmation, for one).
   */
  modalDepth: number

  seedLayout: (values: ShellLayoutValues) => void
  /**
   * Takes the stored layout again after the whole config was replaced (a settings
   * import or a reset), which `seedLayout`, once per session, would not. It persists nothing: the
   * values are already stored, and a write still waiting would put the old layout back.
   */
  adoptLayout: (values: ShellLayoutValues) => void
  setSelectedIndex: (index: number | null) => void
  setMaximized: (maximized: boolean) => void
  toggleSettingsCollapse: () => void
  toggleHistory: () => void
  toggleNavCollapsed: () => void
  setSettingsResizing: (resizing: boolean) => void
  setHistoryResizing: (resizing: boolean) => void
  /**
   * Widens the settings panel by `growth` px (negative narrows) from where it shows, held to
   * `range`. A drag frame: nothing is written until the drag ends.
   */
  dragSettings: (growth: number, range: PanelWidth) => void
  /** The same for the history width (Signal: the sidebar's). */
  dragHistory: (growth: number, range: PanelWidth) => void
  /**
   * Sets the settings width outright, held to `range`, and persists it through the same
   * debounce as a finished drag: the keyboard steps and the double-click reset of the handle.
   */
  commitSettingsWidth: (width: number, range: PanelWidth) => void
  /** The same for the history width. */
  commitHistoryWidth: (width: number, range: PanelWidth) => void
  /** Sets `nav_pane_collapsed` and persists it (Signal's snap of the sidebar to its rail). */
  setNavCollapsed: (collapsed: boolean) => void
  setNarrowHistoryOpen: (open: boolean) => void
  setNarrowSettingsOpen: (open: boolean) => void
  pushModal: () => void
  popModal: () => void
}

let persistTimer: ReturnType<typeof setTimeout> | null = null

/**
 * Never called from a drag *update* — that fires 60-120 times a second and each
 * write is a JSON re-encode plus a file write.
 */
function persistShellLayout(state: ShellState): void {
  if (persistTimer !== null) clearTimeout(persistTimer)
  persistTimer = setTimeout(() => {
    void useConfigStore.getState().patch({
      history_panel_visible: state.historyVisible,
      history_panel_width: state.historyWidth,
      settings_sidebar_collapsed: state.settingsCollapsed,
      settings_sidebar_width: state.settingsWidth,
      nav_pane_collapsed: state.navCollapsed
    })
  }, 400)
}

/** A stored width as a number the layout can use; anything else reads as the default. */
function storedWidth(value: number, fallback: number): number {
  return Number.isFinite(value) ? value : fallback
}

/** The layout keys of `config.json`, as the shell reads them. */
export interface ShellLayoutValues {
  historyVisible: boolean
  historyWidth: number
  settingsCollapsed: boolean
  settingsWidth: number
  navCollapsed: boolean
}

function layoutFrom(values: ShellLayoutValues): Partial<ShellState> {
  return {
    layoutSeeded: true,
    historyVisible: values.historyVisible,
    historyWidth: storedWidth(values.historyWidth, LAYOUT.historyPanelWidth),
    settingsCollapsed: values.settingsCollapsed,
    settingsWidth: storedWidth(values.settingsWidth, LAYOUT.sidebarWidth),
    navCollapsed: values.navCollapsed
  }
}

export const useShellStore = create<ShellState>((set, get) => ({
  selectedIndex: AppTabs.home,
  settingsCollapsed: false,
  settingsWidth: LAYOUT.sidebarWidth,
  settingsResizing: false,
  historyVisible: true,
  historyWidth: LAYOUT.historyPanelWidth,
  historyResizing: false,
  navCollapsed: false,
  layoutSeeded: false,
  isMaximized: false,
  narrowHistoryOpen: false,
  narrowSettingsOpen: false,
  modalDepth: 0,

  // Seeded once before the first paint so the shell never renders a frame at the
  // default width and then snaps to the saved one.
  // The widths are kept as stored: each design clamps them to its own range when
  // it reads them, so a width set in one design is still sensible in the other
  // and switching back restores it.
  seedLayout: (values) => set((state) => (state.layoutSeeded ? state : layoutFrom(values))),

  adoptLayout: (values) => {
    if (persistTimer !== null) {
      clearTimeout(persistTimer)
      persistTimer = null
    }
    set(layoutFrom(values))
  },

  setSelectedIndex: (index) => set({ selectedIndex: index }),
  setMaximized: (maximized) => set({ isMaximized: maximized }),

  toggleSettingsCollapse: () => {
    set((state) => ({ settingsCollapsed: !state.settingsCollapsed }))
    persistShellLayout(get())
  },

  toggleHistory: () => {
    set((state) => ({ historyVisible: !state.historyVisible }))
    persistShellLayout(get())
  },

  toggleNavCollapsed: () => {
    set((state) => ({ navCollapsed: !state.navCollapsed }))
    persistShellLayout(get())
  },

  setSettingsResizing: (resizing) => {
    set({ settingsResizing: resizing })
    if (!resizing) persistShellLayout(get())
  },

  setHistoryResizing: (resizing) => {
    set({ historyResizing: resizing })
    if (!resizing) persistShellLayout(get())
  },

  // `growth` is how much wider the panel gets. The handle turns the pointer's
  // movement into it, so the panel's edge follows the pointer on either side and
  // in either direction of text. A drag
  // starts from the width on screen, so a stored width outside this design's
  // range is clamped first and only then moved.
  dragSettings: (growth, range) =>
    set((state) => ({
      settingsWidth: clampPanelWidth(clampPanelWidth(state.settingsWidth, range) + growth, range)
    })),

  dragHistory: (growth, range) =>
    set((state) => ({
      historyWidth: clampPanelWidth(clampPanelWidth(state.historyWidth, range) + growth, range)
    })),

  commitSettingsWidth: (width, range) => {
    set({ settingsWidth: clampPanelWidth(width, range) })
    persistShellLayout(get())
  },

  commitHistoryWidth: (width, range) => {
    set({ historyWidth: clampPanelWidth(width, range) })
    persistShellLayout(get())
  },

  setNavCollapsed: (collapsed) => {
    if (get().navCollapsed === collapsed) return
    set({ navCollapsed: collapsed })
    persistShellLayout(get())
  },

  setNarrowHistoryOpen: (open) => set({ narrowHistoryOpen: open }),
  setNarrowSettingsOpen: (open) => set({ narrowSettingsOpen: open }),
  pushModal: () => set((state) => ({ modalDepth: state.modalDepth + 1 })),
  popModal: () => set((state) => ({ modalDepth: Math.max(0, state.modalDepth - 1) }))
}))

/**
 * Tabs that own a session list. The panel renders
 * nothing for the rest, so the shell gives it zero width rather than an empty
 * frame.
 */
export function tabHasHistory(tab: number | null): boolean {
  return tab === AppTabs.chat
}

/** The history width `design` lays out at: the stored width held to its range. */
export function effectiveHistoryWidth(design: DesignStyle, stored: number): number {
  return clampPanelWidth(stored, layoutFor(design).shell.history)
}

/** The settings width `design` lays out at: the stored width held to its range. */
export function effectiveSettingsWidth(design: DesignStyle, stored: number): number {
  return clampPanelWidth(stored, layoutFor(design).shell.settings)
}

/**
 * Where history shows.
 * - `none`: the tab has no history.
 * - `inline`: Signal's history block in the sidebar, Workbench's history card.
 * - `folded`: hidden by the user — Signal's one-row fold inside the sidebar,
 *   Workbench's 48px rail card.
 * - `drawer`: reached through the left drawer — Signal whenever its sidebar is a
 *   rail, Workbench below its inline breakpoint.
 */
export type HistoryPlacement = 'none' | 'inline' | 'folded' | 'drawer'

/**
 * Where the settings sidebar shows: open beside the page, its collapsed rail, or a drawer;
 * `none` while a page that is not a tab is open (the Settings page), which
 * already holds everything the panel configures. `none` writes nothing: the stored flags
 * are left as they are, so leaving the page restores the panel exactly as it was.
 */
export type SettingsPlacement = 'docked' | 'collapsed' | 'drawer' | 'none'

export interface ShellArrangement {
  /** The navigation is drawn as its rail. */
  navRail: boolean
  /** The rail is forced by the window width; `nav_pane_collapsed` is left as it is. */
  navRailForced: boolean
  history: HistoryPlacement
  settings: SettingsPlacement
}

/**
 * The one decision about what goes where, from the window width, the design's row
 * of the layout table and the stored flags. A width compared here, in JavaScript,
 * rather than by a CSS media query, so tests and code agree with the screen.
 */
export function arrangeShell(
  design: DesignStyle,
  windowWidth: number,
  state: {
    /** The tab on screen, or null on a page that is not a tab (no history, no Workspace panel). */
    tab: number | null
    navCollapsed: boolean
    historyVisible: boolean
    settingsCollapsed: boolean
  }
): ShellArrangement {
  const shell = layoutFor(design).shell
  const navRailForced = windowWidth < shell.navRailBelow
  const navRail = navRailForced || state.navCollapsed

  let history: HistoryPlacement
  if (!tabHasHistory(state.tab)) history = 'none'
  else if (shell.navWidthIsHistoryWidth ? navRail : windowWidth < shell.historyInlineMin) {
    history = 'drawer'
  } else history = state.historyVisible ? 'inline' : 'folded'

  const settings: SettingsPlacement =
    state.tab === null
      ? 'none'
      : windowWidth < shell.settingsDrawerBelow
        ? 'drawer'
        : state.settingsCollapsed
          ? 'collapsed'
          : 'docked'

  return { navRail, navRailForced, history, settings }
}
