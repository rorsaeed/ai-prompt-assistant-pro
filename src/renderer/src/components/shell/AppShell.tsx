import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent } from 'react'
import { Outlet, useLocation, useNavigate } from 'react-router-dom'
import { APP_TAB_ROUTES, AppTabs, tabIndexForPath } from '@shared/app-tabs'
import {
  arrangeShell,
  effectiveHistoryWidth,
  effectiveSettingsWidth,
  useShellStore
} from '../../stores/shell'

import { useChatStore } from '../../stores/chat'
import { startNewConversation } from '../../stores/chat-mode'

import { PageDropContext, type PageDropState } from './page-drop'
import { useRecordLastTabRoute } from './last-tab-route'
import { useNotificationOpen } from './notification-open'
import { useConfigStore } from '../../stores/config'

import { useSvgStore } from '../../stores/svg'
import { useBulkAnalysisStore } from '../../stores/bulk-analysis'

import { matchAppShortcut, matchTabShortcut } from '../../shortcuts'
import { useDesign } from '../../theme/design'
import { layoutFor } from '../../theme/layout'
import { patchAppearance } from '../../theme/theme-transition'
import { handleChatDroppedFiles, resolveDroppedFiles } from '../chat/drop'

import { handleSvgDroppedFiles } from '../svg/drop'

import { showSnackbar } from '../ui/Snackbar'
import { BlockIcon, CloseIcon, HistoryIcon, UploadFileIcon } from '../icons'
import { HistoryPanel, CollapsedHistoryRail } from '../history/HistoryPanel'
import { Sidebar } from '../sidebar/Sidebar'
import { CollapsedSettingsRail } from '../sidebar/CollapsedSettingsRail'
import { CommandPalette } from '../dialogs/CommandPalette'
import { GlobalDialogHost } from '../dialogs/GlobalDialogHost'

import { KeyboardShortcutsDialog } from '../dialogs/KeyboardShortcutsDialog'

import { isSettingsPath, settingsRoute, SETTINGS_ROUTE, type SettingsSectionId } from '../settings/settings-registry'

import { Drawer } from '../ui/Drawer'
import { Kbd } from '../ui/feedback'
import { RippleButton } from '../Ripple'
import { useGlobalDialogStore } from '../../stores/global-dialogs'
import { NavFooter, NavPane, nextThemeMode } from './NavPane'
import { ResizeHandle } from './ResizeHandle'
import { TitleBar } from './TitleBar'

/**
 * Port of `_MainScreenState.build`, drawn as either
 * design's window frame.
 *
 * Every slot stays present — a hidden panel renders at zero width rather than
 * being removed — because dropping a child would tear down the page body's
 * subtree and lose chat scroll position and unsent text.
 * React's reconciler has the same property, so the structure is preserved for the
 * same reason, and it is one structure for both designs and every window width:
 * the grid in shell.css places the same children differently per design, and a
 * panel that becomes a drawer leaves its slot at zero width. Switching design, or
 * crossing a breakpoint, never moves the page body in the tree.
 */

/** What a tab does with the files dragged over it. */
function dropMessageForTab(tab: number | null): string {
  if (tab === null) return 'Settings does not accept dropped files'
  if (tab === AppTabs.chat) return 'Drop images or videos into chat'
  if (tab === AppTabs.svgStudio) return 'Drop a reference image for SVG generation'
  return 'This tab does not accept dropped files'
}

function tabAcceptsDrops(tab: number | null): boolean {
  return tab === AppTabs.chat || tab === AppTabs.svgStudio
}

/**
 * The drag overlay from `_wrapWithDropTarget`, drawn as
 * each design's drop treatment: a veil of
 * `--surface-glass` blurred 3px over the page card, and a centred card naming what
 * the tab does with the files. Signal's card is dashed in `--accent-text` with a
 * bobbing upload glyph; Workbench's "shield" is a raised card with a floating 28px
 * glyph. A tab that takes no files gets the refusal: Signal's `--line-strong`
 * border and blocked glyph, Workbench's ✕. The paint is shell.css's.
 */
function DropOverlay({
  accepts,
  message
}: {
  accepts: boolean
  message: string
}): React.JSX.Element {
  const design = useDesign()
  const refuseGlyph = design === 'workbench' ? <CloseIcon /> : <BlockIcon />
  return (
    <div
      className="shell-drop-veil motion-scrim-in"
      data-accepts={accepts ? 'true' : 'false'}
      data-testid="shell-drop-overlay"
    >
      <div className="shell-drop-card" role="status">
        <span className={`shell-drop-glyph${accepts ? ' motion-drop-icon' : ''}`} aria-hidden>
          {accepts ? <UploadFileIcon /> : refuseGlyph}
        </span>
        <p className="shell-drop-message">{message}</p>
      </div>
    </div>
  )
}

/**
 * Signal's history block folded to one row inside the full sidebar: the `collapsed-history-rail` group with its expand control.
 */
function HistoryFoldRow({ onExpand }: { onExpand: () => void }): React.JSX.Element {
  return (
    <div role="group" aria-label="History" className="shell-history-fold" data-testid="collapsed-history-rail">
      <RippleButton
        aria-label="History"
        aria-keyshortcuts="Control+H"
        data-testid="rail-expand-history"
        onClick={onExpand}
        className="shell-history-fold-btn kit-focus"
      >
        <HistoryIcon size={15} />
        <span>History</span>
        <Kbd>Ctrl+H</Kbd>
      </RippleButton>
    </div>
  )
}

function useWindowWidth(): number {
  const [width, setWidth] = useState(() =>
    typeof window === 'undefined' ? 1400 : window.innerWidth
  )
  useEffect(() => {
    const onResize = (): void => setWidth(window.innerWidth)
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [])
  return width
}

export function AppShell(): React.JSX.Element {
  const navigate = useNavigate()
  const location = useLocation()
  const config = useConfigStore((s) => s.config)
  // The tab "First tab: Last used" reopens.
  useRecordLastTabRoute(location.pathname)
  // A clicked notification opens the tab (and conversation) its work belongs to.
  const navigateTo = useCallback(
    (route: string) => {
      void navigate(route)
    },
    [navigate]
  )
  useNotificationOpen(navigateTo)
  const width = useWindowWidth()

  // Individual selectors, not the whole store: a store-object subscription
  // changes identity on every `set`, which would make the sync effects below
  // re-run forever.
  const settingsCollapsed = useShellStore((s) => s.settingsCollapsed)
  const settingsWidth = useShellStore((s) => s.settingsWidth)
  const settingsResizing = useShellStore((s) => s.settingsResizing)
  const historyVisible = useShellStore((s) => s.historyVisible)
  const historyWidth = useShellStore((s) => s.historyWidth)
  const historyResizing = useShellStore((s) => s.historyResizing)
  const narrowHistoryOpen = useShellStore((s) => s.narrowHistoryOpen)
  const narrowSettingsOpen = useShellStore((s) => s.narrowSettingsOpen)
  const navCollapsed = useShellStore((s) => s.navCollapsed)

  const setSelectedIndex = useShellStore((s) => s.setSelectedIndex)
  const seedLayout = useShellStore((s) => s.seedLayout)
  const toggleHistory = useShellStore((s) => s.toggleHistory)
  const toggleSettingsCollapse = useShellStore((s) => s.toggleSettingsCollapse)
  const toggleNavCollapsed = useShellStore((s) => s.toggleNavCollapsed)
  const setHistoryResizing = useShellStore((s) => s.setHistoryResizing)
  const setSettingsResizing = useShellStore((s) => s.setSettingsResizing)
  const dragHistory = useShellStore((s) => s.dragHistory)
  const dragSettings = useShellStore((s) => s.dragSettings)
  const commitHistoryWidth = useShellStore((s) => s.commitHistoryWidth)
  const commitSettingsWidth = useShellStore((s) => s.commitSettingsWidth)
  const setNavCollapsed = useShellStore((s) => s.setNavCollapsed)
  const setNarrowHistoryOpen = useShellStore((s) => s.setNarrowHistoryOpen)
  const setNarrowSettingsOpen = useShellStore((s) => s.setNarrowSettingsOpen)

  const isGenerating = useChatStore((s) => s.isGenerating)
  const cancelGeneration = useChatStore((s) => s.cancelGeneration)

  const [paletteOpen, setPaletteOpen] = useState(false)
  const [shortcutsOpen, setShortcutsOpen] = useState(false)

  // The Settings page is a route, not a tab: while it is open no tab is
  // selected, so no tab's behaviour (its history, its drops, Ctrl+N, Esc) runs, and the
  // history and Workspace panels step aside without their stored flags being touched.
  const onSettingsPage = isSettingsPath(location.pathname)
  const selectedIndex = onSettingsPage ? null : tabIndexForPath(location.pathname)

  useEffect(() => {
    setSelectedIndex(selectedIndex)
  }, [selectedIndex, setSelectedIndex])

  // Seeded once, before the first paint, so the shell never renders at the
  // default width and then snaps to the saved one.
  useEffect(() => {
    if (config === null) return
    seedLayout({
      historyVisible: config.history_panel_visible,
      historyWidth: config.history_panel_width,
      settingsCollapsed: config.settings_sidebar_collapsed,
      settingsWidth: config.settings_sidebar_width,
      navCollapsed: config.nav_pane_collapsed
    })
  }, [config, seedLayout])

  const design = useDesign()
  const shell = layoutFor(design).shell
  const arrangement = arrangeShell(design, width, {
    tab: selectedIndex,
    navCollapsed,
    historyVisible,
    settingsCollapsed
  })

  // The stored widths, held to this design's ranges.
  const historyW = effectiveHistoryWidth(design, historyWidth)
  const settingsW = effectiveSettingsWidth(design, settingsWidth)
  // Signal's sidebar is as wide as its history; Workbench's nav has a width of its own.
  const navW = arrangement.navRail
    ? shell.navRailWidth
    : shell.navWidthIsHistoryWidth
      ? historyW
      : shell.navWidth

  const historyInSidebar = shell.navWidthIsHistoryWidth
  const historySlotWidth =
    arrangement.history === 'inline'
      ? historyInSidebar
        ? navW
        : historyW
      : arrangement.history === 'folded'
        ? historyInSidebar
          ? navW
          : shell.collapsedRailWidth
        : 0
  const settingsSlotWidth =
    arrangement.settings === 'docked'
      ? settingsW
      : arrangement.settings === 'collapsed'
        ? shell.collapsedRailWidth
        : 0

  // The width each panel lays out at, independent of the width its slot is
  // currently animating through — the `OverflowBox` min/max constraints. The
  // slot's own padding (Signal's sidebar) or border (Workbench's cards) comes off.
  const historyPanelWidth = historyInSidebar ? navW - 2 * shell.gutter : historyW - 2
  const settingsPanelWidth = historyInSidebar ? settingsW : settingsW - 2

  /**
   * Flutter destroys the narrow `Scaffold` when the window widens,
   * taking its drawers with it. A drawer here closes
   * once its panel has a place on screen again.
   */
  const historyDrawer = arrangement.history === 'drawer'
  const settingsDrawer = arrangement.settings === 'drawer'
  useEffect(() => {
    if (!historyDrawer) setNarrowHistoryOpen(false)
  }, [historyDrawer, setNarrowHistoryOpen])
  useEffect(() => {
    if (!settingsDrawer) setNarrowSettingsOpen(false)
  }, [settingsDrawer, setNarrowSettingsOpen])

  /**
   * `Ctrl+H` and the title-bar history toggle: with
   * history inline (or folded) they flip `history_panel_visible`; where history
   * is a drawer they open or close it. Ctrl+H does nothing on a tab without
   * history; the toggle there flips the stored preference, as it always has.
   */
  const toggleHistoryFor = useCallback(
    (source: 'shortcut' | 'button') => {
      const state = useShellStore.getState()
      if (arrangement.history === 'drawer') state.setNarrowHistoryOpen(!state.narrowHistoryOpen)
      else if (arrangement.history !== 'none' || source === 'button') toggleHistory()
    },
    [arrangement.history, toggleHistory]
  )

  /** `Ctrl+B` and the title-bar settings toggle: collapse when docked, else the drawer. */
  const toggleSettings = useCallback(() => {
    const state = useShellStore.getState()
    // The Settings page shows no Workspace panel, and pressing for one changes nothing stored.
    if (arrangement.settings === 'none') return
    if (arrangement.settings === 'drawer') state.setNarrowSettingsOpen(!state.narrowSettingsOpen)
    else toggleSettingsCollapse()
  }, [arrangement.settings, toggleSettingsCollapse])

  /**
   * The palette's "Toggle Settings Sidebar" flips the stored flag, as it always has, except on
   * the Settings and setup pages: there the Workspace panel steps aside and, as with Ctrl+B and the
   * title bar's toggle, nothing stored changes.
   */
  const toggleSettingsFromPalette = useCallback(() => {
    if (!onSettingsPage) toggleSettingsCollapse()
  }, [onSettingsPage, toggleSettingsCollapse])

  /**
   * The title bar's navigation toggle sets `nav_pane_collapsed`. While the window
   * is too narrow for the full pane the rail is forced, the key is left alone and
   * a toast says why.
   */
  const toggleNav = useCallback(() => {
    if (arrangement.navRailForced) {
      showSnackbar('The navigation stays a rail while the window is this narrow')
      return
    }
    toggleNavCollapsed()
  }, [arrangement.navRailForced, toggleNavCollapsed])

  const goToTab = useCallback(
    (index: number) => {
      const route = APP_TAB_ROUTES[index]
      if (route !== undefined) void navigate(route)
    },
    [navigate]
  )

  /**
   * The Settings page, at a section or (none given) at the first one that has settings.
   * Already on the page with no section named, it stays on the section that is open.
   */
  const openSettings = useCallback(
    (section?: SettingsSectionId) => {
      if (section === undefined && onSettingsPage) return
      void navigate(settingsRoute(section))
    },
    [navigate, onSettingsPage]
  )

  /**
   * A global handler rather than focus-based dispatch — see the note in
   * app_shortcuts.dart for why `Shortcuts` does not work for an app-level
   * accelerator here.
   */
  useEffect(() => {
    const handler = (event: KeyboardEvent): void => {
      // Anything modal on top owns the keyboard; do
      // not act behind it. Base UI traps focus but not window-level listeners,
      // so without this Ctrl+1-9 navigates the tab under an open dialog.
      //
      // An open drawer counts as modal too, with one
      // exception: Ctrl+H and Ctrl+B still close (or swap) the drawers they open,
      // as section 4 says, so the counter is read net of the open drawers.
      const state = useShellStore.getState()
      const openDrawers =
        (historyDrawer && state.narrowHistoryOpen ? 1 : 0) +
        (settingsDrawer && state.narrowSettingsOpen ? 1 : 0)
      if (state.modalDepth > openDrawers) return

      const tabIndex = matchTabShortcut(event)
      const shortcut = tabIndex === null ? matchAppShortcut(event) : null
      if (tabIndex === null && shortcut === null) return
      if (
        (openDrawers > 0 || state.modalDepth > 0) &&
        shortcut !== 'toggleHistory' &&
        shortcut !== 'toggleSettings'
      ) {
        return
      }

      if (tabIndex !== null) {
        event.preventDefault()
        goToTab(tabIndex)
        return
      }

      switch (shortcut) {
        case 'commandPalette':
          event.preventDefault()
          setPaletteOpen(true)
          return
        case 'toggleHistory':
          event.preventDefault()
          toggleHistoryFor('shortcut')
          return
        case 'toggleSettings':
          event.preventDefault()
          toggleSettings()
          return
        case 'newSession':
          event.preventDefault()
          // Ctrl+N means "new" in terms of whatever the active tab creates.
          if (selectedIndex === AppTabs.chat) startNewConversation()
          return
        case 'showShortcuts':
          event.preventDefault()
          setShortcutsOpen(true)
          return
        case 'openSettings':
          event.preventDefault()
          // Already there: the chord takes the user to the page's search instead.
          if (onSettingsPage) {
            document.querySelector<HTMLElement>('[data-testid="settings-page-search"]')?.focus()
          } else openSettings()
          return
        case 'cancelGeneration':
          // The only conditional shortcut: an unclaimed Esc still has to close
          // overlays, so this reports whether it acted.
          if (selectedIndex === AppTabs.chat && isGenerating) {
            event.preventDefault()
            cancelGeneration()
          } else if (
            // `_cancelForCurrentTab`'s SVG branch.
            // SVG Studio has no provider, so Flutter reaches it through
            // `SvgGenerationScreenController`; the store is that seam here.
            selectedIndex === AppTabs.svgStudio &&
            useSvgStore.getState().isGenerating
          ) {
            event.preventDefault()
            useSvgStore.getState().cancelGeneration()
          } else if (
            // Bulk Analysis has no Dart-side keyboard binding of its own — the
            // Stop button and the global Esc both route to
            // `GenerationStateProvider.cancelGeneration` in the original
            //, the same shared seam every
            // other tab's Esc handling goes through here.
            selectedIndex === AppTabs.bulkAnalysis &&
            useBulkAnalysisStore.getState().isAnalyzing
          ) {
            event.preventDefault()
            useBulkAnalysisStore.getState().cancelAnalysis()
          }
          return
        default:
          return
      }
    }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [
    cancelGeneration,
    goToTab,
    historyDrawer,
    isGenerating,
    onSettingsPage,
    openSettings,
    selectedIndex,
    settingsDrawer,
    toggleHistoryFor,
    toggleSettings
  ])

  /**
   * `_wrapWithDropTarget`. The target is the whole
   * page body, not the Chat route, and it dispatches on the active tab
   * (`_routeDroppedFiles`).
   *
   * `dragenter`/`dragleave` fire for every element the pointer crosses, so the
   * depth counter is what keeps the overlay from flickering as the cursor moves
   * between children — the equivalent of `desktop_drop` reporting one enter and
   * one exit for the window.
   */
  const dragDepth = useRef(0)
  const [draggingFiles, setDraggingFiles] = useState(false)
  // Pages that draw their own drop target (the Chat composer) claim the drag-over visual, and
  // the shell's overlay steps aside while any claim is held (page-drop.ts).
  const [dropLayerClaims, setDropLayerClaims] = useState(0)
  const claimDropLayer = useCallback(() => {
    setDropLayerClaims((n) => n + 1)
    return () => setDropLayerClaims((n) => Math.max(0, n - 1))
  }, [])
  const pageDrop = useMemo<PageDropState>(
    () => ({ draggingFiles, claimDropLayer }),
    [draggingFiles, claimDropLayer]
  )

  const isFileDrag = (event: DragEvent<HTMLElement>): boolean =>
    [...event.dataTransfer.types].includes('Files')

  const pageBody = (
    <main
      className="shell-area-main"
      data-testid="page-body"
      onDragEnter={(event) => {
        if (!isFileDrag(event)) return
        dragDepth.current += 1
        setDraggingFiles(true)
      }}
      onDragOver={(event) => {
        // Without this the drop is never delivered and Chromium navigates.
        if (isFileDrag(event)) event.preventDefault()
      }}
      onDragLeave={(event) => {
        if (!isFileDrag(event)) return
        dragDepth.current = Math.max(0, dragDepth.current - 1)
        if (dragDepth.current === 0) setDraggingFiles(false)
      }}
      onDrop={(event) => {
        event.preventDefault()
        dragDepth.current = 0
        setDraggingFiles(false)
        // `_routeDroppedFiles`.
        if (selectedIndex === AppTabs.chat) {
          void handleChatDroppedFiles(resolveDroppedFiles(event.dataTransfer))
        } else if (selectedIndex === AppTabs.svgStudio) {
          handleSvgDroppedFiles(resolveDroppedFiles(event.dataTransfer))
        } else {
          showSnackbar('Drag-and-drop is not supported on this tab.')
        }
      }}
    >
      {/* Keyed on the route so the design's page-in preset replays per tab
          change, which is what `AnimatedSwitcher`'s `KeyedSubtree(ValueKey(index))`
          does. */}
      <PageDropContext value={pageDrop}>
        {/* The Settings page keeps one key across its sections: a section is not a new page,
            and the search typed into it survives the switch. So does the setup page. */}
        <div key={onSettingsPage ? SETTINGS_ROUTE : location.pathname} className="motion-page-in h-full w-full">
          <Outlet />
        </div>
      </PageDropContext>
      {draggingFiles && dropLayerClaims === 0 ? (
        <DropOverlay
          accepts={tabAcceptsDrops(selectedIndex)}
          message={dropMessageForTab(selectedIndex)}
        />
      ) : null}
    </main>
  )

  const historyHandleShown = historyInSidebar ? !arrangement.navRail : arrangement.history === 'inline'

  /**
   * Where a drag would put each edge if nothing held it, so the width follows the
   * pointer back out of a limit instead of drifting, and so Signal can tell a drag
   * meant to fold the sidebar away (below `navRailSnapBelow`).
   */
  const historyDragRaw = useRef(0)
  const settingsDragRaw = useRef(0)

  const onHistoryDrag = (growth: number): void => {
    historyDragRaw.current += growth
    const snapBelow = shell.navRailSnapBelow
    if (historyInSidebar && snapBelow !== null && historyDragRaw.current < snapBelow) {
      // The handle leaves with the full sidebar, and ends its drag as it goes.
      setNavCollapsed(true)
      return
    }
    const now = effectiveHistoryWidth(design, useShellStore.getState().historyWidth)
    const target = Math.min(Math.max(historyDragRaw.current, shell.history.min), shell.history.max)
    if (target !== now) dragHistory(target - now, shell.history)
  }

  const onSettingsDrag = (growth: number): void => {
    settingsDragRaw.current += growth
    const now = effectiveSettingsWidth(design, useShellStore.getState().settingsWidth)
    const target = Math.min(Math.max(settingsDragRaw.current, shell.settings.min), shell.settings.max)
    if (target !== now) dragSettings(target - now, shell.settings)
  }

  /** Focus a title-bar control once Enter has folded the panel its handle sat on. */
  const focusTitleBarControl = (testId: string): void => {
    document.querySelector<HTMLElement>(`[data-testid="${testId}"]`)?.focus()
  }

  return (
    <div className="shell-root" data-testid="app-shell">
      <TitleBar
        arrangement={arrangement}
        windowWidth={width}
        onOpenCommandPalette={() => setPaletteOpen(true)}
        onToggleHistory={() => toggleHistoryFor('button')}
        onToggleSettings={toggleSettings}
        onToggleNav={toggleNav}
      />

      <div
        className="shell-frame"
        data-settings={arrangement.settings}
        data-history={arrangement.history}
        data-nav={arrangement.navRail ? 'rail' : 'full'}
        data-testid="shell-frame"
      >
        <NavPane
          selectedIndex={selectedIndex}
          onSelect={goToTab}
          rail={arrangement.navRail}
          className="shell-area-nav motion-panel"
          width={navW}
          resizing={historyResizing}
        />

        <div
          className="shell-area-hist motion-panel"
          data-placement={arrangement.history}
          data-resizing={historyResizing ? 'true' : undefined}
          style={{ width: historySlotWidth }}
          data-testid="history-slot"
        >
          {/* `OverflowBox(alignment: topStart, min/maxWidth: _historyWidth)`
. The panel is laid out at its
              *target* width and clipped as the container animates; letting
              it lay out at the animating width instead re-wraps every label
              on each of the 250ms worth of frames. */}
          <div
            className="h-full shrink-0"
            style={{ width: arrangement.history === 'inline' ? historyPanelWidth : '100%' }}
          >
            {arrangement.history === 'inline' ? (
              <HistoryPanel asPersistentPanel onCollapse={toggleHistory} />
            ) : arrangement.history === 'folded' ? (
              historyInSidebar ? (
                <HistoryFoldRow onExpand={toggleHistory} />
              ) : (
                <CollapsedHistoryRail onExpand={toggleHistory} />
              )
            ) : null}
          </div>
        </div>

        <div className="shell-area-hh shell-handle-slot">
          {historyHandleShown ? (
            <ResizeHandle
              active={historyResizing}
              onStart={() => {
                historyDragRaw.current = historyW
                setHistoryResizing(true)
              }}
              onDrag={onHistoryDrag}
              onEnd={() => setHistoryResizing(false)}
              onCommit={(next) => commitHistoryWidth(next, shell.history)}
              onReset={() => commitHistoryWidth(shell.history.default, shell.history)}
              onCollapse={
                shell.resizeEnterCollapses
                  ? () => {
                      if (historyInSidebar) {
                        setNavCollapsed(true)
                        focusTitleBarControl('toggle-nav')
                      } else {
                        toggleHistory()
                        focusTitleBarControl('toggle-history')
                      }
                    }
                  : undefined
              }
              value={historyW}
              min={shell.history.min}
              max={shell.history.max}
              step={shell.resizeStep}
              stepLarge={shell.resizeStepLarge}
              testId="shell-history-handle"
              label={historyInSidebar ? 'Resize sidebar' : 'Resize history panel'}
              edge="history"
            />
          ) : (
            <div data-testid="shell-history-handle" style={{ width: 0 }} />
          )}
        </div>

        <NavFooter
          rail={arrangement.navRail}
          className="shell-area-foot"
          onOpenShortcuts={() => setShortcutsOpen(true)}
          onOpenRecommendedModels={() => useGlobalDialogStore.getState().openRecommendedModels()}
          onOpenAbout={() => useGlobalDialogStore.getState().openAbout()}
          onOpenSettings={() => openSettings()}
          settingsOpen={onSettingsPage}
          themeMode={config?.theme_mode ?? 'system'}
          onCycleTheme={() => void patchAppearance({ theme_mode: nextThemeMode(config?.theme_mode ?? 'system') })}
          onOpenHistory={
            historyInSidebar && historyDrawer ? () => setNarrowHistoryOpen(true) : undefined
          }
        />

        {pageBody}

        <div className="shell-area-sh shell-handle-slot">
          {arrangement.settings === 'docked' ? (
            <ResizeHandle
              active={settingsResizing}
              onStart={() => {
                settingsDragRaw.current = settingsW
                setSettingsResizing(true)
              }}
              onDrag={onSettingsDrag}
              onEnd={() => setSettingsResizing(false)}
              onCommit={(next) => commitSettingsWidth(next, shell.settings)}
              onReset={() => commitSettingsWidth(shell.settings.default, shell.settings)}
              onCollapse={
                shell.resizeEnterCollapses
                  ? () => {
                      toggleSettingsCollapse()
                      focusTitleBarControl('toggle-sidebar')
                    }
                  : undefined
              }
              value={settingsW}
              min={shell.settings.min}
              max={shell.settings.max}
              step={shell.resizeStep}
              stepLarge={shell.resizeStepLarge}
              testId="shell-settings-handle"
              label="Resize settings sidebar"
              edge="settings"
            />
          ) : (
            <div data-testid="shell-settings-handle" style={{ width: 0 }} />
          )}
        </div>

        <div
          className="shell-area-set motion-panel"
          data-placement={arrangement.settings}
          data-resizing={settingsResizing ? 'true' : undefined}
          style={{ width: settingsSlotWidth }}
          data-testid="settings-slot"
        >
          {/* `OverflowBox` for the settings side. */}
          <div
            className="h-full shrink-0"
            style={{ width: arrangement.settings === 'docked' ? settingsPanelWidth : '100%' }}
          >
            {arrangement.settings === 'docked' ? (
              <Sidebar asPersistentPanel onCollapse={toggleSettingsCollapse} />
            ) : arrangement.settings === 'collapsed' ? (
              <CollapsedSettingsRail onExpand={toggleSettingsCollapse} />
            ) : null}
          </div>
        </div>
      </div>

      {historyDrawer ? (
        <Drawer
          side="left"
          open={narrowHistoryOpen}
          onClose={() => setNarrowHistoryOpen(false)}
          width={historyW}
          label="History"
          shellPanel="history"
          initialFocus={
            design === 'workbench'
              ? () => document.querySelector<HTMLElement>('[data-testid="drawer-left"] input[type="search"]')
              : undefined
          }
        >
          <HistoryPanel onCollapse={() => setNarrowHistoryOpen(false)} />
        </Drawer>
      ) : null}
      {settingsDrawer ? (
        <Drawer
          side="right"
          open={narrowSettingsOpen}
          onClose={() => setNarrowSettingsOpen(false)}
          width={settingsW}
          label="Workspace"
          shellPanel="settings"
        >
          {/* Persistent mode so the sidebar does not nest a second drawer;
              onCollapse doubles as this drawer's close button. */}
          <Sidebar asPersistentPanel onCollapse={() => setNarrowSettingsOpen(false)} />
        </Drawer>
      ) : null}

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        onNavigate={goToTab}
        onOpenShortcuts={() => setShortcutsOpen(true)}
        onOpenSettings={openSettings}
        onToggleSettings={toggleSettingsFromPalette}
      />
      <KeyboardShortcutsDialog
        open={shortcutsOpen}
        onClose={() => setShortcutsOpen(false)}
      />
      <GlobalDialogHost />
    </div>
  )
}
