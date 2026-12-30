import { Fragment, useEffect, useState, type ReactNode } from 'react'
import { APP_TAB_LABELS } from '@shared/app-tabs'
import { useConfigStore } from '../../stores/config'
import { tabHasHistory, useShellStore, type ShellArrangement } from '../../stores/shell'
import { useDesign, type DesignStyle } from '../../theme/design'
import { useDesignLayout } from '../../theme/layout'
import { patchAppearance } from '../../theme/theme-transition'
import { shortcutLabel } from '../../shortcuts'
import { AppIcon } from '../ui/AppIcon'
import { IconButton, Tooltip } from '../ui/controls'
import { Kbd } from '../ui/feedback'
import { nextThemeMode, themeModeLabel, ThemeModeIcon } from './NavPane'

import { ThemeMenu } from './ThemeMenu'
import {
  CloseIcon,
  HistoryIcon,
  MaximizeIcon,
  MenuIcon,
  MinimizeIcon,
  RestoreIcon,
  SearchIcon,
  ViewSidebarIcon
} from '../icons'

/**
 * The custom Windows title bar, drawn per
 * design.
 *
 * The whole strip is a drag region; every control inside opts out with
 * `no-drag`, which is the CSS equivalent of Flutter's `DragToMoveArea` wrapping a
 * row of real buttons. Signal lays it out as a three-column grid with the search
 * in the centre column; Workbench as a row with the search centred absolutely.
 * App actions are the kit's icon buttons. Minimize, maximize and close stay
 * Windows 11 caption buttons: 46px wide, the full height of the strip,
 * square, flush to the window edge, with the close-hover red.
 */

/** Caption glyphs. */
const CAPTION_GLYPH = 15

type EndControl = 'history' | 'divider' | 'theme' | 'cycle' | 'settings'

/**
 * The end group, start to end: Signal puts history before its divider, Workbench keeps
 * the mode, history and settings toggles together after it.
 */
const END_ORDER: Record<DesignStyle, readonly EndControl[]> = {
  signal: ['history', 'divider', 'theme', 'cycle', 'settings'],
  workbench: ['theme', 'divider', 'cycle', 'history', 'settings']
}

interface TitleBarProps {
  arrangement: ShellArrangement
  windowWidth: number
  onOpenCommandPalette: () => void
  /** The history toggle, which is also what Ctrl+H does (shell.md section 4). */
  onToggleHistory: () => void
  /** The settings toggle, which is also what Ctrl+B does. */
  onToggleSettings: () => void
  onToggleNav: () => void
}

export function TitleBar({
  arrangement,
  windowWidth,
  onOpenCommandPalette,
  onToggleHistory,
  onToggleSettings,
  onToggleNav
}: TitleBarProps): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  const selectedIndex = useShellStore((s) => s.selectedIndex)
  const historyVisible = useShellStore((s) => s.historyVisible)
  const settingsCollapsed = useShellStore((s) => s.settingsCollapsed)
  const narrowHistoryOpen = useShellStore((s) => s.narrowHistoryOpen)
  const narrowSettingsOpen = useShellStore((s) => s.narrowSettingsOpen)
  const design = useDesign()
  const shell = useDesignLayout().shell
  const [isMaximized, setIsMaximized] = useState(false)

  useEffect(() => {
    void window.api.window.isMaximized().then(setIsMaximized)
    return window.api.window.onMaximizeChanged(setIsMaximized)
  }, [])

  const themeMode = config?.theme_mode ?? 'system'
  const historyAvailable = tabHasHistory(selectedIndex)
  const historyDrawer = arrangement.history === 'drawer'
  const settingsDrawer = arrangement.settings === 'drawer'
  const historyShowing = historyDrawer ? narrowHistoryOpen : arrangement.history === 'inline'
  const settingsShowing = settingsDrawer ? narrowSettingsOpen : arrangement.settings === 'docked'

  // Signal keeps today's rule: the toggle shows while the window is wide or the tab
  // has history. Workbench always shows it and disables it on a tab without one.
  const showHistoryToggle = design === 'workbench' || historyAvailable || !arrangement.navRailForced
  const historyToggleDisabled = design === 'workbench' && !historyAvailable
  const historyLabel = historyDrawer ? 'Open history' : historyVisible ? 'Hide history' : 'Show history'
  // On the Settings page and the setup page the Workspace panel steps aside: the
  // toggle stays in its place, unavailable, and says why.
  const settingsUnavailable = arrangement.settings === 'none'
  const settingsLabel = settingsUnavailable
    ? 'Sidebar hidden on the Settings page'
    : settingsDrawer
      ? 'Open sidebar'
      : settingsCollapsed
        ? 'Show sidebar'
        : 'Hide sidebar'
  const navLabel = arrangement.navRail ? 'Expand navigation' : 'Collapse navigation'

  const showWordmark = shell.brandNameHiddenBelow === null || windowWidth >= shell.brandNameHiddenBelow
  const showCrumb = shell.breadcrumbHiddenBelow !== null && windowWidth >= shell.breadcrumbHiddenBelow
  const searchCompact = windowWidth < shell.searchCompactBelow
  const searchIconOnly = shell.searchIconOnlyBelow !== null && windowWidth < shell.searchIconOnlyBelow

  const historyToggle = showHistoryToggle ? (
    <IconButton
      label={historyLabel}
      tooltipKbd={shortcutLabel('toggleHistory')}
      aria-pressed={historyToggleDisabled ? undefined : historyShowing}
      aria-disabled={historyToggleDisabled ? 'true' : undefined}
      // The toggle dims while the panel is hidden.
      data-dim={!historyDrawer && arrangement.history !== 'inline' ? 'true' : undefined}
      data-testid="toggle-history"
      className="no-drag shell-tb-history"
      onClick={() => {
        if (!historyToggleDisabled) onToggleHistory()
      }}
    >
      <HistoryIcon />
    </IconButton>
  ) : null

  const themeMenu = <ThemeMenu />

  const cycleTheme = (
    <IconButton
      label={themeModeLabel(themeMode)}
      data-testid="cycle-theme"
      className="no-drag"
      // The same cycle and the same label the pane footer's theme item uses;
      // both are the one control in `main_screen.dart:498-503`.
      onClick={(event) => void patchAppearance({ theme_mode: nextThemeMode(themeMode) }, event.currentTarget)}
    >
      <ThemeModeIcon mode={themeMode} />
    </IconButton>
  )

  const settingsToggle = (
    <IconButton
      label={settingsLabel}
      tooltipKbd={shortcutLabel('toggleSettings')}
      aria-pressed={settingsUnavailable ? undefined : settingsShowing}
      aria-disabled={settingsUnavailable ? 'true' : undefined}
      data-testid="toggle-sidebar"
      className="no-drag shell-tb-settings"
      onClick={() => {
        if (!settingsUnavailable) onToggleSettings()
      }}
    >
      {settingsCollapsed ? <MenuIcon /> : <ViewSidebarIcon />}
    </IconButton>
  )

  const divider = <span className="shell-tb-divider" aria-hidden="true" />
  const endControls: Record<EndControl, ReactNode> = {
    history: historyToggle,
    divider,
    theme: themeMenu,
    cycle: cycleTheme,
    settings: settingsToggle
  }

  return (
    <div
      className="shell-titlebar drag-region"
      style={{ height: shell.titleBarHeight }}
      data-search-compact={searchCompact ? 'true' : undefined}
      data-testid="title-bar"
    >
      <div className="shell-tb-start">
        <BrandMark />
        {showWordmark ? <span className="shell-wordmark">AI Prompt Writer</span> : null}
        {showCrumb ? (
          <span className="shell-crumb" aria-hidden="true">
            <span>/</span>
            <span>{selectedIndex === null ? 'Settings' : APP_TAB_LABELS[selectedIndex]}</span>
          </span>
        ) : null}
        <IconButton
          label={navLabel}
          size={design === 'workbench' ? 'sm' : 'md'}
          aria-expanded={!arrangement.navRail}
          aria-controls="shell-nav-pane"
          data-testid="toggle-nav"
          className="no-drag"
          onClick={onToggleNav}
        >
          {/* The settings-panel glyph turned to face the navigation's edge: a panel at
              the start, which the icon's own right-to-left mirror then follows. */}
          <span className="shell-nav-toggle-glyph">
            <ViewSidebarIcon />
          </span>
        </IconButton>
      </div>

      <div className="shell-tb-center" data-compact={searchCompact ? 'true' : undefined}>
        <button
          type="button"
          className="shell-search no-drag kit-focus"
          aria-label={`Search everything (${shortcutLabel('commandPalette')})`}
          aria-keyshortcuts="Control+K"
          data-testid="open-search"
          data-icon-only={searchIconOnly ? 'true' : undefined}
          onClick={onOpenCommandPalette}
        >
          <SearchIcon size={14} />
          {searchIconOnly ? null : (
            <span className="shell-search-text" dir="auto">
              {design === 'workbench' ? 'Search, jump to a tab, or run a command…' : 'Search or run a command…'}
            </span>
          )}
          <Kbd className="shell-search-kbd">{shortcutLabel('commandPalette')}</Kbd>
        </button>
      </div>

      <div className="shell-tb-end">
        {/* Keyed, so a design switch moves the controls instead of remounting them:
            an open theme menu stays open while the window repaints. */}
        {END_ORDER[design].map((key) => (
          <Fragment key={key}>{endControls[key]}</Fragment>
        ))}

        <div className="shell-caption-group" role="group" aria-label="Window controls">
          <CaptionButton
            tooltip="Minimize"
            onClick={() => void window.api.window.minimize()}
            testId="window-minimize"
          >
            <MinimizeIcon size={CAPTION_GLYPH} />
          </CaptionButton>
          <CaptionButton
            tooltip={isMaximized ? 'Restore' : 'Maximize'}
            onClick={() => void window.api.window.toggleMaximize().then(setIsMaximized)}
            testId="window-maximize"
          >
            {isMaximized ? <RestoreIcon size={CAPTION_GLYPH} /> : <MaximizeIcon size={CAPTION_GLYPH} />}
          </CaptionButton>
          <CaptionButton
            tooltip="Close"
            onClick={() => void window.api.window.close()}
            destructive
            testId="window-close"
          >
            <CloseIcon size={CAPTION_GLYPH} />
          </CaptionButton>
        </div>
      </div>
    </div>
  )
}

/** The brand badge's edge: one size in every design. */
const BRAND_MARK_SIZE = 24

/**
 * The brand badge: the app's one icon, the same drawing with the same colours
 * in every design, theme and mode, and the one on the executable and in the taskbar.
 * Until each design drew a mark of its own on its accent (Signal's `>_`,
 * Workbench's star), so the badge changed with the design and with the theme.
 */
function BrandMark(): React.JSX.Element {
  return (
    <span className="shell-brand-mark" data-testid="title-brand-mark" aria-hidden="true">
      <AppIcon size={BRAND_MARK_SIZE} />
    </span>
  )
}

/**
 * A Windows 11 caption button: 46px wide — WinUI's caption metric —
 * the full height of the caption band, square-cornered and flush to the window
 * edge. The focus ring is inset because half of an outset ring would sit
 * outside the window.
 */
function CaptionButton({
  children,
  tooltip,
  onClick,
  destructive = false,
  testId
}: {
  children: ReactNode
  tooltip: string
  onClick: () => void
  destructive?: boolean
  testId: string
}): React.JSX.Element {
  return (
    <Tooltip content={tooltip} describes={false}>
      <button
        type="button"
        aria-label={tooltip}
        data-testid={testId}
        onClick={onClick}
        className={`shell-caption no-drag${destructive ? ' shell-caption-close' : ''}`}
      >
        {children}
      </button>
    </Tooltip>
  )
}
