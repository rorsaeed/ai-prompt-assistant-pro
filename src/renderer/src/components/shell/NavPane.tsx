import { useRef, type KeyboardEvent, type ReactNode } from 'react'
import { APP_TAB_LABELS, APP_TAB_ROUTES, AppTabs } from '@shared/app-tabs'
import { shortcutLabel } from '../../shortcuts'
import { useDesign } from '../../theme/design'
import { useDesignLayout } from '../../theme/layout'
import { RippleButton, usePressFeedback } from '../Ripple'
import { IconButton } from '../ui/controls'
import { Kbd } from '../ui/feedback'
import { Menu, MenuItem, MenuPopup, MenuSeparator, MenuTrigger } from '../ui/Menu'
import { chainHandlers, useTooltip } from '../ui/Tooltip'
import {
  AutoModeIcon,
  ChatIcon,
  DarkModeIcon,
  DrawIcon,
  ExtensionIcon,
  GraphicEqIcon,
  HelpOutlineIcon,
  HistoryIcon,
  HomeIcon,
  ImageAndVideoIcon,
  InfoIcon,
  KeyboardIcon,
  LibraryIcon,
  LightModeIcon,
  ModelTrainingIcon,
  MoreVertIcon,
  MosaicIcon,
  MovieFilterIcon,
  SettingsIcon
} from '../icons'

/**
 * The navigation: the nine tabs in
 * table order, and the six footer actions.
 *
 * One tree serves both designs and both forms. Signal draws the tabs as its
 * sidebar's rows with a hairline after Video Studio; Workbench draws them under
 * uppercase group labels. Both separators are always in the tree and each design's
 * stylesheet shows its own, so switching design moves nothing. The rail form keeps
 * the same rows with the labels hidden and a tooltip naming each.
 */

const NAV_ICONS = [
  HomeIcon,
  ChatIcon,
  // The one Studio, then the two storyboards.
  ImageAndVideoIcon,
  GraphicEqIcon,
  MovieFilterIcon,
  DrawIcon,
  ExtensionIcon,
  MosaicIcon,
  LibraryIcon
] as const

/**
 * Workbench's groups: the label shown before the tab at each index.
 * Home opens the list without one.
 */
const GROUP_BEFORE: Readonly<Partial<Record<number, string>>> = {
  [AppTabs.chat]: 'Create',
  [AppTabs.promptFill]: 'Library',
  [AppTabs.bulkAnalysis]: 'Analyze'
}

/** Signal draws a hairline after this tab. */
const SEPARATOR_AFTER = AppTabs.studio

/** `_cycleThemeMode` — system → light → dark → system. */
export const THEME_MODE_CYCLE = ['system', 'light', 'dark'] as const

export type ThemeMode = (typeof THEME_MODE_CYCLE)[number]

/** A stored `theme_mode`, with anything unknown read as `system`. */
export function asThemeMode(value: string | undefined): ThemeMode {
  return value === 'light' || value === 'dark' ? value : 'system'
}

/** The mode's name on a control that already says it sets the theme mode. */
export const THEME_MODE_NAMES: Readonly<Record<ThemeMode, string>> = {
  system: 'System',
  light: 'Light',
  dark: 'Dark'
}

export function nextThemeMode(mode: string): ThemeMode {
  const index = THEME_MODE_CYCLE.indexOf(mode as ThemeMode)
  return THEME_MODE_CYCLE[(index + 1) % THEME_MODE_CYCLE.length]!
}

/** `_themeTooltip`. Also the item's accessible name. */
export function themeModeLabel(mode: string): string {
  if (mode === 'light') return 'Theme: Light'
  if (mode === 'dark') return 'Theme: Dark'
  return 'Theme: System'
}

/** `_themeIcon`. */
export function ThemeModeIcon({ mode, size }: { mode: string; size?: number }): React.JSX.Element {
  if (mode === 'light') return <LightModeIcon size={size} />
  if (mode === 'dark') return <DarkModeIcon size={size} />
  return <AutoModeIcon size={size} />
}

/** The tab accelerator as the cheatsheet spells it, e.g. "Ctrl+2". */
function tabShortcut(index: number): string {
  return `Ctrl+${index + 1}`
}

function NavTab({
  index,
  selected,
  focusable,
  rail,
  onSelect,
  onArrow
}: {
  index: number
  selected: boolean
  /** The tablist's one Tab stop: the selected tab, or the first while none is selected. */
  focusable: boolean
  rail: boolean
  onSelect: (index: number) => void
  onArrow: (event: KeyboardEvent<HTMLDivElement>, index: number) => void
}): React.JSX.Element {
  const Icon = NAV_ICONS[index]!
  const label = APP_TAB_LABELS[index]!
  const { navGlyph } = useDesignLayout().shell
  // In the rail the label is hidden, so a tooltip names the row. The label is the
  // row's accessible name already, so the tooltip does not describe it again.
  const tip = useTooltip<HTMLDivElement>(rail ? label : undefined, { kbd: tabShortcut(index) })
  const press = usePressFeedback<HTMLDivElement>(false, {
    onKeyDown: (event) => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault()
        onSelect(index)
        return
      }
      onArrow(event, index)
    }
  })
  return (
    <>
      <div
        role="tab"
        tabIndex={focusable ? 0 : -1}
        aria-selected={selected}
        aria-label={label}
        aria-keyshortcuts={`Control+${index + 1}`}
        data-testid={`nav-tab-${index}`}
        data-tab-label={label}
        data-pressed={press.pressed ? 'true' : undefined}
        onClick={() => onSelect(index)}
        {...press.handlers}
        {...tip.triggerProps}
        // The press feedback and the tooltip both listen to these; neither may drop the other.
        onPointerDown={chainHandlers(press.handlers.onPointerDown, tip.triggerProps.onPointerDown)}
        onPointerLeave={chainHandlers(press.handlers.onPointerLeave, tip.triggerProps.onPointerLeave)}
        onBlur={chainHandlers(press.handlers.onBlur, tip.triggerProps.onBlur)}
        className="shell-nav-item kit-focus motion-hover motion-press motion-press-nav"
      >
        {/* The current tab's marker bar; mounted per selection so the design's
            nav-marker preset plays each time it moves (Workbench draws none). */}
        {selected ? <span aria-hidden="true" className="shell-nav-marker motion-nav-marker" /> : null}
        <Icon size={navGlyph} className="shell-nav-glyph" />
        <span className="shell-nav-label">{label}</span>
        <span className="shell-nav-kbd" aria-hidden="true">
          {tabShortcut(index).replace('+', ' ')}
        </span>
      </div>
      {tip.tooltip}
    </>
  )
}

interface NavPaneProps {
  /** The tab on screen; null on a page that is not a tab (the Settings page), which selects none. */
  selectedIndex: number | null
  onSelect: (index: number) => void
  /** Drawn as the rail: icons only, by choice or because the window is narrow. */
  rail: boolean
  /** The pane's width from the layout table, px. */
  width: number
  /** Set while a handle drags the pane's width, so it follows the pointer. */
  resizing?: boolean
  className?: string
}

/** The nine tabs (`role="tablist"`). Up and Down move between them, wrapping. */
export function NavPane({
  selectedIndex,
  onSelect,
  rail,
  width,
  resizing = false,
  className = ''
}: NavPaneProps): React.JSX.Element {
  const listRef = useRef<HTMLDivElement>(null)

  const onArrow = (event: KeyboardEvent<HTMLDivElement>, index: number): void => {
    let next: number | null = null
    if (event.key === 'ArrowDown') next = (index + 1) % AppTabs.count
    else if (event.key === 'ArrowUp') next = (index - 1 + AppTabs.count) % AppTabs.count
    else if (event.key === 'Home') next = 0
    else if (event.key === 'End') next = AppTabs.count - 1
    if (next === null) return
    event.preventDefault()
    listRef.current?.querySelector<HTMLElement>(`[data-testid="nav-tab-${next}"]`)?.focus()
  }

  return (
    <nav
      id="shell-nav-pane"
      aria-label="Main"
      className={`shell-nav ${className}`}
      data-rail={rail ? 'true' : undefined}
      data-resizing={resizing ? 'true' : undefined}
      style={{ width }}
      data-testid="nav-pane"
    >
      <div ref={listRef} role="tablist" aria-orientation="vertical" aria-label="Tabs" className="shell-nav-list">
        {Array.from({ length: AppTabs.count }, (_, i) => {
          const group = GROUP_BEFORE[i]
          return (
            <NavRow key={APP_TAB_ROUTES[i]} group={group} separatorAfter={i === SEPARATOR_AFTER}>
              <NavTab
                index={i}
                selected={selectedIndex === i}
                focusable={selectedIndex === null ? i === 0 : selectedIndex === i}
                rail={rail}
                onSelect={onSelect}
                onArrow={onArrow}
              />
            </NavRow>
          )
        })}
      </div>
    </nav>
  )
}

/** One tab with the decorations around it: Workbench's group label, Signal's hairline. */
function NavRow({
  group,
  separatorAfter,
  children
}: {
  group: string | undefined
  separatorAfter: boolean
  children: ReactNode
}): React.JSX.Element {
  return (
    <>
      {group !== undefined ? (
        <div className="shell-nav-group" aria-hidden="true">
          {group}
        </div>
      ) : null}
      {children}
      {separatorAfter ? <div className="shell-nav-sep" aria-hidden="true" /> : null}
    </>
  )
}

export interface NavFooterProps {
  rail: boolean
  onOpenShortcuts: () => void
  onOpenRecommendedModels: () => void
  onOpenAbout: () => void
  /** Opens the Settings page. */
  onOpenSettings: () => void
  /** The Settings page is open: its action is marked as the current page. */
  settingsOpen?: boolean
  themeMode: string
  onCycleTheme: () => void
  /**
   * Signal's rail carries a History button (`rail-expand-history`) on tabs with
   * history, which opens the history drawer. Absent on every other arrangement.
   */
  onOpenHistory?: () => void
  className?: string
}

interface FooterAction {
  testId: string
  label: string
  /** The action's glyph, at `size` px or the design's default size. */
  icon: (size?: number) => ReactNode
  /** The tooltip's keycap, where the action has a shortcut. */
  kbd?: string
  onClick: () => void
}

/**
 * The pane footer, led by Settings (a route rather than a tab). The theme item's label and glyph
 * follow the current mode: it is the one entry whose label is dynamic.
 */
function footerActions(props: NavFooterProps): FooterAction[] {
  return [
    {
      testId: 'nav-settings',
      label: 'Settings',
      icon: (size) => <SettingsIcon size={size} />,
      kbd: shortcutLabel('openSettings'),
      onClick: props.onOpenSettings
    },
    {
      testId: 'nav-recommended-models',
      label: 'Recommended Models',
      icon: (size) => <ModelTrainingIcon size={size} />,
      onClick: props.onOpenRecommendedModels
    },
    {
      testId: 'nav-shortcuts',
      label: 'Keyboard Shortcuts',
      icon: (size) => <KeyboardIcon size={size} />,
      kbd: shortcutLabel('showShortcuts'),
      onClick: props.onOpenShortcuts
    },
    { testId: 'nav-about', label: 'About', icon: (size) => <InfoIcon size={size} />, onClick: props.onOpenAbout },
    {
      testId: 'nav-theme',
      label: themeModeLabel(props.themeMode),
      icon: (size) => <ThemeModeIcon mode={props.themeMode} size={size} />,
      onClick: props.onCycleTheme
    }
  ]
}

/** Workbench's "Help" menu trigger; the menu it opens does the work. */
const HELP_ACTION: FooterAction = {
  testId: 'nav-help',
  label: 'Help',
  icon: (size) => <HelpOutlineIcon size={size} />,
  onClick: () => undefined
}

function byId(actions: FooterAction[], testId: string): FooterAction {
  const found = actions.find((a) => a.testId === testId)
  if (found === undefined) throw new Error(`no footer action ${testId}`)
  return found
}

/**
 * The seven footer actions, arranged per design: Signal
 * shows them as a row of icon buttons and, in its rail, Settings above "More", which holds
 * the rest; Workbench shows Settings, Recommended Models and the theme item, with the other
 * four in "Help". Each action keeps its test id and its name wherever it sits.
 * Settings is marked as the current page while the Settings page is open.
 */
export function NavFooter(props: NavFooterProps): React.JSX.Element {
  const design = useDesign()
  const actions = footerActions(props)
  const { rail, className = '' } = props
  const settingsCurrent = props.settingsOpen === true ? ('page' as const) : undefined
  const settingsAction = byId(actions, 'nav-settings')
  return (
    <div
      role="group"
      aria-label="App actions"
      className={`shell-nav-foot ${className}`}
      data-rail={rail ? 'true' : undefined}
      data-testid="nav-footer"
    >
      {design === 'signal' ? (
        rail ? (
          <>
            {props.onOpenHistory !== undefined ? (
              <div role="group" aria-label="History" data-testid="collapsed-history-rail">
                <IconButton
                  label="History"
                  tooltipKbd={shortcutLabel('toggleHistory')}
                  onClick={props.onOpenHistory}
                  data-testid="rail-expand-history"
                >
                  <HistoryIcon />
                </IconButton>
              </div>
            ) : null}
            <IconButton
              label={settingsAction.label}
              tooltipKbd={settingsAction.kbd}
              aria-current={settingsCurrent}
              onClick={settingsAction.onClick}
              data-testid={settingsAction.testId}
            >
              {settingsAction.icon()}
            </IconButton>
            <Menu>
              <MenuTrigger render={<IconButton label="More actions" data-testid="nav-more" />}>
                <MoreVertIcon />
              </MenuTrigger>
              <MenuPopup label="More actions" side="inline-end" align="end" className="min-w-[220px]">
                {actions.filter((action) => action !== settingsAction).map((action) => (
                  <MenuItem
                    key={action.testId}
                    testId={action.testId}
                    icon={action.icon()}
                    shortcut={action.kbd}
                    onClick={action.onClick}
                  >
                    {action.label}
                  </MenuItem>
                ))}
              </MenuPopup>
            </Menu>
          </>
        ) : (
          actions.map((action) => (
            <IconButton
              key={action.testId}
              label={action.label}
              tooltipKbd={action.kbd}
              aria-current={action === settingsAction ? settingsCurrent : undefined}
              onClick={action.onClick}
              data-testid={action.testId}
            >
              {action.icon()}
            </IconButton>
          ))
        )
      ) : (
        <>
          <FooterItem action={settingsAction} rail={rail} aria-current={settingsCurrent} />
          <FooterItem action={byId(actions, 'nav-recommended-models')} rail={rail} />
          <Menu>
            <MenuTrigger
              render={
                <FooterItem action={HELP_ACTION} rail={rail} />
              }
            />
            <MenuPopup label="Help" side="top" align="start" className="min-w-[220px]">
              {(['nav-shortcuts'] as const).map((id) => {
                const action = byId(actions, id)
                return (
                  <MenuItem
                    key={id}
                    testId={id}
                    icon={action.icon()}
                    shortcut={action.kbd}
                    onClick={action.onClick}
                  >
                    {action.label}
                  </MenuItem>
                )
              })}
              <MenuSeparator />
              <MenuItem testId="nav-about" icon={<InfoIcon />} onClick={props.onOpenAbout}>
                About
              </MenuItem>
            </MenuPopup>
          </Menu>
          <FooterItem action={byId(actions, 'nav-theme')} rail={rail} />
        </>
      )}
    </div>
  )
}

/**
 * Workbench's footer row: a nav-item-shaped button with its glyph and label; in the
 * rail the label hides and a tooltip names it. Props a menu trigger passes in
 * (`aria-expanded`, its handlers, its ref) reach the button.
 */
function FooterItem({
  action,
  rail,
  ...trigger
}: {
  action: FooterAction
  rail: boolean
} & React.ButtonHTMLAttributes<HTMLButtonElement> & { ref?: React.Ref<HTMLButtonElement> }): React.JSX.Element {
  const { navGlyph } = useDesignLayout().shell
  const tip = useTooltip<HTMLButtonElement>(rail ? action.label : undefined, { kbd: action.kbd })
  return (
    <>
      <RippleButton
        aria-label={action.label}
        data-testid={action.testId}
        onClick={action.onClick}
        {...trigger}
        onPointerEnter={(event) => {
          trigger.onPointerEnter?.(event)
          tip.triggerProps.onPointerEnter(event)
        }}
        onPointerLeave={(event) => {
          trigger.onPointerLeave?.(event)
          tip.triggerProps.onPointerLeave(event)
        }}
        onPointerDown={(event) => {
          trigger.onPointerDown?.(event)
          tip.triggerProps.onPointerDown(event)
        }}
        onFocus={(event) => {
          trigger.onFocus?.(event)
          tip.triggerProps.onFocus(event)
        }}
        onBlur={(event) => {
          trigger.onBlur?.(event)
          tip.triggerProps.onBlur(event)
        }}
        className="shell-nav-item shell-nav-foot-item kit-focus motion-press-nav"
      >
        <span className="shell-nav-glyph">{action.icon(navGlyph)}</span>
        <span className="shell-nav-label">{action.label}</span>
        {action.kbd !== undefined ? <Kbd className="shell-nav-kbd">{action.kbd}</Kbd> : null}
      </RippleButton>
      {tip.tooltip}
    </>
  )
}
