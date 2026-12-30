import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent,
  type RefObject
} from 'react'
import { CUSTOM_THEME_NAME, DESIGN_CHOICES, type DesignChoice } from '@shared/config'
import { useConfigStore } from '../../stores/config'
import { CUSTOM_THEME_LABEL, customAccentSeed, parseHexInput } from '../../theme/custom-accent'
import { DESIGN_LABELS } from '../../theme/design'
import {
  DESIGN_THEME_IDS,
  DESIGN_THEME_LABELS,
  resolveDesignTokens,
  type ColorMode,
  type ColorTokens,
  type DesignThemeId
} from '../../theme/design-tokens'
import { patchAppearance } from '../../theme/theme-transition'
import { useResolvedColors } from '../../theme/ThemeProvider'
import { CheckIcon } from '../icons'
import { TextField } from '../ui/controls'
import type { PickerPlacement } from './picker-placement'

/**
 * The thumbnail pickers of the theme menu and the settings panel.
 *
 * Each choice is a card: a miniature of the window painted with the colours that choice
 * resolves to, and its name. The colours are the resolver's own
 * (`resolveDesignTokens`), in the active mode, so a thumbnail is what picking it paints:
 * a theme card wears the active design or skin, a design card the active theme.
 *
 * Both groups are radio groups: the arrows move the choice through the grid, Home and End
 * jump to its ends, and only the chosen card is a tab stop.
 *
 * The theme grid ends with Custom: the design's own surfaces under an accent drawn from
 * one colour, picked in the row that appears under the grid while it is the theme.
 */

/** Cards per row of the theme grid. */
export const THEME_GRID_COLUMNS = 3

/** The six colours a thumbnail is drawn with, as the custom properties `shell.css` reads. */
function thumbStyle(colors: ColorTokens): CSSProperties {
  return {
    '--thumb-bg': colors['surface-app'],
    '--thumb-nav': colors.surface,
    '--thumb-card': colors['surface-raised'],
    '--thumb-line': colors.line,
    '--thumb-ink': colors.fg,
    '--thumb-accent': colors.accent
  } as CSSProperties
}

/**
 * A miniature of the window: the navigation pane with its current-tab marker, a heading
 * line, and a card with an accent edge. `choice` picks the window arrangement drawn.
 */
export function ThemeThumb({
  colors,
  choice
}: {
  colors: ColorTokens
  choice: DesignChoice
}): React.JSX.Element {
  return (
    <span className="shell-theme-thumb" data-choice={choice} aria-hidden="true" style={thumbStyle(colors)}>
      <i className="shell-theme-thumb-nav" />
      <i className="shell-theme-thumb-marker" />
      <i className="shell-theme-thumb-heading" />
      <i className="shell-theme-thumb-card" />
    </span>
  )
}

/**
 * The keys of a radio grid of `ids`, `columns` wide: where the arrow, Home or End key
 * pressed on the card at `index` moves the choice, or `null` for any other key.
 */
function gridTarget(key: string, index: number, count: number, columns: number, rtl: boolean): number | null {
  let next: number
  switch (key) {
    case 'ArrowRight':
      next = index + (rtl ? -1 : 1)
      break
    case 'ArrowLeft':
      next = index + (rtl ? 1 : -1)
      break
    case 'ArrowDown':
      next = index + columns
      break
    case 'ArrowUp':
      next = index - columns
      break
    case 'Home':
      next = 0
      break
    case 'End':
      next = count - 1
      break
    default:
      return null
  }
  return Math.min(Math.max(next, 0), count - 1)
}

interface CardProps<T extends string> {
  id: T
  index: number
  ids: readonly T[]
  columns: number
  label: string
  checked: boolean
  testId: string
  colors: ColorTokens
  choice: DesignChoice
  gridRef: RefObject<HTMLDivElement | null>
  onPick: (id: T, origin: Element) => void
}

function PickerCard<T extends string>({
  id,
  index,
  ids,
  columns,
  label,
  checked,
  testId,
  colors,
  choice,
  gridRef,
  onPick
}: CardProps<T>): React.JSX.Element {
  const onKeyDown = (event: KeyboardEvent<HTMLButtonElement>): void => {
    const rtl = getComputedStyle(event.currentTarget).direction === 'rtl'
    const target = gridTarget(event.key, index, ids.length, columns, rtl)
    if (target === null) return
    event.preventDefault()
    const next = ids[target]
    if (next === undefined) return
    const card = gridRef.current?.querySelector<HTMLElement>(`[data-picker-id="${next}"]`)
    card?.focus()
    onPick(next, card ?? event.currentTarget)
  }

  return (
    <button
      type="button"
      role="radio"
      aria-checked={checked}
      aria-label={label}
      tabIndex={checked ? 0 : -1}
      data-testid={testId}
      data-picker-id={id}
      className="shell-theme-card kit-focus"
      onClick={(event) => onPick(id, event.currentTarget)}
      onKeyDown={onKeyDown}
    >
      <ThemeThumb colors={colors} choice={choice} />
      <span className="shell-theme-card-name">
        <span className="shell-theme-card-label">{label}</span>
        {checked ? <CheckIcon size={12} className="shell-theme-card-check motion-status-in" /> : null}
      </span>
    </button>
  )
}

export interface PickerGridProps {
  /** The group's accessible name. */
  label: string
  /** The group's own test id. */
  testId?: string
  /**
   * Where the group is shown. The title-bar menu, the settings panel and the Settings page
   * can be open at once, so each names its cards apart (`PickerPlacement`).
   */
  placement: PickerPlacement
}

/** The theme grid's choices: the eleven presets, then the custom theme. */
type ThemeChoiceId = DesignThemeId | typeof CUSTOM_THEME_NAME

const THEME_CHOICE_IDS: readonly ThemeChoiceId[] = [...DESIGN_THEME_IDS, CUSTOM_THEME_NAME]

function themeChoiceLabel(id: ThemeChoiceId): string {
  return id === CUSTOM_THEME_NAME ? CUSTOM_THEME_LABEL : DESIGN_THEME_LABELS[id]
}

/**
 * One card per theme id, then Custom, each
 * painted in the active design (or skin) and mode. An unknown stored name paints as
 * `signature`, so that is the card marked for it.
 */
export function ThemeGrid({ label, testId, placement }: PickerGridProps): React.JSX.Element {
  const themeName = useConfigStore((s) => s.config?.theme_name)
  const stored = useConfigStore((s) => s.config?.custom_accent_color)
  // The choice, skins included: a card previews Stitch's palette in Stitch.
  const { choice, mode, themeId, customAccent, colors } = useResolvedColors()
  const gridRef = useRef<HTMLDivElement>(null)
  // What Custom wears: the stored colour, or the accent in use until one is picked.
  const seed = customAccentSeed(stored, colors.accent)
  const palettes = useMemo(() => themePalettes(choice, mode, seed), [choice, mode, seed])
  const checkedId: ThemeChoiceId = customAccent === null ? themeId : CUSTOM_THEME_NAME

  // The window is revealed from the card that was pressed (theme-change, motion.md §1).
  const pick = (id: ThemeChoiceId, origin: Element): void => {
    if (id === themeName) return
    if (id !== CUSTOM_THEME_NAME) void patchAppearance({ theme_name: id }, origin)
    else void patchAppearance({ theme_name: CUSTOM_THEME_NAME, custom_accent_color: seed }, origin)
  }

  return (
    <div className="shell-theme-picker">
      <div ref={gridRef} role="radiogroup" aria-label={label} className="shell-theme-grid" data-testid={testId}>
        {THEME_CHOICE_IDS.map((id, index) => (
          <PickerCard
            key={id}
            id={id}
            index={index}
            ids={THEME_CHOICE_IDS}
            columns={THEME_GRID_COLUMNS}
            label={themeChoiceLabel(id)}
            checked={checkedId === id}
            testId={
              placement === 'menu'
                ? `theme-option-${id}`
                : placement === 'settings'
                  ? `settings-theme-option-${id}`
                  : `settings-page-theme-option-${id}`
            }
            colors={palettes[id]}
            choice={choice}
            gridRef={gridRef}
            onPick={pick}
          />
        ))}
      </div>
      {customAccent === null ? null : <CustomAccentRow color={customAccent} placement={placement} />}
    </div>
  )
}

function themePalettes(
  choice: DesignChoice,
  mode: ColorMode,
  customColor: string
): Record<ThemeChoiceId, ColorTokens> {
  const entries = THEME_CHOICE_IDS.map(
    (id) => [id, resolveDesignTokens(choice, mode, id, customColor).colors] as const
  )
  return Object.fromEntries(entries) as Record<ThemeChoiceId, ColorTokens>
}

/** How long a colour rests before it is saved: a drag previews, and only its end persists. */
export const CUSTOM_ACCENT_COMMIT_MS = 280

/**
 * The custom theme's colour: the platform's colour well and the same value as hex. Every
 * change repaints the window at once, without the reveal (a drag is already continuous
 * motion), and is saved once it has rested, or when the row goes away.
 */
function CustomAccentRow({
  color,
  placement
}: {
  color: string
  placement: PickerGridProps['placement']
}): React.JSX.Element {
  // The hex field's text while it is being typed; `null` shows the colour in use.
  const [draft, setDraft] = useState<string | null>(null)
  const latest = useRef(color)
  const timer = useRef<number | null>(null)

  const commit = useCallback((): void => {
    timer.current = null
    void useConfigStore.getState().patchOptimistic({ custom_accent_color: latest.current })
  }, [])

  const preview = (next: string): void => {
    if (next === latest.current) return
    latest.current = next
    useConfigStore.getState().previewAppearance({ custom_accent_color: next })
    if (timer.current !== null) window.clearTimeout(timer.current)
    timer.current = window.setTimeout(commit, CUSTOM_ACCENT_COMMIT_MS)
  }

  // A colour still resting when the row goes away (the menu closes) is saved then.
  useEffect(
    () => () => {
      if (timer.current === null) return
      window.clearTimeout(timer.current)
      commit()
    },
    [commit]
  )

  return (
    <div className="shell-theme-custom">
      <input
        type="color"
        aria-label="Custom accent colour"
        className="shell-theme-custom-color kit-focus"
        data-testid={
          placement === 'menu'
            ? 'theme-custom-color'
            : placement === 'settings'
              ? 'settings-theme-custom-color'
              : 'settings-page-theme-custom-color'
        }
        value={color}
        onChange={(event) => preview(event.target.value)}
      />
      <TextField
        aria-label="Custom accent colour, as hex"
        className="shell-theme-custom-hex"
        data-testid={
          placement === 'menu'
            ? 'theme-custom-hex'
            : placement === 'settings'
              ? 'settings-theme-custom-hex'
              : 'settings-page-theme-custom-hex'
        }
        value={draft ?? color}
        maxLength={7}
        spellCheck={false}
        autoComplete="off"
        onChange={(event) => {
          setDraft(event.target.value)
          const parsed = parseHexInput(event.target.value)
          if (parsed !== null) preview(parsed)
        }}
        onBlur={() => setDraft(null)}
      />
    </div>
  )
}

/**
 * One card per design choice (the two designs, then the Stitch skin), each painted in the
 * active theme and mode and drawn with that choice's window arrangement.
 */
export function DesignGrid({ label, testId, placement }: PickerGridProps): React.JSX.Element {
  const themeName = useConfigStore((s) => s.config?.theme_name)
  const { choice, mode, themeId, customAccent } = useResolvedColors()
  const gridRef = useRef<HTMLDivElement>(null)
  const palettes = useMemo(() => {
    const entries = DESIGN_CHOICES.map(
      (id) => [id, resolveDesignTokens(id, mode, themeName ?? themeId, customAccent).colors] as const
    )
    return Object.fromEntries(entries) as Record<DesignChoice, ColorTokens>
  }, [mode, themeName, themeId, customAccent])

  const pick = (id: DesignChoice, origin: Element): void => {
    if (id !== choice) void patchAppearance({ design_style: id }, origin)
  }

  return (
    <div ref={gridRef} role="radiogroup" aria-label={label} className="shell-theme-grid" data-testid={testId}>
      {DESIGN_CHOICES.map((id, index) => (
        <PickerCard
          key={id}
          id={id}
          index={index}
          ids={DESIGN_CHOICES}
          columns={DESIGN_CHOICES.length}
          label={DESIGN_LABELS[id]}
          checked={choice === id}
          testId={
            placement === 'menu'
              ? `design-option-${id}`
              : placement === 'settings'
                ? `settings-design-option-${id}`
                : `settings-page-design-option-${id}`
          }
          colors={palettes[id]}
          choice={id}
          gridRef={gridRef}
          onPick={pick}
        />
      ))}
    </div>
  )
}
