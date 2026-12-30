import { skinOf, structuralDesignOf, type DesignChoice, type DesignStyle } from '@shared/config'
import {
  COMPOSITE_TEMPLATES,
  SKIN_COMPOSITE_TEMPLATES,
  SIGNAL_ACCENTS,
  SIGNAL_AMOLED_SURFACES,
  SIGNAL_HIGH_CONTRAST,
  SIGNAL_NEUTRALS,
  WORKBENCH_AMOLED_SURFACES,
  WORKBENCH_DERIVED_ACCENTS,
  WORKBENCH_NEUTRALS,
  WORKBENCH_OWN_ACCENTS,
  type SignalAccentId,
  type SignalPaintedAccent,
  type WorkbenchAccentId,
  type WorkbenchOwnAccentId,
  type WorkbenchPaintedAccent
} from './design-token-data'
import {
  customAccentOf,
  customSignalAccent,
  customStitchPalette,
  customWorkbenchAccent
} from './custom-accent'
import { TRANSPARENT, mixSrgb, setAlpha } from './srgb'
import { resolveStitch, resolveStitchPalette } from './stitch-tokens'

/**
 * The colour-token contract of the two visual identities, and the
 * resolver that turns (design, mode, theme_name) into concrete colours.
 *
 * Specification: the measurements (the contract) and
 * the measurements (the eleven theme ids, §1, and the
 * resolver's order). Every value is a concrete sRGB string — `#rrggbb` or
 * `rgba(r, g, b, a)` — because JavaScript reads these colours too (canvas,
 * sandboxed SVG preview), and an unresolved `var` or `oklch` is useless
 * there. The values a prototype paints itself are its painted values, captured
 * in `tests/fixtures/design-tokens/` and proven by `design-tokens.test.ts`.
 */

// ── The contract ────────────────────────────────────────────────────────────

/** Every colour token, by group, in the order of tokens.md §2. */
export const COLOR_TOKEN_GROUPS = {
  surface: [
    'surface-app',
    'surface',
    'surface-raised',
    'surface-overlay',
    'surface-sunken',
    'surface-muted',
    'surface-inset',
    'surface-glass',
    'surface-glass-strong',
    'surface-inverse'
  ],
  fg: ['fg', 'fg-muted', 'fg-subtle', 'fg-faint', 'fg-on-accent', 'fg-inverse', 'fg-on-danger'],
  line: ['line', 'line-strong'],
  state: ['state-hover', 'state-active', 'state-selected'],
  accent: [
    'accent',
    'accent-hover',
    'accent-pressed',
    'accent-text',
    'accent-soft',
    'accent-softer',
    'accent-line',
    'accent-glow',
    'accent-text-inverse',
    'focus-ring'
  ],
  magic: ['magic-start', 'magic-end', 'magic-text', 'magic-soft'],
  status: [
    'danger',
    'danger-text',
    'danger-soft',
    'danger-line',
    'warning-text',
    'warning-soft',
    'warning-line',
    'success-text',
    'success-soft',
    'info-text',
    'info-soft'
  ],
  syntax: [
    'syntax-key',
    'syntax-string',
    'syntax-number',
    'syntax-keyword',
    'syntax-function',
    'syntax-comment',
    'syntax-punct'
  ],
  effect: ['scrim', 'glow-start', 'glow-end', 'shadow-umbra']
} as const

export type ColorTokenGroup = keyof typeof COLOR_TOKEN_GROUPS
export type ColorTokenName = (typeof COLOR_TOKEN_GROUPS)[ColorTokenGroup][number]

/** One concrete sRGB string per contract token. A missing token is a compile error. */
export type ColorTokens = { readonly [K in ColorTokenName]: string }

export const COLOR_TOKEN_NAMES: readonly ColorTokenName[] = Object.values(COLOR_TOKEN_GROUPS).flat()

/**
 * Composite tokens (tokens.md §3.6). They are static CSS per design and mode;
 * the resolver also returns them with every colour reference resolved, for
 * code that needs the painted string.
 */
export const COMPOSITE_TOKEN_NAMES = [
  'shadow-1',
  'shadow-2',
  'shadow-3',
  'shadow-dock',
  'shadow-card',
  'focus-halo',
  'magic-gradient',
  'app-backdrop'
] as const

export type CompositeTokenName = (typeof COMPOSITE_TOKEN_NAMES)[number]
export type CompositeTokens = { readonly [K in CompositeTokenName]: string }

/** The CSS custom property a token is applied as: `surface-app` → `--surface-app`. */
export function tokenVar(token: ColorTokenName | CompositeTokenName): `--${string}` {
  return `--${token}`
}

// ── Themes ──────────────────────────────────────────────────────────────────

/** Light or dark, after `theme_mode` (`system` | `light` | `dark`) is resolved. */
export type ColorMode = 'light' | 'dark'
/** `amoled` swaps the dark surfaces for a black ladder; light mode ignores it. */
export type SurfaceMode = 'normal' | 'amoled'
/** `high` strengthens the text levels and the lines. */
export type ContrastMode = 'normal' | 'high'

/** The eleven `theme_name` values, in picker order: `signature` first (themes.md §1). */
export const DESIGN_THEME_IDS = [
  'signature',
  'stitch',
  'ocean',
  'forest',
  'sunset',
  'rose',
  'slate',
  'corporate',
  'high_contrast_light',
  'amoled',
  'winui3'
] as const

export type DesignThemeId = (typeof DESIGN_THEME_IDS)[number]

/** What an unknown `theme_name` resolves to (themes.md §6). */
export const FALLBACK_DESIGN_THEME: DesignThemeId = 'signature'

/** The names the theme menu shows (themes.md §1, the Notes column). */
export const DESIGN_THEME_LABELS: Readonly<Record<DesignThemeId, string>> = {
  signature: 'Signature',
  stitch: 'Stitch Purple',
  ocean: 'Ocean Blue',
  forest: 'Forest Green',
  sunset: 'Sunset Orange',
  rose: 'Rose Pink',
  slate: 'Slate Gray',
  corporate: 'Corporate Blue',
  high_contrast_light: 'High Contrast',
  amoled: 'AMOLED Black',
  winui3: 'Windows 11'
}

export interface ThemeTraits {
  /** The accent family in Signal (themes.md §2). */
  readonly signal: SignalAccentId
  /** The accent family in Workbench (themes.md §4). */
  readonly workbench: WorkbenchAccentId
  readonly surface: SurfaceMode
  readonly contrast: ContrastMode
}

/** themes.md §1: theme id → accent family per design, surface mode, contrast mode. */
export const THEME_TRAITS: Readonly<Record<DesignThemeId, ThemeTraits>> = {
  signature: { signal: 'volt', workbench: 'cobalt', surface: 'normal', contrast: 'normal' },
  stitch: { signal: 'iris', workbench: 'violet', surface: 'normal', contrast: 'normal' },
  ocean: { signal: 'ocean', workbench: 'ocean', surface: 'normal', contrast: 'normal' },
  forest: { signal: 'forest', workbench: 'jade', surface: 'normal', contrast: 'normal' },
  sunset: { signal: 'sunset', workbench: 'ember', surface: 'normal', contrast: 'normal' },
  rose: { signal: 'rose', workbench: 'rose', surface: 'normal', contrast: 'normal' },
  slate: { signal: 'slate', workbench: 'slate', surface: 'normal', contrast: 'normal' },
  corporate: { signal: 'cobalt', workbench: 'navy', surface: 'normal', contrast: 'normal' },
  high_contrast_light: { signal: 'cobalt', workbench: 'navy', surface: 'amoled', contrast: 'high' },
  amoled: { signal: 'iris', workbench: 'violet', surface: 'amoled', contrast: 'normal' },
  winui3: { signal: 'windows', workbench: 'windows', surface: 'normal', contrast: 'normal' }
}

export function isDesignThemeId(value: string): value is DesignThemeId {
  return (DESIGN_THEME_IDS as readonly string[]).includes(value)
}

/** A stored `theme_name`, with anything unknown read as `signature`. */
export function designThemeIdOf(themeName: string): DesignThemeId {
  return isDesignThemeId(themeName) ? themeName : FALLBACK_DESIGN_THEME
}

/**
 * One point in the space the prototypes paint: a design, a mode, one of that
 * design's accent families, and the two switches. Every theme id maps onto
 * one (`designVariantFor`); the prototype fixtures address the rest.
 */
export type DesignVariant =
  | {
      readonly design: 'signal'
      readonly mode: ColorMode
      readonly accent: SignalAccentId
      readonly surface: SurfaceMode
      readonly contrast: ContrastMode
    }
  | {
      readonly design: 'workbench'
      readonly mode: ColorMode
      readonly accent: WorkbenchAccentId
      readonly surface: SurfaceMode
      readonly contrast: ContrastMode
    }

export function designVariantFor(
  design: DesignStyle,
  mode: ColorMode,
  themeName: string
): DesignVariant {
  const traits = THEME_TRAITS[designThemeIdOf(themeName)]
  const { surface, contrast } = traits
  return design === 'signal'
    ? { design, mode, accent: traits.signal, surface, contrast }
    : { design, mode, accent: traits.workbench, surface, contrast }
}

// ── The resolver ────────────────────────────────────────────────────────────

export interface ResolvedDesignTokens {
  readonly variant: DesignVariant
  readonly colors: ColorTokens
  /** The composites with every `var(--…)` replaced by its resolved colour. */
  readonly composites: CompositeTokens
}

function otherMode(mode: ColorMode): ColorMode {
  return mode === 'dark' ? 'light' : 'dark'
}

/** The surface mode that applies: AMOLED exists only in dark mode. */
function effectiveSurface(mode: ColorMode, surface: SurfaceMode): SurfaceMode {
  return mode === 'dark' ? surface : 'normal'
}

/** themes.md §5: the window glow is off on black surfaces and in high contrast. */
function glowIsOn(surface: SurfaceMode, contrast: ContrastMode): boolean {
  return surface === 'normal' && contrast === 'normal'
}

/** A Signal accent family in both modes: a toast wears the other mode's accent text. */
type SignalFamily = { readonly [M in ColorMode]: SignalPaintedAccent }

function resolveSignal(
  mode: ColorMode,
  families: SignalFamily,
  surface: SurfaceMode,
  contrast: ContrastMode
): ColorTokens {
  const contrastSet =
    mode === 'light'
      ? SIGNAL_HIGH_CONTRAST.light
      : surface === 'amoled'
        ? SIGNAL_HIGH_CONTRAST['dark-amoled']
        : SIGNAL_HIGH_CONTRAST.dark
  const neutrals = {
    ...SIGNAL_NEUTRALS[mode],
    ...(surface === 'amoled' ? SIGNAL_AMOLED_SURFACES : {}),
    ...(contrast === 'high' ? contrastSet : {})
  }
  const family = families[mode]
  const glow = glowIsOn(surface, contrast)
  return {
    ...neutrals,
    accent: family.accent,
    'accent-hover': family['accent-hover'],
    // Signal shows a press by scale, not by colour (tokens.md §2.5).
    'accent-pressed': family.accent,
    'accent-text': family['accent-text'],
    'accent-soft': family['accent-soft'],
    // Signal has one soft tint.
    'accent-softer': family['accent-soft'],
    'accent-line': family['accent-line'],
    'accent-glow': family['accent-glow'],
    // A toast is the other mode's surface, so it takes that mode's accent text.
    'accent-text-inverse': families[otherMode(mode)]['accent-text'],
    'focus-ring': family['accent-text'],
    'fg-on-accent': family['fg-on-accent'],
    // Signal has no magic role: the prompt-rewriting controls are accent-tinted.
    'magic-start': family.accent,
    'magic-end': family.accent,
    'magic-text': family['accent-text'],
    'magic-soft': family['accent-soft'],
    'glow-start': glow ? setAlpha(family.accent, 0.07) : TRANSPARENT,
    'glow-end': glow ? setAlpha(family.accent, 0.04) : TRANSPARENT
  }
}

/**
 * Workbench's high-contrast rule (themes.md §3.2), mixed in sRGB against the
 * resolved `--surface`: muted text becomes `--fg`, subtle text `--fg` at 86%,
 * faint `--fg` at 62%, and the lines `--fg` at 34% and 60% alpha.
 */
function workbenchHighContrast(fg: string, surface: string): {
  readonly 'fg-muted': string
  readonly 'fg-subtle': string
  readonly 'fg-faint': string
  readonly line: string
  readonly 'line-strong': string
  readonly 'syntax-punct': string
} {
  const subtle = mixSrgb(fg, surface, 0.86)
  return {
    'fg-muted': fg,
    'fg-subtle': subtle,
    'fg-faint': mixSrgb(fg, surface, 0.62),
    line: setAlpha(fg, 0.34),
    'line-strong': setAlpha(fg, 0.6),
    'syntax-punct': subtle
  }
}

type WorkbenchFamily = Pick<
  ColorTokens,
  | 'accent'
  | 'accent-hover'
  | 'accent-pressed'
  | 'accent-text'
  | 'accent-soft'
  | 'accent-softer'
  | 'accent-line'
  | 'accent-glow'
  | 'focus-ring'
  | 'fg-on-accent'
>

function workbenchFamily(accentId: WorkbenchAccentId, mode: ColorMode): WorkbenchFamily {
  if (isWorkbenchOwnAccent(accentId)) {
    return withWorkbenchEdges(WORKBENCH_OWN_ACCENTS[accentId][mode])
  }
  // The prototype paints its four own families' tints; a derived family takes
  // the alphas those four share (themes.md §4.2).
  const base = WORKBENCH_DERIVED_ACCENTS[accentId][mode]
  const light = mode === 'light'
  return withWorkbenchEdges({
    ...base,
    'accent-soft': setAlpha(base.accent, light ? 0.1 : 0.15),
    'accent-softer': setAlpha(base.accent, light ? 0.055 : 0.07)
  })
}

/**
 * Workbench has no accent-line or accent-glow token. The composer's focus
 * border mixes the accent at 65%; Send's shadow is the accent at 70%
 * (tokens.md §2.5).
 */
function withWorkbenchEdges<T extends { readonly accent: string }>(
  family: T
): T & { readonly 'accent-line': string; readonly 'accent-glow': string } {
  return {
    ...family,
    'accent-line': setAlpha(family.accent, 0.65),
    'accent-glow': setAlpha(family.accent, 0.7)
  }
}

function isWorkbenchOwnAccent(id: WorkbenchAccentId): id is WorkbenchOwnAccentId {
  return Object.hasOwn(WORKBENCH_OWN_ACCENTS, id)
}

function resolveWorkbench(
  mode: ColorMode,
  family: WorkbenchFamily,
  surface: SurfaceMode,
  contrast: ContrastMode
): ColorTokens {
  const surfaced = {
    ...WORKBENCH_NEUTRALS[mode],
    ...(surface === 'amoled' ? WORKBENCH_AMOLED_SURFACES : {})
  }
  const neutrals = {
    ...surfaced,
    ...(contrast === 'high' ? workbenchHighContrast(surfaced.fg, surfaced.surface) : {})
  }
  const glow = glowIsOn(surface, contrast)
  return {
    ...neutrals,
    ...family,
    // Workbench has no neutral selection: its selected row is accent-softer.
    'state-selected': family['accent-softer'],
    // The toast's action label: --bg 80% + --accent 20%, mixed in sRGB.
    'accent-text-inverse': mixSrgb(neutrals['surface-app'], family.accent, 0.8),
    'glow-start': glow ? neutrals['glow-start'] : TRANSPARENT,
    'glow-end': glow ? neutrals['glow-end'] : TRANSPARENT
  }
}

const VAR_REFERENCE = /var\(--([a-z0-9-]+)\)/g

function isColorTokenName(name: string): name is ColorTokenName {
  return (COLOR_TOKEN_NAMES as readonly string[]).includes(name)
}

/** Replaces every `var(--token)` in a composite with that token's resolved colour. */
export function resolveComposite(template: string, colors: ColorTokens): string {
  return template.replace(VAR_REFERENCE, (_match, name: string) => {
    if (!isColorTokenName(name)) throw new Error(`Composite names an unknown token: --${name}`)
    return colors[name]
  })
}

/** Resolves one variant. Light mode ignores the AMOLED switch. */
export function resolveDesignVariant(variant: DesignVariant): ResolvedDesignTokens {
  const surface = effectiveSurface(variant.mode, variant.surface)
  const colors =
    variant.design === 'signal'
      ? resolveSignal(variant.mode, SIGNAL_ACCENTS[variant.accent], surface, variant.contrast)
      : resolveWorkbench(variant.mode, workbenchFamily(variant.accent, variant.mode), surface, variant.contrast)
  return {
    variant,
    colors,
    composites: resolveComposites(COMPOSITE_TEMPLATES[variant.design][variant.mode], colors)
  }
}

/**
 * Resolves the custom theme in one design: the variant's own surfaces and
 * switches, under an accent family drawn from `pick` (`custom-accent.ts`) in place of the
 * variant's preset family.
 */
function resolveCustomVariant(variant: DesignVariant, pick: string): ResolvedDesignTokens {
  const surface = effectiveSurface(variant.mode, variant.surface)
  const colors =
    variant.design === 'signal'
      ? resolveSignal(
          variant.mode,
          { light: customSignalAccent(pick, 'light'), dark: customSignalAccent(pick, 'dark') },
          surface,
          variant.contrast
        )
      : resolveWorkbench(
          variant.mode,
          withWorkbenchEdges<WorkbenchPaintedAccent>(customWorkbenchAccent(pick, variant.mode)),
          surface,
          variant.contrast
        )
  return {
    variant,
    colors,
    composites: resolveComposites(COMPOSITE_TEMPLATES[variant.design][variant.mode], colors)
  }
}

function resolveComposites(t: CompositeTokens, colors: ColorTokens): CompositeTokens {
  return {
    'shadow-1': resolveComposite(t['shadow-1'], colors),
    'shadow-2': resolveComposite(t['shadow-2'], colors),
    'shadow-3': resolveComposite(t['shadow-3'], colors),
    'shadow-dock': resolveComposite(t['shadow-dock'], colors),
    'shadow-card': resolveComposite(t['shadow-card'], colors),
    'focus-halo': resolveComposite(t['focus-halo'], colors),
    'magic-gradient': resolveComposite(t['magic-gradient'], colors),
    'app-backdrop': resolveComposite(t['app-backdrop'], colors)
  }
}

/**
 * The colours of one design or skin, in one mode, for one `theme_name`
 * (themes.md §6). An unknown theme name resolves as `signature`.
 *
 * A skin resolves its own colours and composites; its `variant` is the
 * structural design's, the one whose layout it wears.
 *
 * `customAccent` is the stored `custom_accent_color`. It matters only for the custom
 * theme (`theme_name: 'custom'`), which wears the surfaces of `signature` under an
 * accent drawn from that colour; without a valid colour it resolves as `signature`.
 */
export function resolveDesignTokens(
  choice: DesignChoice,
  mode: ColorMode,
  themeName: string,
  customAccent?: string | null
): ResolvedDesignTokens {
  const variant = designVariantFor(structuralDesignOf(choice), mode, themeName)
  const pick = customAccentOf(themeName, customAccent)
  const skin = skinOf(choice)
  if (skin === null) return pick === null ? resolveDesignVariant(variant) : resolveCustomVariant(variant, pick)
  const colors =
    pick === null
      ? resolveStitch(mode, themeName, variant.contrast)
      : resolveStitchPalette(customStitchPalette(pick), mode, variant.contrast)
  return {
    variant,
    colors,
    composites: resolveComposites(SKIN_COMPOSITE_TEMPLATES[skin][mode], colors)
  }
}
