import {
  stitchModePalette,
  stitchPaletteFor,
  type StitchModePalette,
  type StitchPalette
} from '@shared/stitch-palettes'
import { SIGNAL_NEUTRALS } from './design-token-data'
import type { ColorMode, ColorTokens, ContrastMode } from './design-tokens'
import { compositeOver, contrastRatio, mixSrgb, setAlpha } from './srgb'

/**
 * The colours of the Stitch skin: the Flutter build's palettes,
 * restored as the 58-token contract over Signal's structure.
 *
 * Not a replica of the old Material 3 scheme (the tonal-spot generator is
 * gone, and the brief was a refined return, not a copy). Each token reads the
 * palette field the old `--c-*` variable it replaced was built from
 * (the measurements, read in reverse): the Mica
 * stops become the app backdrop, the surface and its container the page and
 * the filled fields, the translucent card the raised surface, the border the
 * lines, and primary / light the accent. The status and syntax colours no
 * palette ever named come from Signal, whose values already pass on light and
 * dark surfaces. Every text colour is then nudged, if it must be, until it
 * reaches WCAG AA on each surface it is painted on.
 */

const WHITE = '#ffffff'
const BLACK = '#000000'

/** The AA ratio for body text. */
const TEXT_AA = 4.5
/** What placeholder and disabled text keep: the UI-component ratio. */
const FAINT_MIN = 3
/**
 * Text on a tinted layer is measured against the layer as resolved here and as
 * the page rounds it, so the target keeps a small margin over AA.
 */
const TINTED_AA = 4.6
/**
 * How far each text level stands from `--surface` : the old palettes' text read too faintly, so each level is moved
 * toward the level above it until it reaches its ratio. The same levels Signal
 * and Workbench hold; `stitch-theme.test.ts` proves them for every palette.
 */
export const STITCH_TEXT_LEVELS = { fg: 15, muted: 12, subtle: 8, faint: 4.6 } as const

/**
 * Moves `color` toward `toward` in small sRGB steps until it reaches `ratio`
 * on every background, or becomes `toward` itself.
 */
export function withContrast(
  color: string,
  toward: string,
  backgrounds: readonly string[],
  ratio: number
): string {
  for (let step = 0; step <= 25; step += 1) {
    const candidate = step === 0 ? color : mixSrgb(toward, color, step / 25)
    if (backgrounds.every((bg) => contrastRatio(candidate, bg) >= ratio)) return candidate
  }
  return toward
}

/** Whichever of `inks` reads best on `fill`. */
function bestInk(fill: string, inks: readonly string[]): string {
  let best = inks[0] ?? WHITE
  for (const ink of inks) if (contrastRatio(ink, fill) > contrastRatio(best, fill)) best = ink
  return best
}

interface StitchSurfaces {
  readonly app: string
  readonly surface: string
  readonly raised: string
  readonly overlay: string
  readonly sunken: string
  readonly muted: string
  readonly inset: string
}

function surfacesOf(palette: StitchPalette, mode: ColorMode): StitchSurfaces {
  const p = stitchModePalette(palette, mode)
  if (mode === 'light') {
    return {
      app: p.micaBase,
      surface: p.surface,
      // The old translucent card (white at the card opacity), painted onto the surface.
      raised: compositeOver(setAlpha(WHITE, palette.cardOpacity), p.surface),
      overlay: WHITE,
      sunken: p.micaEnd,
      // The old filled input: the surface container.
      muted: p.surfaceContainer,
      inset: mixSrgb(p.border, p.surfaceContainer, 0.3)
    }
  }
  const surface = mixSrgb(p.surfaceContainer, p.surface, 0.35)
  return {
    app: p.micaBase,
    surface,
    raised: compositeOver(setAlpha(p.surfaceContainer, palette.cardOpacity), surface),
    overlay: mixSrgb(p.textPrimary, p.surfaceContainer, 0.05),
    sunken: mixSrgb(BLACK, p.surface, 0.22),
    muted: p.surfaceContainer,
    inset: mixSrgb(BLACK, p.surface, 0.35)
  }
}

/** The fill a solid accent button wears, and the ink that reads on it. */
function accentFill(palette: StitchPalette, mode: ColorMode): { fill: string; ink: string } {
  const p = stitchModePalette(palette, mode)
  if (mode === 'light') {
    // White on the brand colour, as the old filled buttons were; the deep shade
    // stands in where white would not reach AA on the primary.
    const fill = contrastRatio(WHITE, palette.primary) >= TEXT_AA ? palette.primary : palette.deep
    const ink = bestInk(fill, [WHITE, p.textPrimary])
    return { fill: withContrast(fill, ink === WHITE ? BLACK : WHITE, [ink], TEXT_AA), ink }
  }
  // The old dark scheme's on-primary was a deep tone of the same hue: the
  // palette's own dark surface, where it reaches AA.
  const fill = palette.light
  const ink = contrastRatio(p.surface, fill) >= TEXT_AA ? p.surface : bestInk(fill, [BLACK, WHITE])
  return { fill: withContrast(fill, ink === WHITE ? BLACK : WHITE, [ink], TEXT_AA), ink }
}

/** The accent as text, readable on every surface of its mode. */
function accentText(palette: StitchPalette, mode: ColorMode, backgrounds: readonly string[]): string {
  const p = stitchModePalette(palette, mode)
  return mode === 'light'
    ? withContrast(palette.primary, p.textPrimary, backgrounds, TINTED_AA)
    : withContrast(palette.light, WHITE, backgrounds, TINTED_AA)
}

/** Text sits on the page, on cards, on the filled fields and in popovers. */
function textBackgrounds(s: StitchSurfaces): readonly string[] {
  return [s.app, s.surface, s.raised, s.overlay, s.muted, s.sunken]
}

/**
 * Every surface with one translucent layer on top, and with the stacks the app
 * actually paints: a badge or a hovered row on the accent's selected tint, or
 * the selected tint on a pressed row. `stacks` lists [under, over] pairs. The
 * design audit measures text on all of these.
 */
export function layeredBackgrounds(
  surfaces: readonly string[],
  tints: readonly string[],
  stacks: ReadonlyArray<readonly [string, string]> = []
): string[] {
  const out = new Set<string>(surfaces)
  for (const bg of surfaces) {
    for (const tint of tints) out.add(compositeOver(tint, bg))
    for (const [under, over] of stacks) out.add(compositeOver(over, compositeOver(under, bg)))
  }
  return [...out]
}

/**
 * The high-contrast rule Workbench uses (themes.md §3.2), applied to Stitch's
 * palette: muted text becomes the full ink, the quieter levels move most of
 * the way to it, and the lines strengthen.
 */
function highContrast(fg: string, surface: string): Partial<ColorTokens> {
  const subtle = mixSrgb(fg, surface, 0.86)
  return {
    'fg-muted': fg,
    'fg-subtle': subtle,
    'fg-faint': mixSrgb(fg, surface, 0.62),
    line: setAlpha(fg, 0.34),
    'line-strong': setAlpha(fg, 0.6),
    'syntax-comment': subtle,
    'syntax-punct': subtle
  }
}

/** The other mode's text, for the inverse surface a toast wears. */
function inverseOf(palette: StitchPalette, mode: ColorMode): { surface: string; fg: string } {
  const other: StitchModePalette = stitchModePalette(palette, mode === 'light' ? 'dark' : 'light')
  return mode === 'light'
    ? { surface: other.surfaceContainer, fg: other.textPrimary }
    : { surface: other.surface, fg: other.textPrimary }
}

/** Resolves one palette in one mode. */
export function resolveStitchPalette(
  palette: StitchPalette,
  mode: ColorMode,
  contrast: ContrastMode
): ColorTokens {
  const base = SIGNAL_NEUTRALS[mode]
  const p = stitchModePalette(palette, mode)
  const s = surfacesOf(palette, mode)
  const light = mode === 'light'
  const onText = textBackgrounds(s)
  const ink = light ? BLACK : WHITE

  const { fill, ink: onAccent } = accentFill(palette, mode)
  const soft = setAlpha(fill, light ? 0.1 : 0.14)
  const danger = p.error
  const dangerSoft = setAlpha(danger, light ? 0.1 : 0.14)
  // The selected row, the hover and press layers, the accent and danger tints,
  // and the accent tint stacked with itself or with a hover or press layer.
  const hoverLayer = base['state-hover']
  const activeLayer = base['state-active']
  const tints = [soft, hoverLayer, activeLayer, dangerSoft]
  const onTinted = layeredBackgrounds(onText, tints, [
    [soft, soft],
    [soft, hoverLayer],
    [soft, activeLayer],
    [activeLayer, soft],
    [hoverLayer, soft]
  ])
  // Tertiary and status text are never drawn on a stack (tokens.md §2.2), only on one layer.
  const onOneLayer = layeredBackgrounds(onText, tints)

  // Each level first clears AA wherever it is drawn, then reaches its level on --surface.
  const onSurface = [s.surface]
  const fg = withContrast(withContrast(p.textPrimary, ink, onText, 7), ink, onSurface, STITCH_TEXT_LEVELS.fg)
  const fgMuted = withContrast(
    withContrast(p.textSecondary, fg, onTinted, TINTED_AA),
    fg,
    onSurface,
    STITCH_TEXT_LEVELS.muted
  )
  const fgSubtle = withContrast(
    withContrast(mixSrgb(p.textSecondary, p.textHint, 0.55), fg, onOneLayer, TINTED_AA),
    fg,
    onSurface,
    STITCH_TEXT_LEVELS.subtle
  )
  const fgFaint = withContrast(
    withContrast(p.textHint, fg, onText, FAINT_MIN),
    fg,
    onSurface,
    STITCH_TEXT_LEVELS.faint
  )

  const text = accentText(palette, mode, onTinted)
  // Hover moves the fill away from its ink, so the label only gains contrast.
  const hover = mixSrgb(onAccent === WHITE ? BLACK : WHITE, fill, 0.1)

  const inverse = inverseOf(palette, mode)
  const otherMode: ColorMode = light ? 'dark' : 'light'
  const otherText = accentText(palette, otherMode, [inverse.surface])

  // Status text sits in its notice's tint or on a row, never on a stack.
  const dangerText = withContrast(danger, light ? p.textPrimary : WHITE, onOneLayer, TINTED_AA)
  const successText = withContrast(palette.success, light ? p.textPrimary : WHITE, onOneLayer, TINTED_AA)

  const tokens: ColorTokens = {
    ...base,
    'surface-app': s.app,
    surface: s.surface,
    'surface-raised': s.raised,
    'surface-overlay': s.overlay,
    'surface-sunken': s.sunken,
    'surface-muted': s.muted,
    'surface-inset': s.inset,
    'surface-glass': setAlpha(s.raised, light ? 0.8 : 0.78),
    'surface-glass-strong': setAlpha(s.overlay, light ? 0.92 : 0.9),
    'surface-inverse': inverse.surface,
    fg,
    'fg-muted': fgMuted,
    'fg-subtle': fgSubtle,
    'fg-faint': fgFaint,
    'fg-on-accent': onAccent,
    'fg-inverse': inverse.fg,
    'fg-on-danger': bestInk(danger, [WHITE, base['fg-on-danger']]),
    line: p.border,
    'line-strong': mixSrgb(p.textHint, p.border, 0.45),
    // The old navigation indicator: the accent at 10% (light) or 14% (dark).
    'state-selected': soft,
    accent: fill,
    'accent-hover': hover,
    // Signal shows a press by scale, not by colour; Stitch wears Signal's motion.
    'accent-pressed': fill,
    'accent-text': text,
    'accent-soft': soft,
    'accent-softer': setAlpha(fill, light ? 0.06 : 0.08),
    'accent-line': setAlpha(fill, 0.4),
    'accent-glow': setAlpha(fill, 0.22),
    'accent-text-inverse': otherText,
    'focus-ring': text,
    // Like Signal, Stitch has no magic role: the rewriting controls are accent-tinted.
    'magic-start': fill,
    'magic-end': palette.deep,
    'magic-text': text,
    'magic-soft': soft,
    danger,
    'danger-text': dangerText,
    'danger-soft': dangerSoft,
    'danger-line': setAlpha(danger, 0.4),
    'success-text': successText,
    'success-soft': setAlpha(palette.success, light ? 0.16 : 0.14),
    'warning-text': withContrast(base['warning-text'], fg, onTinted, TINTED_AA),
    'info-text': withContrast(base['info-text'], fg, onTinted, TINTED_AA),
    'syntax-key': withContrast(base['syntax-key'], fg, onTinted, TINTED_AA),
    'syntax-string': withContrast(base['syntax-string'], fg, onTinted, TINTED_AA),
    'syntax-number': withContrast(base['syntax-number'], fg, onTinted, TINTED_AA),
    'syntax-keyword': withContrast(base['syntax-keyword'], fg, onTinted, TINTED_AA),
    'syntax-function': withContrast(base['syntax-function'], fg, onTinted, TINTED_AA),
    'syntax-comment': fgSubtle,
    'syntax-punct': fgSubtle,
    // The Mica gradient's two stops (the app backdrop paints them).
    'glow-start': p.micaBase,
    'glow-end': p.micaEnd
  }
  return contrast === 'high' ? { ...tokens, ...highContrast(fg, s.surface) } : tokens
}

/** The colours of Stitch in one mode for one `theme_name`. */
export function resolveStitch(mode: ColorMode, themeName: string, contrast: ContrastMode): ColorTokens {
  return resolveStitchPalette(stitchPaletteFor(themeName), mode, contrast)
}
