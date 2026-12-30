import { CUSTOM_THEME_NAME, isCustomAccentColor } from '@shared/config'
import { STITCH_PALETTES, type StitchPalette } from '@shared/stitch-palettes'
import {
  SIGNAL_NEUTRALS,
  WORKBENCH_NEUTRALS,
  type SignalPaintedAccent,
  type WorkbenchPaintedAccent
} from './design-token-data'
import type { ColorMode } from './design-tokens'
import { compositeOver, contrastRatio, formatColor, mixSrgb, parseColor, relativeLuminance, setAlpha } from './srgb'
import { layeredBackgrounds, withContrast } from './stitch-tokens'

/**
 * The custom theme: an accent family drawn from one colour the user picked,
 * worn over each design's own neutral surfaces.
 *
 * `theme_name: 'custom'` with a `custom_accent_color` selects it. It is not a twelfth
 * preset: it has no surface or contrast traits of its own (it reads as `signature` for
 * those), only the accent members below, built so that whatever is picked — white, black,
 * a mid grey, a pure yellow — the result still reaches WCAG AA where the presets do:
 *
 * - the fill keeps the pick, moved only as far as its label needs to read at 4.5:1;
 * - the accent as text starts at the pick and moves toward the mode's ink until it reads
 *   at 4.5:1 on every surface, tinted or not, that text is painted on;
 * - hover and pressed move the fill away from its label, so the label only gains contrast;
 * - the tints are the fill at each design's own alphas, thinned where a very light or very
 *   dark pick would otherwise dim the secondary ink of a selected row below 4.5:1.
 */

const WHITE = '#ffffff'
const BLACK = '#000000'

/** The AA ratio for body text. */
const TEXT_AA = 4.5
/** Text on a tinted layer keeps a small margin over AA, as the Stitch resolver does. */
const TINTED_AA = 4.6

/**
 * The colour the custom theme wears, or `null` when the stored theme is not the custom one
 * or no valid colour is stored (it then paints as `signature`).
 */
export function customAccentOf(themeName: string, color: string | null | undefined): string | null {
  if (themeName !== CUSTOM_THEME_NAME) return null
  return typeof color === 'string' && isCustomAccentColor(color) ? color : null
}

/** The custom theme's name in the pickers and the command palette. */
export const CUSTOM_THEME_LABEL = 'Custom'

/**
 * The colour the custom theme starts from: the stored one, or, the first time, the accent
 * the window is wearing, so choosing Custom changes nothing until a colour is picked.
 */
export function customAccentSeed(stored: string | null | undefined, activeAccent: string): string {
  if (typeof stored === 'string' && isCustomAccentColor(stored)) return stored
  return formatColor({ ...parseColor(activeAccent), a: 1 })
}

const HEX_INPUT = /^#?([0-9a-f]{3}|[0-9a-f]{6})$/

/**
 * What a person types as a hex colour, as the stored form: `#rrggbb` in lower case. The
 * hash is optional and three digits stand for six. `null` while it is not yet a colour.
 */
export function parseHexInput(text: string): string | null {
  const digits = HEX_INPUT.exec(text.trim().toLowerCase())?.[1]
  if (digits === undefined) return null
  return digits.length === 3 ? `#${[...digits].map((d) => d + d).join('')}` : `#${digits}`
}

/** What a design's neutrals contribute: where accent text is painted, and by what ink. */
interface AccentGround {
  /** Every opaque surface text sits on, glass included (painted over the page). */
  readonly surfaces: readonly string[]
  /** The mode's primary ink: where accent text heads in light mode. */
  readonly fg: string
  /** The secondary ink, which a tinted row must still carry at AA. */
  readonly fgMuted: string
  /** The ink of the inverse surface; a chip filled with the accent text carries it. */
  readonly fgInverse: string
  readonly hoverLayer: string
  readonly activeLayer: string
}

interface NeutralSurfaces {
  readonly 'surface-app': string
  readonly surface: string
  readonly 'surface-raised': string
  readonly 'surface-overlay': string
  readonly 'surface-sunken': string
  readonly 'surface-muted': string
  readonly 'surface-inset': string
  readonly 'surface-glass': string
  readonly 'surface-glass-strong': string
  readonly fg: string
  readonly 'fg-muted': string
  readonly 'fg-inverse': string
  readonly 'state-hover': string
  readonly 'state-active': string
}

function groundOf(neutrals: NeutralSurfaces): AccentGround {
  const app = neutrals['surface-app']
  return {
    surfaces: [
      app,
      neutrals.surface,
      neutrals['surface-raised'],
      neutrals['surface-overlay'],
      neutrals['surface-sunken'],
      neutrals['surface-muted'],
      neutrals['surface-inset'],
      compositeOver(neutrals['surface-glass'], app),
      compositeOver(neutrals['surface-glass-strong'], app)
    ],
    fg: neutrals.fg,
    fgMuted: neutrals['fg-muted'],
    fgInverse: neutrals['fg-inverse'],
    hoverLayer: neutrals['state-hover'],
    activeLayer: neutrals['state-active']
  }
}

/** The opaque members every design's family is assembled from. */
interface AccentCore {
  readonly fill: string
  /** The label on the fill. */
  readonly ink: string
  readonly hover: string
  readonly pressed: string
  readonly soft: string
  readonly softer: string
  /** The accent as text. */
  readonly text: string
}

function deriveCore(
  pick: string,
  mode: ColorMode,
  ground: AccentGround,
  tintAlpha: (fill: string) => { soft: number; softer: number }
): AccentCore {
  // The label is a near-black of the pick's own hue, or white: whichever reads better.
  const darkInk = mixSrgb(BLACK, pick, 0.86)
  const ink = contrastRatio(WHITE, pick) > contrastRatio(darkInk, pick) ? WHITE : darkInk
  const away = ink === WHITE ? BLACK : WHITE
  const fill = withContrast(pick, away, [ink], TEXT_AA)
  const alpha = tintAlpha(fill)
  const soft = setAlpha(fill, readableTint(fill, alpha.soft, ground))
  const softer = setAlpha(fill, readableTint(fill, alpha.softer, ground))

  // Accent text sits on every surface, on one tint, and on the stacks the app paints:
  // the soft tint under a hover or press layer, or over one (as in `stitch-tokens.ts`).
  const tints = [soft, softer, ground.hoverLayer, ground.activeLayer]
  const backgrounds = [
    ...layeredBackgrounds(ground.surfaces, tints, [
      [soft, soft],
      [soft, ground.hoverLayer],
      [soft, ground.activeLayer],
      [ground.activeLayer, soft],
      [ground.hoverLayer, soft]
    ]),
    ground.fgInverse
  ]
  const text = withContrast(pick, mode === 'light' ? ground.fg : WHITE, backgrounds, TINTED_AA)

  return {
    fill,
    ink,
    hover: mixSrgb(away, fill, 0.1),
    pressed: mixSrgb(away, fill, 0.18),
    soft,
    softer,
    text
  }
}

/**
 * The alpha a tint of `fill` may take: `wanted`, thinned in steps until the secondary ink
 * still reads at AA on every surface under it. The presets' tints never need this; white
 * over a dark surface, or black over a light one, does.
 */
function readableTint(fill: string, wanted: number, ground: AccentGround): number {
  for (let step = 0; step < 10; step += 1) {
    const alpha = wanted * (1 - step / 10)
    const tint = setAlpha(fill, alpha)
    const readable = ground.surfaces.every(
      (surface) => contrastRatio(ground.fgMuted, compositeOver(tint, surface)) >= TEXT_AA
    )
    if (readable) return Number(alpha.toFixed(3))
  }
  return Number((wanted / 10).toFixed(3))
}

/**
 * Signal's family from one pick. Signal's own light fills are bright and tinted at 30%; a
 * dark pick would drown a row at that strength, so it takes the quieter 14%.
 */
export function customSignalAccent(pick: string, mode: ColorMode): SignalPaintedAccent {
  const light = mode === 'light'
  const core = deriveCore(pick, mode, groundOf(SIGNAL_NEUTRALS[mode]), (fill) => {
    const alpha = light ? (relativeLuminance(fill) > 0.4 ? 0.3 : 0.14) : 0.13
    return { soft: alpha, softer: alpha }
  })
  return {
    accent: core.fill,
    'accent-hover': core.hover,
    'accent-text': core.text,
    'accent-soft': core.soft,
    // Signal's light line is the darker tone, its dark line the fill (S tokens).
    'accent-line': light ? setAlpha(core.text, 0.55) : setAlpha(core.fill, 0.38),
    'accent-glow': setAlpha(core.fill, light ? 0.4 : 0.22),
    'fg-on-accent': core.ink
  }
}

/** Workbench's family from one pick, with the tint alphas its derived families share. */
export function customWorkbenchAccent(pick: string, mode: ColorMode): WorkbenchPaintedAccent {
  const light = mode === 'light'
  const core = deriveCore(pick, mode, groundOf(WORKBENCH_NEUTRALS[mode]), () => ({
    soft: light ? 0.1 : 0.15,
    softer: light ? 0.055 : 0.07
  }))
  return {
    accent: core.fill,
    'accent-hover': core.hover,
    'accent-pressed': core.pressed,
    'accent-text': core.text,
    'accent-soft': core.soft,
    'accent-softer': core.softer,
    // The accent text reaches AA on every surface, so it also rings focus at 3:1.
    'focus-ring': core.text,
    'fg-on-accent': core.ink
  }
}

/**
 * Stitch's palette from one pick: the brand colour and the three tones the Stitch resolver
 * reads, over the `stitch` palette's neutrals (the palette an unknown theme name wears, so
 * main paints the window's first frame in the same Mica base). The resolver then nudges
 * every text colour to AA as it does for the ten shipped palettes.
 */
export function customStitchPalette(pick: string): StitchPalette {
  return {
    ...STITCH_PALETTES.stitch,
    primary: pick,
    deep: mixSrgb(BLACK, pick, 0.14),
    light: mixSrgb(WHITE, pick, 0.38),
    pale: mixSrgb(WHITE, pick, 0.86)
  }
}
