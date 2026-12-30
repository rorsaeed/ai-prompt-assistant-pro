import { describe, expect, it } from 'vitest'
import { CUSTOM_THEME_NAME, DESIGN_CHOICES, isCustomAccentColor } from '@shared/config'
import { resolveActiveTheme, assertThemeComplete } from '../../src/renderer/src/theme/active-theme'
import { customAccentOf } from '../../src/renderer/src/theme/custom-accent'
import { resolveDesignTokens, type ColorMode, type ColorTokens } from '../../src/renderer/src/theme/design-tokens'
import { compositeOver, contrastRatio, formatColor } from '../../src/renderer/src/theme/srgb'

/**
 * the custom theme: an accent family drawn from any one colour
 * (`theme/custom-accent.ts`).
 *
 * The eleven presets are hand-checked values; this one is whatever the user picks, so the
 * guarantee has to hold for every pick. The sweep below covers the hue circle at three
 * lightnesses plus the picks most likely to break a derivation: white, black, the greys,
 * and the pure primaries (yellow has the highest luminance of any saturated colour, blue
 * the lowest).
 */

const MODES: readonly ColorMode[] = ['light', 'dark']

function hsl(h: number, s: number, l: number): string {
  const a = s * Math.min(l, 1 - l)
  const f = (n: number): number => {
    const k = (n + h / 30) % 12
    return 255 * (l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1)))
  }
  return formatColor({ r: f(0), g: f(8), b: f(4), a: 1 })
}

const PICKS: readonly string[] = [
  '#ffffff',
  '#000000',
  '#808080',
  '#c0c0c0',
  '#404040',
  '#ffff00',
  '#0000ff',
  '#ff0000',
  '#00ff00',
  '#00ffff',
  '#ff00ff',
  ...Array.from({ length: 12 }, (_, i) => i * 30).flatMap((hue) => [
    hsl(hue, 0.9, 0.25),
    hsl(hue, 0.85, 0.5),
    hsl(hue, 0.9, 0.8)
  ])
]

/** Every opaque surface text is painted on, glass included (over the page). */
function textSurfaces(colors: ColorTokens): string[] {
  const app = colors['surface-app']
  return [
    app,
    colors.surface,
    colors['surface-raised'],
    colors['surface-overlay'],
    colors['surface-sunken'],
    colors['surface-muted'],
    compositeOver(colors['surface-glass'], app),
    compositeOver(colors['surface-glass-strong'], app)
  ]
}

const cases = DESIGN_CHOICES.flatMap((choice) =>
  MODES.flatMap((mode) => PICKS.map((pick) => [choice, mode, pick] as const))
)

describe('the stored custom colour', () => {
  it('is #rrggbb in lower case, and nothing else', () => {
    expect(isCustomAccentColor('#12abef')).toBe(true)
    for (const value of ['', '#12ABEF', '#abc', '12abef', 'rgb(1, 2, 3)', '#12abef80', ' #12abef']) {
      expect(isCustomAccentColor(value), value).toBe(false)
    }
  })

  it('applies only to the custom theme, and only when it is a colour', () => {
    expect(customAccentOf(CUSTOM_THEME_NAME, '#12abef')).toBe('#12abef')
    expect(customAccentOf('ocean', '#12abef')).toBeNull()
    expect(customAccentOf(CUSTOM_THEME_NAME, '')).toBeNull()
    expect(customAccentOf(CUSTOM_THEME_NAME, 'nope')).toBeNull()
    expect(customAccentOf(CUSTOM_THEME_NAME, undefined)).toBeNull()
  })
})

describe('the custom theme resolves like signature without a colour', () => {
  it.each(DESIGN_CHOICES)('in %s', (choice) => {
    for (const mode of MODES) {
      const signature = resolveDesignTokens(choice, mode, 'signature').colors
      expect(resolveDesignTokens(choice, mode, CUSTOM_THEME_NAME).colors).toEqual(signature)
      expect(resolveDesignTokens(choice, mode, CUSTOM_THEME_NAME, '').colors).toEqual(signature)
      expect(resolveDesignTokens(choice, mode, CUSTOM_THEME_NAME, 'red').colors).toEqual(signature)
      // And a stored colour changes nothing while a preset is the theme.
      expect(resolveDesignTokens(choice, mode, 'signature', '#12abef').colors).toEqual(signature)
    }
  })
})

describe('the custom theme wears the pick over the design own surfaces', () => {
  it.each(DESIGN_CHOICES)('keeps every neutral of signature in %s', (choice) => {
    // Stitch resolves its text against its own tints, so only the two designs are compared
    // token for token; Stitch keeps its surfaces, which is what main paints the window in.
    for (const mode of MODES) {
      const signature = resolveDesignTokens(choice, mode, 'signature').colors
      const custom = resolveDesignTokens(choice, mode, CUSTOM_THEME_NAME, '#d6336c').colors
      expect(custom['surface-app']).toBe(signature['surface-app'])
      expect(custom.surface).toBe(signature.surface)
      expect(custom['surface-raised']).toBe(signature['surface-raised'])
      expect(custom.accent).not.toBe(signature.accent)
      if (choice !== 'stitch') {
        expect(custom.fg).toBe(signature.fg)
        expect(custom['fg-muted']).toBe(signature['fg-muted'])
        expect(custom.line).toBe(signature.line)
        expect(custom['danger-text']).toBe(signature['danger-text'])
      }
    }
  })

  it('reports the colour on the active theme, and signature as the theme it stands on', () => {
    const theme = resolveActiveTheme('signal', 'dark', CUSTOM_THEME_NAME, '#d6336c')
    expect(theme.customAccent).toBe('#d6336c')
    expect(theme.themeId).toBe('signature')
    expect(resolveActiveTheme('signal', 'dark', 'ocean', '#d6336c').customAccent).toBeNull()
  })
})

describe('any pick reaches WCAG AA where the presets do', () => {
  it.each(cases)('%s / %s / %s', (choice, mode, pick) => {
    const theme = resolveActiveTheme(choice, mode, CUSTOM_THEME_NAME, pick)
    // Every one of the 58 tokens is a concrete, paintable colour.
    assertThemeComplete(theme)
    const { colors } = theme

    // The label on a filled control, at rest, hovered and pressed.
    expect(contrastRatio(colors['fg-on-accent'], colors.accent)).toBeGreaterThanOrEqual(4.5)
    expect(contrastRatio(colors['fg-on-accent'], colors['accent-hover'])).toBeGreaterThanOrEqual(4.5)
    expect(contrastRatio(colors['fg-on-accent'], colors['accent-pressed'])).toBeGreaterThanOrEqual(4.5)

    for (const surface of textSurfaces(colors)) {
      // The accent as text, on the surface and on the surface under the accent tints.
      expect(contrastRatio(colors['accent-text'], surface)).toBeGreaterThanOrEqual(4.5)
      for (const tint of [colors['accent-soft'], colors['accent-softer'], colors['state-selected']]) {
        const tinted = compositeOver(tint, surface)
        expect(contrastRatio(colors['accent-text'], tinted)).toBeGreaterThanOrEqual(4.5)
        // The primary and secondary ink still read on a selected or tinted row.
        expect(contrastRatio(colors.fg, tinted)).toBeGreaterThanOrEqual(4.5)
        expect(contrastRatio(colors['fg-muted'], tinted)).toBeGreaterThanOrEqual(4.5)
      }
      // The focus ring is a UI component: 3:1 against what it is drawn on.
      expect(contrastRatio(colors['focus-ring'], surface)).toBeGreaterThanOrEqual(3)
    }

    // The pairs `theme.test.ts` holds every preset to.
    expect(contrastRatio(colors['fg-inverse'], colors['accent-text'])).toBeGreaterThanOrEqual(4.5)
  })
})
