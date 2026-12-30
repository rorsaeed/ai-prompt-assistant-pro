import { describe, expect, it } from 'vitest'
import { STITCH_PALETTES, stitchPaletteFor } from '@shared/stitch-palettes'
import {
  applyTheme,
  assertThemeComplete,
  resolveActiveTheme
} from '../../src/renderer/src/theme/active-theme'
import {
  COLOR_TOKEN_NAMES,
  DESIGN_THEME_IDS,
  resolveDesignTokens,
  type ColorMode
} from '../../src/renderer/src/theme/design-tokens'
import { compositeOver, contrastRatio } from '../../src/renderer/src/theme/srgb'
import { STITCH_TEXT_LEVELS } from '../../src/renderer/src/theme/stitch-tokens'

/**
 * the Stitch skin, the Flutter build's look restored over Signal's
 * structure. Its colours come from the old palettes; this proves they fill the
 * whole contract, read at WCAG AA, and that the skin wears Signal's layout.
 */

const MODES: readonly ColorMode[] = ['light', 'dark']
const COMBINATIONS = MODES.flatMap((mode) => DESIGN_THEME_IDS.map((theme) => [mode, theme] as const))

describe('the Stitch skin', () => {
  it.each(COMBINATIONS)('fills every contract token with a paintable colour (%s, %s)', (mode, theme) => {
    const active = resolveActiveTheme('stitch', mode, theme)
    expect(() => assertThemeComplete(active)).not.toThrow()
    expect(Object.keys(active.colors).sort()).toEqual([...COLOR_TOKEN_NAMES].sort())
  })

  it.each(COMBINATIONS)('reads at AA on every surface text is painted on (%s, %s)', (mode, theme) => {
    const c = resolveDesignTokens('stitch', mode, theme).colors
    const surfaces = [
      c['surface-app'],
      c.surface,
      c['surface-raised'],
      c['surface-overlay'],
      c['surface-muted'],
      c['surface-sunken']
    ]
    for (const bg of surfaces) {
      for (const token of ['fg', 'fg-muted', 'fg-subtle', 'accent-text', 'danger-text', 'success-text'] as const) {
        expect(contrastRatio(c[token], bg), `${token} on ${bg}`).toBeGreaterThanOrEqual(4.5)
      }
      expect(contrastRatio(c['fg-faint'], bg), `fg-faint on ${bg}`).toBeGreaterThanOrEqual(3)
    }
    expect(contrastRatio(c['fg-on-accent'], c.accent)).toBeGreaterThanOrEqual(4.5)
    expect(contrastRatio(c['fg-on-accent'], c['accent-hover'])).toBeGreaterThanOrEqual(4.5)
    // The selected navigation pill: the accent text on the soft tint.
    expect(contrastRatio(c['accent-text'], compositeOver(c['accent-soft'], c['surface-app']))).toBeGreaterThanOrEqual(4.5)
    expect(contrastRatio(c['fg-inverse'], c['surface-inverse'])).toBeGreaterThanOrEqual(4.5)
    expect(contrastRatio(c['accent-text-inverse'], c['surface-inverse'])).toBeGreaterThanOrEqual(4.5)
  })

  // The design audit measures text on tinted layers too: a badge on a selected row, an
  // error notice's tint, a hovered row, and the accent tint stacked with a hover or press.
  it.each(COMBINATIONS)('reads at AA on tinted and stacked layers (%s, %s)', (mode, theme) => {
    const c = resolveDesignTokens('stitch', mode, theme).colors
    const surfaces = [c['surface-app'], c.surface, c['surface-raised'], c['surface-overlay'], c['surface-muted']]
    const soft = c['accent-soft']
    const tints = [soft, c['state-hover'], c['state-active'], c['danger-soft']]
    const stacks = [soft, c['state-hover'], c['state-active']].flatMap((x) => [
      [soft, x],
      [x, soft]
    ])
    const oneLayer = surfaces.flatMap((bg) => tints.map((t) => compositeOver(t, bg)))
    const stacked = surfaces.flatMap((bg) =>
      stacks.map(([under, over]) => compositeOver(over!, compositeOver(under!, bg)))
    )
    for (const bg of [...oneLayer, ...stacked]) {
      for (const token of ['fg-muted', 'accent-text'] as const) {
        expect(contrastRatio(c[token], bg), `${token} on ${bg}`).toBeGreaterThanOrEqual(4.5)
      }
    }
    for (const bg of oneLayer) {
      for (const token of ['fg-subtle', 'danger-text', 'success-text'] as const) {
        expect(contrastRatio(c[token], bg), `${token} on ${bg}`).toBeGreaterThanOrEqual(4.5)
      }
    }
  })

  // the old palettes' text read too faintly, so each level is held away from --surface.
  it.each(COMBINATIONS)('holds every text level well above AA on --surface (%s, %s)', (mode, theme) => {
    const c = resolveDesignTokens('stitch', mode, theme).colors
    const ratio = (token: 'fg' | 'fg-muted' | 'fg-subtle' | 'fg-faint'): number =>
      contrastRatio(c[token], c.surface)
    expect(ratio('fg')).toBeGreaterThanOrEqual(STITCH_TEXT_LEVELS.fg)
    expect(ratio('fg-muted')).toBeGreaterThanOrEqual(STITCH_TEXT_LEVELS.muted)
    expect(ratio('fg-subtle')).toBeGreaterThanOrEqual(STITCH_TEXT_LEVELS.subtle)
    expect(ratio('fg-faint')).toBeGreaterThanOrEqual(STITCH_TEXT_LEVELS.faint)
    // The levels stay apart; High Contrast makes muted text the full ink.
    expect(ratio('fg')).toBeGreaterThanOrEqual(ratio('fg-muted'))
    expect(ratio('fg-muted')).toBeGreaterThan(ratio('fg-subtle'))
    expect(ratio('fg-subtle')).toBeGreaterThan(ratio('fg-faint'))
  })

  it('is built from the Flutter palettes', () => {
    const light = resolveDesignTokens('stitch', 'light', 'stitch').colors
    const dark = resolveDesignTokens('stitch', 'dark', 'stitch').colors
    expect(STITCH_PALETTES.stitch.primary).toBe('#7c3aed')
    expect(light.accent).toBe('#7c3aed')
    expect(light.surface).toBe('#fafafc')
    expect(light['surface-app']).toBe('#f8f6fc')
    expect(light.fg).toBe('#1c1b1f')
    expect(dark['surface-app']).toBe('#1c1b2e')
    expect(dark.accent).toBe('#a78bfa')
    // The Mica gradient's stops, which the app backdrop paints.
    expect(light['glow-start']).toBe('#f8f6fc')
    expect(light['glow-end']).toBe('#f0eef5')
  })

  it('gives each theme id its own old palette, and signature the old default', () => {
    expect(stitchPaletteFor('signature')).toBe(STITCH_PALETTES.stitch)
    expect(stitchPaletteFor('nope')).toBe(STITCH_PALETTES.stitch)
    for (const id of DESIGN_THEME_IDS.filter((t) => t !== 'signature')) {
      expect(stitchPaletteFor(id).id).toBe(id)
    }
    const ocean = resolveDesignTokens('stitch', 'light', 'ocean').colors
    expect(ocean.accent).toBe('#2563eb')
    expect(resolveDesignTokens('stitch', 'dark', 'amoled').colors['surface-app']).toBe('#000000')
  })

  it('differs from Signal in colour, and paints the Mica backdrop', () => {
    const stitch = resolveDesignTokens('stitch', 'light', 'signature')
    const signal = resolveDesignTokens('signal', 'light', 'signature')
    expect(stitch.colors.accent).not.toBe(signal.colors.accent)
    expect(stitch.composites['app-backdrop']).toBe('linear-gradient(to bottom right, #f8f6fc, #f0eef5)')
  })

  it('strengthens the text levels and the lines for High Contrast', () => {
    const c = resolveDesignTokens('stitch', 'light', 'high_contrast_light').colors
    expect(c['fg-muted']).toBe(c.fg)
    expect(c.line).toBe('rgba(0, 0, 0, 0.34)')
  })

  it("wears Signal's structure: data-design is signal, data-skin is stitch", () => {
    const active = resolveActiveTheme('stitch', 'dark', 'ocean')
    expect(active.design).toBe('signal')
    expect(active.choice).toBe('stitch')
    expect(active.skin).toBe('stitch')

    // The unit project runs in node: a stand-in for <html> with what applyTheme touches.
    const dataset: Record<string, string | undefined> = {}
    const root = {
      dataset,
      style: { setProperty: (): void => undefined, colorScheme: '' }
    } as unknown as HTMLElement
    applyTheme(root, active)
    expect(root.dataset['design']).toBe('signal')
    expect(root.dataset['skin']).toBe('stitch')

    applyTheme(root, resolveActiveTheme('workbench', 'dark', 'ocean'))
    expect(root.dataset['design']).toBe('workbench')
    expect(root.dataset['skin']).toBeUndefined()
  })
})
