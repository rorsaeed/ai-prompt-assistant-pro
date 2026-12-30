import type { DesignSkin, DesignStyle } from '@shared/config'
import type { ColorMode, ColorTokenName, CompositeTokens } from './design-tokens'

/**
 * The colour data of the two visual identities, read by the resolver
 * in `design-tokens.ts`.
 *
 * Every value marked painted is the sRGB Chromium paints for the prototype's
 * own token, copied from the captures in `tests/fixtures/design-tokens/`.
 * `design-tokens.test.ts` proves each one against those files. A value marked derived is a role the
 * prototype never drew.
 *
 * A value marked raised is deliberately not the prototype's: the four text levels, and the two syntax tokens that follow
 * `--fg-subtle`, were moved away from the surface so they read more easily, to
 * about 12:1, 8:1 and 4.6:1 on `--surface` for muted, subtle and faint text.
 * The fidelity test accepts such a value only where it out-contrasts the
 * painted one, and the readability-floor test beside it holds the new levels.
 */

type Tokens<K extends ColorTokenName> = { readonly [P in K]: string }
type PerMode<T> = { readonly [M in ColorMode]: T }

type AccentFamilyTokenName =
  | 'accent'
  | 'accent-hover'
  | 'accent-pressed'
  | 'accent-text'
  | 'accent-soft'
  | 'accent-softer'
  | 'accent-line'
  | 'accent-glow'
  | 'accent-text-inverse'
  | 'focus-ring'
  | 'fg-on-accent'
type MagicTokenName = 'magic-start' | 'magic-end' | 'magic-text' | 'magic-soft'
type GlowTokenName = 'glow-start' | 'glow-end'

/** The tokens that belong to the design and the mode, not to the theme. */
export type NeutralTokenName = Exclude<
  ColorTokenName,
  AccentFamilyTokenName | MagicTokenName | GlowTokenName | 'state-selected'
>

/** Signal's selection is neutral; Workbench's follows the accent. */
export type SignalNeutralTokens = Tokens<NeutralTokenName | 'state-selected'>
/** Workbench's magic pair and window glow are fixed per mode, whatever the accent. */
export type WorkbenchNeutralTokens = Tokens<NeutralTokenName | MagicTokenName | GlowTokenName>
/** What the `amoled` surface mode replaces (dark mode only). */
export type AmoledSurfaceTokens = Tokens<
  | 'surface-app'
  | 'surface'
  | 'surface-raised'
  | 'surface-overlay'
  | 'surface-sunken'
  | 'surface-muted'
  | 'surface-inset'
  | 'surface-glass'
  | 'surface-glass-strong'
>
/** What Signal's high-contrast switch replaces. */
export type SignalContrastTokens = Tokens<
  'fg-muted' | 'fg-subtle' | 'fg-faint' | 'line' | 'line-strong' | 'syntax-comment' | 'syntax-punct'
>

export type SignalAccentId =
  | 'volt'
  | 'iris'
  | 'ocean'
  | 'forest'
  | 'sunset'
  | 'rose'
  | 'slate'
  | 'cobalt'
  | 'windows'
/** The members of a Signal accent family the prototype paints. */
export type SignalPaintedAccent = Tokens<
  | 'accent'
  | 'accent-hover'
  | 'accent-text'
  | 'accent-soft'
  | 'accent-line'
  | 'accent-glow'
  | 'fg-on-accent'
>

/** Workbench's four own accents. */
export type WorkbenchOwnAccentId = 'cobalt' | 'jade' | 'ember' | 'rose'
/** The five families drawn in Workbench's manner for the other theme ids (themes.md §4.2). */
export type WorkbenchDerivedAccentId = 'violet' | 'ocean' | 'slate' | 'navy' | 'windows'
export type WorkbenchAccentId = WorkbenchOwnAccentId | WorkbenchDerivedAccentId
/** The members of a Workbench accent family the prototype paints. */
export type WorkbenchPaintedAccent = Tokens<
  | 'accent'
  | 'accent-hover'
  | 'accent-pressed'
  | 'accent-text'
  | 'accent-soft'
  | 'accent-softer'
  | 'focus-ring'
  | 'fg-on-accent'
>
/** A derived family's opaque members; its tints follow from `accent`. */
export type WorkbenchDerivedAccent = Tokens<
  'accent' | 'accent-hover' | 'accent-pressed' | 'accent-text' | 'focus-ring' | 'fg-on-accent'
>

// ── Signal ──────────────────────────────────────────────────────────────────

/** Painted: variants `dark/volt` (Graphite) and `light/volt` (Paper). */
export const SIGNAL_NEUTRALS: PerMode<SignalNeutralTokens> = {
  dark: {
    'surface-app': '#0b0c10',
    surface: '#131519',
    'surface-raised': '#1a1c21',
    'surface-overlay': '#1f2127',
    'surface-sunken': '#0e1013',
    'surface-muted': '#0e1013',
    'surface-inset': '#08090d',
    'surface-glass': 'rgba(26, 28, 33, 0.78)',
    'surface-glass-strong': 'rgba(31, 33, 39, 0.9)',
    'surface-inverse': '#f2f3f5',
    fg: '#f9f9fa', // raised (painted #f2f3f5)
    'fg-muted': '#d1d2d6', // raised (painted #b5b7bd)
    'fg-subtle': '#a9acb0', // raised (painted #8e9197)
    'fg-faint': '#7d8085', // raised (painted #606369)
    'fg-inverse': '#0f1216',
    'fg-on-danger': '#290b0b', // derived: Signal dark-ink rule, oklch(0.2 0.05 22)
    line: 'rgba(255, 255, 255, 0.075)',
    'line-strong': 'rgba(255, 255, 255, 0.14)',
    'state-hover': 'rgba(255, 255, 255, 0.055)',
    'state-active': 'rgba(255, 255, 255, 0.095)',
    'state-selected': 'rgba(255, 255, 255, 0.085)',
    danger: '#ff696d',
    'danger-text': '#ff8d8b',
    'danger-soft': 'rgba(255, 105, 109, 0.14)',
    'danger-line': 'rgba(255, 105, 109, 0.4)',
    'warning-text': '#f8c153',
    'warning-soft': 'rgba(248, 193, 83, 0.13)',
    'warning-line': 'rgba(248, 193, 83, 0.36)',
    'success-text': '#68e099',
    'success-soft': 'rgba(104, 224, 153, 0.13)',
    'info-text': '#78c7fd',
    'info-soft': 'rgba(120, 199, 253, 0.14)',
    'syntax-key': '#86cdff',
    'syntax-string': '#a3e196',
    'syntax-number': '#ffbb65',
    'syntax-keyword': '#e3a2f2',
    'syntax-function': '#86cdff',
    'syntax-comment': '#a9acb0', // raised: With --fg-subtle
    'syntax-punct': '#a9acb0', // raised: With --fg-subtle
    scrim: 'rgba(2, 3, 6, 0.62)',
    'shadow-umbra': '#000000' // derived: the ink of Signal’s shadows
  },
  light: {
    'surface-app': '#eeede8',
    surface: '#fcfbf9',
    'surface-raised': '#ffffff',
    'surface-overlay': '#ffffff',
    'surface-sunken': '#f5f3f0',
    'surface-muted': '#f5f3f0',
    'surface-inset': '#f3f1ed',
    'surface-glass': 'rgba(255, 255, 255, 0.8)',
    'surface-glass-strong': 'rgba(255, 255, 255, 0.92)',
    'surface-inverse': '#14171d',
    fg: '#0a0c0f', // raised (painted #14171d)
    'fg-muted': '#313439', // raised (painted #44484e)
    'fg-subtle': '#4b4e54', // raised (painted #60636a)
    'fg-faint': '#6f7278', // raised (painted #8f9299)
    'fg-inverse': '#fbfaf8',
    'fg-on-danger': '#290b0b', // derived: Signal dark-ink rule, oklch(0.2 0.05 22)
    line: 'rgba(18, 22, 31, 0.1)',
    'line-strong': 'rgba(18, 22, 31, 0.17)',
    'state-hover': 'rgba(18, 22, 31, 0.05)',
    'state-active': 'rgba(18, 22, 31, 0.09)',
    'state-selected': 'rgba(18, 22, 31, 0.075)',
    danger: '#f4514f',
    'danger-text': '#b31221',
    'danger-soft': 'rgba(244, 81, 79, 0.1)',
    'danger-line': 'rgba(204, 39, 46, 0.4)',
    'warning-text': '#845000',
    'warning-soft': 'rgba(240, 187, 59, 0.22)',
    'warning-line': 'rgba(173, 115, 0, 0.45)',
    'success-text': '#006533',
    'success-soft': 'rgba(66, 203, 128, 0.18)',
    'info-text': '#00569f',
    'info-soft': 'rgba(88, 165, 228, 0.16)',
    'syntax-key': '#00569f',
    'syntax-string': '#006129',
    'syntax-number': '#9d4700',
    'syntax-keyword': '#823094',
    'syntax-function': '#00569f',
    'syntax-comment': '#4b4e54', // raised: With --fg-subtle
    'syntax-punct': '#4b4e54', // raised: With --fg-subtle
    scrim: 'rgba(29, 34, 43, 0.36)',
    'shadow-umbra': '#0f1624' // derived: the ink of Signal’s shadows
  }
}

/** Painted: variant `dark/volt+amoled`. */
export const SIGNAL_AMOLED_SURFACES: AmoledSurfaceTokens = {
  'surface-app': '#000000',
  surface: '#040404',
  'surface-raised': '#0c0c0d',
  'surface-overlay': '#121315',
  'surface-sunken': '#010101',
  'surface-muted': '#010101',
  'surface-inset': '#010101',
  'surface-glass': 'rgba(8, 9, 10, 0.8)',
  'surface-glass-strong': 'rgba(15, 15, 17, 0.92)'
}

/**
 * Painted: the prototype mixes in OKLCH against `--bg-surface`, so the values
 * depend on the surfaces underneath. `light` is variant `light/volt+contrast`,
 * `dark` is `dark/volt+contrast`, and `dark-amoled` (what
 * `high_contrast_light` uses in dark mode) is the `shoot.cjs tokens` capture.
 */
export const SIGNAL_HIGH_CONTRAST: {
  readonly light: SignalContrastTokens
  readonly dark: SignalContrastTokens
  readonly 'dark-amoled': SignalContrastTokens
} = {
  light: {
    'fg-muted': '#0a0c0f', // raised: The raised --fg
    'fg-subtle': '#2d3236',
    'fg-faint': '#5f6666',
    line: 'rgba(20, 23, 29, 0.34)',
    'line-strong': 'rgba(20, 23, 29, 0.6)',
    'syntax-comment': '#2d3236',
    'syntax-punct': '#2d3236'
  },
  dark: {
    'fg-muted': '#f9f9fa', // raised: The raised --fg
    'fg-subtle': '#cfd0d3',
    'fg-faint': '#949699',
    line: 'rgba(242, 243, 245, 0.34)',
    'line-strong': 'rgba(242, 243, 245, 0.6)',
    'syntax-comment': '#cfd0d3',
    'syntax-punct': '#cfd0d3'
  },
  'dark-amoled': {
    'fg-muted': '#f9f9fa', // raised: The raised --fg
    'fg-subtle': '#ccccce',
    'fg-faint': '#8c8c8d',
    line: 'rgba(242, 243, 245, 0.34)',
    'line-strong': 'rgba(242, 243, 245, 0.6)',
    'syntax-comment': '#ccccce',
    'syntax-punct': '#ccccce'
  }
}

/** Painted: variants `<mode>/<preset>` for Signal's nine accent presets. */
export const SIGNAL_ACCENTS: Readonly<Record<SignalAccentId, PerMode<SignalPaintedAccent>>> = {
  volt: {
    dark: {
      accent: '#b2f340',
      'accent-hover': '#bfff52',
      'accent-text': '#b9f55a',
      'accent-soft': 'rgba(178, 243, 64, 0.13)',
      'accent-line': 'rgba(178, 243, 64, 0.38)',
      'accent-glow': 'rgba(178, 243, 64, 0.22)',
      'fg-on-accent': '#0d1b00'
    },
    light: {
      accent: '#aced37',
      'accent-hover': '#a1e123',
      'accent-text': '#3f6600',
      'accent-soft': 'rgba(172, 237, 55, 0.3)',
      'accent-line': 'rgba(84, 130, 0, 0.55)',
      'accent-glow': 'rgba(172, 237, 55, 0.4)',
      'fg-on-accent': '#0f1d00'
    }
  },
  iris: {
    dark: {
      accent: '#baa4ff',
      'accent-hover': '#c7b1ff',
      'accent-text': '#bda9ff',
      'accent-soft': 'rgba(186, 164, 255, 0.13)',
      'accent-line': 'rgba(186, 164, 255, 0.38)',
      'accent-glow': 'rgba(186, 164, 255, 0.22)',
      'fg-on-accent': '#171229'
    },
    light: {
      accent: '#ae97ff',
      'accent-hover': '#a38cf5',
      'accent-text': '#5a4b8f',
      'accent-soft': 'rgba(174, 151, 255, 0.3)',
      'accent-line': 'rgba(116, 99, 177, 0.55)',
      'accent-glow': 'rgba(174, 151, 255, 0.4)',
      'fg-on-accent': '#19132c'
    }
  },
  ocean: {
    dark: {
      accent: '#70c6ff',
      'accent-hover': '#7dd3ff',
      'accent-text': '#7bc9ff',
      'accent-soft': 'rgba(112, 198, 255, 0.13)',
      'accent-line': 'rgba(112, 198, 255, 0.38)',
      'accent-glow': 'rgba(112, 198, 255, 0.22)',
      'fg-on-accent': '#051826'
    },
    light: {
      accent: '#63b9fe',
      'accent-hover': '#58aef2',
      'accent-text': '#225c89',
      'accent-soft': 'rgba(99, 185, 254, 0.3)',
      'accent-line': 'rgba(53, 119, 170, 0.55)',
      'accent-glow': 'rgba(99, 185, 254, 0.4)',
      'fg-on-accent': '#061a2a'
    }
  },
  forest: {
    dark: {
      accent: '#61e8a8',
      'accent-hover': '#70f6b5',
      'accent-text': '#71e9ae',
      'accent-soft': 'rgba(97, 232, 168, 0.13)',
      'accent-line': 'rgba(97, 232, 168, 0.38)',
      'accent-glow': 'rgba(97, 232, 168, 0.22)',
      'fg-on-accent': '#001c0f'
    },
    light: {
      accent: '#52db9c',
      'accent-hover': '#43cf91',
      'accent-text': '#006a42',
      'accent-soft': 'rgba(82, 219, 156, 0.3)',
      'accent-line': 'rgba(17, 134, 89, 0.55)',
      'accent-glow': 'rgba(82, 219, 156, 0.4)',
      'fg-on-accent': '#001f10'
    }
  },
  sunset: {
    dark: {
      accent: '#ffa738',
      'accent-hover': '#ffb548',
      'accent-text': '#ffae4e',
      'accent-soft': 'rgba(255, 167, 56, 0.13)',
      'accent-line': 'rgba(255, 167, 56, 0.38)',
      'accent-glow': 'rgba(255, 167, 56, 0.22)',
      'fg-on-accent': '#260f00'
    },
    light: {
      accent: '#ff9e2a',
      'accent-hover': '#fa9313',
      'accent-text': '#864400',
      'accent-soft': 'rgba(255, 158, 42, 0.3)',
      'accent-line': 'rgba(168, 91, 0, 0.55)',
      'accent-glow': 'rgba(255, 158, 42, 0.4)',
      'fg-on-accent': '#291100'
    }
  },
  rose: {
    dark: {
      accent: '#ff889c',
      'accent-hover': '#ff95a8',
      'accent-text': '#ff90a1',
      'accent-soft': 'rgba(255, 136, 156, 0.13)',
      'accent-line': 'rgba(255, 136, 156, 0.38)',
      'accent-glow': 'rgba(255, 136, 156, 0.22)',
      'fg-on-accent': '#280b10'
    },
    light: {
      accent: '#ff7e93',
      'accent-hover': '#f57388',
      'accent-text': '#8c3847',
      'accent-soft': 'rgba(255, 126, 147, 0.3)',
      'accent-line': 'rgba(175, 77, 93, 0.55)',
      'accent-glow': 'rgba(255, 126, 147, 0.4)',
      'fg-on-accent': '#2b0d12'
    }
  },
  slate: {
    dark: {
      accent: '#cdd9e8',
      'accent-hover': '#dae6f6',
      'accent-text': '#d1dcea',
      'accent-soft': 'rgba(205, 217, 232, 0.13)',
      'accent-line': 'rgba(205, 217, 232, 0.38)',
      'accent-glow': 'rgba(205, 217, 232, 0.22)',
      'fg-on-accent': '#141619'
    },
    light: {
      accent: '#b3bfce',
      'accent-hover': '#a8b4c3',
      'accent-text': '#515962',
      'accent-soft': 'rgba(179, 191, 206, 0.3)',
      'accent-line': 'rgba(106, 114, 125, 0.55)',
      'accent-glow': 'rgba(179, 191, 206, 0.4)',
      'fg-on-accent': '#16191c'
    }
  },
  cobalt: {
    dark: {
      accent: '#7cadff',
      'accent-hover': '#88baff',
      'accent-text': '#84b2ff',
      'accent-soft': 'rgba(124, 173, 255, 0.13)',
      'accent-line': 'rgba(124, 173, 255, 0.38)',
      'accent-glow': 'rgba(124, 173, 255, 0.22)',
      'fg-on-accent': '#0b152c'
    },
    light: {
      accent: '#73a4ff',
      'accent-hover': '#6999ff',
      'accent-text': '#365598',
      'accent-soft': 'rgba(115, 164, 255, 0.3)',
      'accent-line': 'rgba(74, 110, 188, 0.55)',
      'accent-glow': 'rgba(115, 164, 255, 0.4)',
      'fg-on-accent': '#0c1730'
    }
  },
  windows: {
    dark: {
      accent: '#40c8ff',
      'accent-hover': '#51d5ff',
      'accent-text': '#55cbff',
      'accent-soft': 'rgba(64, 200, 255, 0.13)',
      'accent-line': 'rgba(64, 200, 255, 0.38)',
      'accent-glow': 'rgba(64, 200, 255, 0.22)',
      'fg-on-accent': '#001927'
    },
    light: {
      accent: '#2dbbff',
      'accent-hover': '#16aff3',
      'accent-text': '#00608c',
      'accent-soft': 'rgba(45, 187, 255, 0.3)',
      'accent-line': 'rgba(0, 123, 174, 0.55)',
      'accent-glow': 'rgba(45, 187, 255, 0.4)',
      'fg-on-accent': '#001b2b'
    }
  }
}

// ── Workbench ───────────────────────────────────────────────────────────────

/** Painted: variants `dark/cobalt` (Graphite) and `light/cobalt` (Paper), plus the derived roles marked. */
export const WORKBENCH_NEUTRALS: PerMode<WorkbenchNeutralTokens> = {
  dark: {
    'surface-app': '#0c0d10',
    surface: '#191b20',
    'surface-raised': '#14161a',
    'surface-overlay': '#14161a',
    'surface-sunken': '#191b20',
    'surface-muted': '#21242a',
    'surface-inset': '#0f1114',
    'surface-glass': 'rgba(22, 24, 29, 0.72)',
    'surface-glass-strong': 'rgba(22, 24, 29, 0.72)',
    'surface-inverse': '#ecedf0',
    fg: '#f6f6f8', // raised (painted #ecedf0)
    'fg-muted': '#d5d8dd', // raised (painted #aab0ba)
    'fg-subtle': '#adb1b9', // raised (painted #8d939e)
    'fg-faint': '#82858b', // raised (was --text-3 at 55% over --surface-2, #595d65)
    'fg-inverse': '#0c0d10',
    'fg-on-danger': '#290b0b', // derived where white fails AA (dark); the prototype’s white in light
    line: 'rgba(255, 255, 255, 0.08)',
    'line-strong': 'rgba(255, 255, 255, 0.15)',
    'state-hover': 'rgba(255, 255, 255, 0.055)',
    'state-active': 'rgba(255, 255, 255, 0.094)',
    'magic-start': '#a78bfa',
    'magic-end': '#fb7199',
    'magic-text': '#c8b6fe',
    'magic-soft': 'rgba(167, 139, 250, 0.13)',
    danger: '#ff8080',
    'danger-text': '#ff8080',
    'danger-soft': 'rgba(255, 128, 128, 0.12)',
    'danger-line': 'rgba(255, 128, 128, 0.55)', // derived: --danger at 0.55
    'warning-text': '#fbbf24',
    'warning-soft': 'rgba(251, 191, 36, 0.12)',
    'warning-line': 'rgba(251, 191, 36, 0.45)', // derived: --warning at 0.45
    'success-text': '#4ade80',
    'success-soft': 'rgba(74, 222, 128, 0.12)',
    'info-text': '#78c7fd', // derived: an azure apart from every accent hue
    'info-soft': 'rgba(120, 199, 253, 0.12)', // derived: --info-text at the --success-soft alpha
    'syntax-key': '#a9b3ff',
    'syntax-string': '#7ee2a8',
    'syntax-number': '#ffb86b',
    'syntax-keyword': '#d19bff',
    'syntax-function': '#a9b3ff',
    'syntax-comment': '#adb1b9', // raised: With --fg-subtle (painted #7f8691)
    'syntax-punct': '#adb1b9', // raised: With --fg-subtle
    scrim: 'rgba(0, 0, 0, 0.5)',
    'glow-start': 'rgba(132, 146, 255, 0.086)', // painted: first stop of --app-glow
    'glow-end': 'rgba(251, 113, 153, 0.05)', // painted: second stop of --app-glow
    'shadow-umbra': '#000000' // derived: Workbench’s shadow ink
  },
  light: {
    'surface-app': '#f4f4f1',
    surface: '#fafaf8',
    'surface-raised': '#ffffff',
    'surface-overlay': '#ffffff',
    'surface-sunken': '#fafaf8',
    'surface-muted': '#f1f1ed',
    'surface-inset': '#f3f3ef',
    'surface-glass': 'rgba(255, 255, 255, 0.74)',
    'surface-glass-strong': 'rgba(255, 255, 255, 0.74)',
    'surface-inverse': '#16171b',
    fg: '#0b0c0e', // raised (painted #16171b)
    'fg-muted': '#31333a', // raised (painted #484c55)
    'fg-subtle': '#4a4d54', // raised (painted #62666f)
    'fg-faint': '#707275', // raised (was --text-3 at 55% over --surface-2, #a6a9ad)
    'fg-inverse': '#f4f4f1',
    'fg-on-danger': '#ffffff', // derived where white fails AA (dark); the prototype’s white in light
    line: 'rgba(23, 24, 28, 0.1)',
    'line-strong': 'rgba(23, 24, 28, 0.18)',
    'state-hover': 'rgba(23, 24, 28, 0.05)',
    'state-active': 'rgba(23, 24, 28, 0.09)',
    'magic-start': '#7c3aed',
    'magic-end': '#db2763',
    'magic-text': '#6a2bd0',
    'magic-soft': 'rgba(124, 58, 237, 0.09)',
    danger: '#bf2636',
    'danger-text': '#bf2636',
    'danger-soft': 'rgba(191, 38, 54, 0.09)',
    'danger-line': 'rgba(191, 38, 54, 0.55)', // derived: --danger at 0.55
    'warning-text': '#8f5300',
    'warning-soft': 'rgba(196, 120, 0, 0.12)',
    'warning-line': 'rgba(143, 83, 0, 0.45)', // derived: --warning at 0.45
    'success-text': '#12744a',
    'success-soft': 'rgba(18, 116, 74, 0.1)',
    'info-text': '#0365a0', // derived: an azure apart from every accent hue
    'info-soft': 'rgba(3, 101, 160, 0.1)', // derived: --info-text at the --success-soft alpha
    'syntax-key': '#2f40cc',
    'syntax-string': '#0f7a4f',
    'syntax-number': '#a3510a',
    'syntax-keyword': '#8a2bb8',
    'syntax-function': '#2f40cc',
    'syntax-comment': '#4a4d54', // raised: With --fg-subtle (painted #6b6f78)
    'syntax-punct': '#4a4d54', // raised: With --fg-subtle
    scrim: 'rgba(20, 20, 26, 0.28)',
    'glow-start': 'rgba(52, 70, 214, 0.07)', // painted: first stop of --app-glow
    'glow-end': 'rgba(219, 39, 99, 0.043)', // painted: second stop of --app-glow
    'shadow-umbra': '#101114' // derived: Workbench’s shadow ink
  }
}

/**
 * Derived (themes.md §3.1): Workbench has no AMOLED mode. Signal's black ladder
 * in Workbench's surface order, where the raised card sits darker than the page.
 */
export const WORKBENCH_AMOLED_SURFACES: AmoledSurfaceTokens = {
  'surface-app': '#000000',
  surface: '#050506',
  'surface-raised': '#0b0c0e',
  'surface-overlay': '#0b0c0e',
  'surface-sunken': '#050506',
  'surface-muted': '#16171b',
  'surface-inset': '#000000',
  'surface-glass': 'rgba(11, 12, 14, 0.8)',
  'surface-glass-strong': 'rgba(11, 12, 14, 0.8)'
}

/** Painted: variants `<mode>/<accent>` for Workbench's four own accents. */
export const WORKBENCH_OWN_ACCENTS: Readonly<
  Record<WorkbenchOwnAccentId, PerMode<WorkbenchPaintedAccent>>
> = {
  cobalt: {
    dark: {
      accent: '#8492ff',
      'accent-hover': '#9aa6ff',
      'accent-pressed': '#7080f5',
      'accent-text': '#a9b3ff',
      'accent-soft': 'rgba(132, 146, 255, 0.16)',
      'accent-softer': 'rgba(132, 146, 255, 0.08)',
      'focus-ring': '#a9b3ff',
      'fg-on-accent': '#0a0c1c'
    },
    light: {
      accent: '#3446d6',
      'accent-hover': '#2b3bc0',
      'accent-pressed': '#2433a6',
      'accent-text': '#2f40cc',
      'accent-soft': 'rgba(52, 70, 214, 0.1)',
      'accent-softer': 'rgba(52, 70, 214, 0.055)',
      'focus-ring': '#3446d6',
      'fg-on-accent': '#ffffff'
    }
  },
  jade: {
    dark: {
      accent: '#3fd5b4',
      'accent-hover': '#63e0c4',
      'accent-pressed': '#2fc0a1',
      'accent-text': '#6be3c8',
      'accent-soft': 'rgba(63, 213, 180, 0.15)',
      'accent-softer': 'rgba(63, 213, 180, 0.07)',
      'focus-ring': '#6be3c8',
      'fg-on-accent': '#04201a'
    },
    light: {
      accent: '#0b7566',
      'accent-hover': '#09685a',
      'accent-pressed': '#075a4e',
      'accent-text': '#0a6c5e',
      'accent-soft': 'rgba(11, 117, 102, 0.11)',
      'accent-softer': 'rgba(11, 117, 102, 0.06)',
      'focus-ring': '#0b7566',
      'fg-on-accent': '#ffffff'
    }
  },
  ember: {
    dark: {
      accent: '#ff9a5c',
      'accent-hover': '#ffad79',
      'accent-pressed': '#f5873f',
      'accent-text': '#ffb183',
      'accent-soft': 'rgba(255, 154, 92, 0.15)',
      'accent-softer': 'rgba(255, 154, 92, 0.07)',
      'focus-ring': '#ffb183',
      'fg-on-accent': '#2a1103'
    },
    light: {
      accent: '#b83c0b',
      'accent-hover': '#a13409',
      'accent-pressed': '#8c2d07',
      'accent-text': '#ab380a',
      'accent-soft': 'rgba(184, 60, 11, 0.1)',
      'accent-softer': 'rgba(184, 60, 11, 0.055)',
      'focus-ring': '#b83c0b',
      'fg-on-accent': '#ffffff'
    }
  },
  rose: {
    dark: {
      accent: '#ff7eb3',
      'accent-hover': '#ff98c3',
      'accent-pressed': '#f569a5',
      'accent-text': '#ff9cc5',
      'accent-soft': 'rgba(255, 126, 179, 0.15)',
      'accent-softer': 'rgba(255, 126, 179, 0.07)',
      'focus-ring': '#ff9cc5',
      'fg-on-accent': '#2b0616'
    },
    light: {
      accent: '#b3195a',
      'accent-hover': '#9c154e',
      'accent-pressed': '#851243',
      'accent-text': '#a8175a',
      'accent-soft': 'rgba(179, 25, 90, 0.1)',
      'accent-softer': 'rgba(179, 25, 90, 0.055)',
      'focus-ring': '#b3195a',
      'fg-on-accent': '#ffffff'
    }
  }
}

/**
 * Derived (themes.md §4.2): OKLCH fills at Workbench's lightness and chroma,
 * with hover, pressed and text members by its measured offsets. Light mode
 * puts white on the fill and rings focus in the accent; dark mode puts a
 * near-black of the same hue on the fill and rings focus in the accent text.
 */
export const WORKBENCH_DERIVED_ACCENTS: Readonly<
  Record<WorkbenchDerivedAccentId, PerMode<WorkbenchDerivedAccent>>
> = {
  violet: {
    dark: derived('#b09dfb', '#bdaffd', '#a18dee', '#c2b5fd', '#171229', 'dark'),
    light: derived('#6e2edc', '#6126c3', '#531faa', '#672ace', '#ffffff', 'light')
  },
  ocean: {
    dark: derived('#4eb8fb', '#75c6fd', '#32a8ee', '#81cafd', '#001828', 'dark'),
    light: derived('#106a9b', '#0a5d88', '#075076', '#0e6290', '#ffffff', 'light')
  },
  slate: {
    dark: derived('#abb9cb', '#bbc7d6', '#9ba9bc', '#c1ccd9', '#12161b', 'dark'),
    light: derived('#505f71', '#455263', '#3b4655', '#4a5869', '#ffffff', 'light')
  },
  navy: {
    dark: derived('#6ea1e2', '#86afe5', '#5d91d4', '#8eb4e5', '#07162a', 'dark'),
    light: derived('#0231c9', '#0026b0', '#001d96', '#012cba', '#ffffff', 'light')
  },
  windows: {
    dark: derived('#60ccfc', '#87d8ff', '#46bcee', '#94dcff', '#001925', 'dark'),
    light: derived('#0e61bd', '#0954a7', '#064891', '#0c5ab0', '#ffffff', 'light')
  }
}

function derived(
  accent: string,
  hover: string,
  pressed: string,
  text: string,
  onAccent: string,
  mode: ColorMode
): WorkbenchDerivedAccent {
  return {
    accent,
    'accent-hover': hover,
    'accent-pressed': pressed,
    'accent-text': text,
    'fg-on-accent': onAccent,
    'focus-ring': mode === 'light' ? accent : text
  }
}

// ── Composites (tokens.md §3.6) ─────────────────────────────────────────────

/**
 * Written in the form Chromium reports a computed `box-shadow` (colour first,
 * every length and the spread spelled out), so the test compares them with the
 * painted captures. Colours are `var` references to colour tokens or fixed
 * shadow ink; Signal's OKLCH inks are given as the sRGB the browser paints.
 */
const MAGIC_GRADIENT = 'linear-gradient(135deg, var(--magic-start), var(--magic-end))'
const SIGNAL_BACKDROP =
  'radial-gradient(900px 420px at 0% 0%, var(--glow-start), transparent 70%), ' +
  'radial-gradient(700px 380px at 100% 100%, var(--glow-end), transparent 70%), var(--surface-app)'
const WORKBENCH_BACKDROP =
  'radial-gradient(1100px 520px at 20% -10%, var(--glow-start), transparent 60%), ' +
  'radial-gradient(900px 480px at 100% 0%, var(--glow-end), transparent 60%), var(--surface-app)'
/** Signal's page card uses one literal in both modes. */
const SIGNAL_CARD =
  'var(--line) 0px 0px 0px 1px, rgba(255, 255, 255, 0.03) 0px 1px 0px 0px inset, ' +
  'rgba(0, 0, 0, 0.5) 0px 8px 28px -18px'
const SIGNAL_FOCUS_HALO = 'var(--accent-line) 0px 0px 0px 1px inset, var(--accent-soft) 0px 0px 0px 3px'

export const COMPOSITE_TEMPLATES: Readonly<Record<DesignStyle, PerMode<CompositeTokens>>> = {
  signal: {
    dark: {
      'shadow-1': 'rgba(255, 255, 255, 0.04) 0px 1px 0px 0px inset, rgba(0, 0, 0, 0.3) 0px 1px 2px 0px',
      'shadow-2':
        'var(--line-strong) 0px 0px 0px 1px, rgba(0, 0, 0, 0.55) 0px 12px 32px -8px, ' +
        'rgba(0, 0, 0, 0.4) 0px 4px 10px -4px',
      'shadow-3':
        'var(--line-strong) 0px 0px 0px 1px, rgba(0, 0, 0, 0.7) 0px 32px 80px -16px, ' +
        'rgba(0, 0, 0, 0.5) 0px 12px 28px -12px',
      'shadow-dock':
        'var(--line-strong) 0px 0px 0px 1px, rgba(255, 255, 255, 0.05) 0px 1px 0px 0px inset, ' +
        'rgba(0, 0, 0, 0.65) 0px 18px 48px -18px, rgba(0, 0, 0, 0.4) 0px 6px 16px -8px',
      'shadow-card': SIGNAL_CARD,
      'focus-halo': SIGNAL_FOCUS_HALO,
      'magic-gradient': MAGIC_GRADIENT,
      'app-backdrop': SIGNAL_BACKDROP
    },
    light: {
      'shadow-1': 'rgba(18, 22, 31, 0.06) 0px 1px 2px 0px',
      'shadow-2':
        'var(--line) 0px 0px 0px 1px, rgba(15, 22, 36, 0.2) 0px 14px 36px -10px, ' +
        'rgba(15, 22, 36, 0.1) 0px 4px 10px -4px',
      'shadow-3':
        'var(--line) 0px 0px 0px 1px, rgba(15, 22, 36, 0.32) 0px 36px 90px -20px, ' +
        'rgba(15, 22, 36, 0.16) 0px 12px 28px -12px',
      'shadow-dock':
        'var(--line-strong) 0px 0px 0px 1px, rgba(15, 22, 36, 0.24) 0px 20px 48px -20px, ' +
        'rgba(15, 22, 36, 0.1) 0px 6px 14px -8px',
      'shadow-card': SIGNAL_CARD,
      'focus-halo': SIGNAL_FOCUS_HALO,
      'magic-gradient': MAGIC_GRADIENT,
      'app-backdrop': SIGNAL_BACKDROP
    }
  },
  workbench: {
    dark: {
    'shadow-1': 'rgba(0, 0, 0, 0.4) 0px 1px 2px 0px',
    'shadow-2': 'rgba(0, 0, 0, 0.55) 0px 8px 20px -6px, rgba(0, 0, 0, 0.3) 0px 2px 4px 0px',
    'shadow-3': 'rgba(0, 0, 0, 0.7) 0px 28px 64px -12px, rgba(0, 0, 0, 0.35) 0px 8px 20px 0px',
    // --shadow-2 under the 1px --line-strong ring that frames the unified composer card
    //; a page card has a 1px border and --shadow-1.
    'shadow-dock':
      'var(--line-strong) 0px 0px 0px 1px, rgba(0, 0, 0, 0.55) 0px 8px 20px -6px, rgba(0, 0, 0, 0.3) 0px 2px 4px 0px',
    'shadow-card': 'rgba(0, 0, 0, 0.4) 0px 1px 2px 0px',
    // Workbench's --ring.
    'focus-halo': 'var(--accent-soft) 0px 0px 0px 3px',
    'magic-gradient': MAGIC_GRADIENT,
    'app-backdrop': WORKBENCH_BACKDROP
  },
    light: {
    'shadow-1': 'rgba(16, 17, 20, 0.06) 0px 1px 2px 0px, rgba(16, 17, 20, 0.03) 0px 1px 1px 0px',
    'shadow-2': 'rgba(16, 17, 20, 0.08) 0px 6px 16px -4px, rgba(16, 17, 20, 0.04) 0px 2px 4px 0px',
    'shadow-3': 'rgba(16, 17, 20, 0.22) 0px 24px 56px -12px, rgba(16, 17, 20, 0.06) 0px 6px 16px 0px',
    // --shadow-2 under the 1px --line-strong ring that frames the unified composer card
    //; a page card has a 1px border and --shadow-1.
    'shadow-dock':
      'var(--line-strong) 0px 0px 0px 1px, rgba(16, 17, 20, 0.08) 0px 6px 16px -4px, rgba(16, 17, 20, 0.04) 0px 2px 4px 0px',
    'shadow-card': 'rgba(16, 17, 20, 0.06) 0px 1px 2px 0px, rgba(16, 17, 20, 0.03) 0px 1px 1px 0px',
    // Workbench's --ring.
    'focus-halo': 'var(--accent-soft) 0px 0px 0px 3px',
    'magic-gradient': MAGIC_GRADIENT,
    'app-backdrop': WORKBENCH_BACKDROP
  }
  }
}

/**
 * The Stitch skin's composites. The page shadows are the soft ones the
 * Flutter build wore (`0 1px 4px` and `0 2px 8px` at a low alpha). The dock
 * keeps Signal's 1px ring, so the composer is Signal's composer in Stitch's
 * colours. The backdrop is the old Mica gradient, top-start to bottom-end,
 * between the two stops the resolver puts in the glow tokens.
 */
const STITCH_BACKDROP = 'linear-gradient(to bottom right, var(--glow-start), var(--glow-end))'
const STITCH_FOCUS_HALO = 'var(--accent-line) 0px 0px 0px 1px inset, var(--accent-soft) 0px 0px 0px 3px'

export const SKIN_COMPOSITE_TEMPLATES: Readonly<Record<DesignSkin, PerMode<CompositeTokens>>> = {
  stitch: {
    dark: {
      'shadow-1': 'rgba(0, 0, 0, 0.24) 0px 1px 4px 0px',
      'shadow-2': 'var(--line) 0px 0px 0px 1px, rgba(0, 0, 0, 0.4) 0px 8px 24px -6px',
      'shadow-3': 'var(--line) 0px 0px 0px 1px, rgba(0, 0, 0, 0.55) 0px 24px 64px -16px',
      'shadow-dock':
        'var(--line-strong) 0px 0px 0px 1px, rgba(255, 255, 255, 0.04) 0px 1px 0px 0px inset, ' +
        'rgba(0, 0, 0, 0.55) 0px 18px 48px -18px, rgba(0, 0, 0, 0.32) 0px 6px 16px -8px',
      'shadow-card': 'var(--line) 0px 0px 0px 1px, rgba(0, 0, 0, 0.28) 0px 2px 8px 0px',
      'focus-halo': STITCH_FOCUS_HALO,
      'magic-gradient': MAGIC_GRADIENT,
      'app-backdrop': STITCH_BACKDROP
    },
    light: {
      'shadow-1': 'rgba(0, 0, 0, 0.04) 0px 1px 4px 0px',
      'shadow-2': 'var(--line) 0px 0px 0px 1px, rgba(0, 0, 0, 0.08) 0px 2px 8px 0px',
      'shadow-3': 'var(--line) 0px 0px 0px 1px, rgba(0, 0, 0, 0.16) 0px 24px 64px -16px',
      'shadow-dock':
        'var(--line-strong) 0px 0px 0px 1px, rgba(15, 22, 36, 0.18) 0px 20px 48px -20px, ' +
        'rgba(15, 22, 36, 0.08) 0px 6px 14px -8px',
      'shadow-card': 'var(--line) 0px 0px 0px 1px, rgba(0, 0, 0, 0.04) 0px 1px 4px 0px',
      'focus-halo': STITCH_FOCUS_HALO,
      'magic-gradient': MAGIC_GRADIENT,
      'app-backdrop': STITCH_BACKDROP
    }
  }
}
