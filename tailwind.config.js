import plugin from 'tailwindcss/plugin'

/**
 * The token contract's colour names (; the measurements).
 * Each is applied inline on <html> as a concrete sRGB string by ThemeProvider, so the
 * utility is a bare `var()`. Translucent colours are their own named tokens
 * (`bg-state-hover`, `bg-accent-soft`); there are no `/NN` opacity modifiers on contract
 * colours (§2.4, the alpha strategy). `tests/unit/tailwind-tokens.test.ts` proves this
 * list equals COLOR_TOKEN_NAMES.
 */
const CONTRACT_COLORS = [
  // surface
  'surface-app',
  'surface',
  'surface-raised',
  'surface-overlay',
  'surface-sunken',
  'surface-muted',
  'surface-inset',
  'surface-glass',
  'surface-glass-strong',
  'surface-inverse',
  // fg
  'fg',
  'fg-muted',
  'fg-subtle',
  'fg-faint',
  'fg-on-accent',
  'fg-inverse',
  'fg-on-danger',
  // line
  'line',
  'line-strong',
  // state
  'state-hover',
  'state-active',
  'state-selected',
  // accent
  'accent',
  'accent-hover',
  'accent-pressed',
  'accent-text',
  'accent-soft',
  'accent-softer',
  'accent-line',
  'accent-glow',
  'accent-text-inverse',
  'focus-ring',
  // magic
  'magic-start',
  'magic-end',
  'magic-text',
  'magic-soft',
  // status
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
  'info-soft',
  // syntax
  'syntax-key',
  'syntax-string',
  'syntax-number',
  'syntax-keyword',
  'syntax-function',
  'syntax-comment',
  'syntax-punct',
  // effect
  'scrim',
  'glow-start',
  'glow-end',
  'shadow-umbra'
]

/** `name` → `var(--name)` for every entry of `names`. */
function tokenScale(names, prefix = '') {
  return Object.fromEntries(names.map((name) => [name, `var(--${prefix}${name})`]))
}

/** @type {import('tailwindcss').Config} */
export default {
  content: ['./src/renderer/index.html', './src/renderer/src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      // Spacing tokens mirror StitchTheme. The contract's
      // --sp-* steps are Tailwind's own numeric scale (p-1 = 4px … p-16 = 64px,
      // p-0.5 = 2px, p-1.5 = 6px, p-px = 1px), so they need no new names.
      spacing: {
        xs: '4px',
        sm: '8px',
        md: '16px',
        lg: '24px',
        xl: '32px'
      },
      // The design's radius scale is `rounded-ui-xs` … `rounded-ui-full` (--r-*). Not
      // `rounded-r-*`: Tailwind already reads that as "the right-hand corners".
      borderRadius: {
        ...Object.fromEntries(
          ['xs', 'sm', 'md', 'lg', 'xl', '2xl', 'full'].map((size) => [`ui-${size}`, `var(--r-${size})`])
        )
      },
      // `font-sans` and `font-mono` are the legacy stacks (F-10); `font-ui`,
      // `font-display` and `font-code` are the active design's (--font-ui,
      // --font-display, --font-mono).
      fontFamily: {
        // F-10: reference Windows system families by name, bundle nothing.
        sans: ['"Segoe UI Variable"', '"Segoe UI"', 'system-ui', 'sans-serif'],
        mono: ['Consolas', '"Cascadia Code"', '"Courier New"', 'monospace'],
        ui: 'var(--font-ui)',
        display: 'var(--font-display)',
        code: 'var(--font-mono)'
      },
      // The design's type scale: `text-fs-2xs` … `text-fs-3xl` (--fs-*). Tailwind's own
      // text-xs … text-3xl keep their meaning for the components that use them today.
      fontSize: tokenScale(['fs-2xs', 'fs-xs', 'fs-sm', 'fs-md', 'fs-lg', 'fs-xl', 'fs-2xl', 'fs-3xl']),
      lineHeight: tokenScale(['lh-tight', 'lh-ui', 'lh-read']),
      // `duration-dur-1` … `duration-dur-4` (--dur-*); reduced motion collapses them
      // centrally (design-tokens.css).
      transitionDuration: tokenScale(['dur-1', 'dur-2', 'dur-3', 'dur-4']),
      // `ease-out`, `ease-in-out` and `ease-spring` are the design's own curves. No
      // component used Tailwind's built-in ease-out or ease-in-out before.
      transitionTimingFunction: {
        out: 'var(--ease-out)',
        'in-out': 'var(--ease-in-out)',
        spring: 'var(--ease-spring)'
      },
      zIndex: tokenScale(['panel', 'overlay', 'popover', 'toast'], 'z-'),
      colors: {
        // The token contract, and nothing else.
        ...tokenScale(CONTRACT_COLORS)
      },
      boxShadow: {
        // The design's composites (tokens.md §3.6): `shadow-1` … `shadow-card`,
        // `shadow-focus-halo`.
        ...tokenScale(['1', '2', '3', 'dock', 'card'], 'shadow-'),
        'focus-halo': 'var(--focus-halo)'
      },
      backgroundImage: tokenScale(['magic-gradient', 'app-backdrop'])
    }
  },
  plugins: [
    // No per-design variant: since the design unification nothing outside the window
    // arrangement differs by design, and the shell keys its few differences on html[data-design]
    // in its own sheets or a useDesign() branch.
    plugin(({ addUtilities }) => {
      // A state layer stacked over a control that has its own fill (tokens.md §2.4,
      // rule 2): the tint is a background image, so the fill underneath stays.
      addUtilities(
        Object.fromEntries(
          ['hover', 'active', 'selected'].map((state) => [
            `.state-layer-${state}`,
            {
              'background-image': `linear-gradient(var(--state-${state}), var(--state-${state}))`
            }
          ])
        )
      )
    })
  ]
}
