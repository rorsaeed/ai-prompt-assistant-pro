import type { DesignSkin, DesignStyle } from '@shared/config'

/**
 * The non-colour tokens of both designs: type, spacing, radius,
 * motion, layout and z-index, as the measurements
 * them.
 *
 * They reach the page as static CSS under `html[data-design="…"]` in
 * `design-tokens.css`, so a media query such as `prefers-reduced-motion` can
 * still override them (Fixed decision 5). This table is the typed copy for
 * JavaScript and tests, which cannot see CSS; `design-static-tokens.test.ts`
 * proves the stylesheet declares exactly these values. The composites
 * (shadows, focus halo, magic gradient, app backdrop) live in
 * `COMPOSITE_TEMPLATES` (`design-token-data.ts`), per design and mode.
 */

export type StaticTokenName = `--${string}`
export type StaticTokens = Readonly<Record<StaticTokenName, string>>

/** §3.2 – §3.5: the values both designs share. */
const SHARED: StaticTokens = {
  // §3.1 weights
  '--fw-regular': '400',
  '--fw-medium': '500',
  '--fw-semibold': '600',
  '--fw-bold': '700',
  '--fs-2xs': '11px',
  '--fs-xs': '12px',
  '--fs-sm': '13px',
  '--fs-md': '14px',
  '--fs-2xl': '24px',
  '--lh-tight': '1.2',
  // §3.2 spacing, one 4px grid
  '--sp-px': '1px',
  '--sp-0h': '2px',
  '--sp-1': '4px',
  '--sp-1h': '6px',
  '--sp-2': '8px',
  '--sp-3': '12px',
  '--sp-4': '16px',
  '--sp-5': '20px',
  '--sp-6': '24px',
  '--sp-8': '32px',
  '--sp-10': '40px',
  '--sp-12': '48px',
  '--sp-16': '64px',
  // §3.3 radius
  '--r-xs': '4px',
  '--r-sm': '6px',
  '--r-md': '8px',
  '--r-lg': '12px',
  '--r-xl': '16px',
  '--r-2xl': '22px',
  '--r-full': '999px',
  // §3.4 motion
  '--dur-1': '90ms',
  '--dur-2': '160ms',
  '--dur-3': '240ms',
  // Motion is Workbench's in every design, so its longest step and its spring are too.
  '--dur-4': '380ms',
  '--ease-out': 'cubic-bezier(0.2, 0.8, 0.2, 1)',
  '--ease-in-out': 'cubic-bezier(0.65, 0, 0.35, 1)',
  '--ease-spring': 'cubic-bezier(0.34, 1.4, 0.64, 1)',
  // §3.5 layout and z-index
  '--inspector-w': '328px',
  '--content-gutter': '8px',
  '--control-h': '32px',
  '--control-h-lg': '40px',
  '--z-panel': '20',
  '--z-overlay': '40',
  '--z-popover': '60',
  '--z-toast': '80'
}

export const STATIC_TOKENS: Readonly<Record<DesignStyle, StaticTokens>> = {
  signal: {
    ...SHARED,
    '--font-ui':
      '"Segoe UI Variable Text", "Segoe UI Variable", "Segoe UI", system-ui, -apple-system, ' +
      '"Helvetica Neue", "Noto Sans", "Noto Sans Arabic", Tahoma, sans-serif',
    '--font-display':
      '"Segoe UI Variable Display", "Segoe UI Variable", "Segoe UI", system-ui, -apple-system, ' +
      '"Helvetica Neue", "Noto Sans Arabic", Tahoma, sans-serif',
    '--font-mono':
      '"Cascadia Code", "Cascadia Mono", "JetBrains Mono", Consolas, ui-monospace, "SF Mono", ' +
      'Menlo, monospace',
    '--fs-lg': '15px',
    '--fs-xl': '18px',
    '--fs-3xl': '34px',
    '--lh-ui': '1.4',
    '--lh-read': '1.62',
    '--titlebar-h': '44px',
    '--nav-w': '264px',
    '--nav-rail-w': '56px',
    // History lives in Signal's sidebar, so it is the sidebar's width.
    '--history-w': '264px',
    '--reading-w': '820px',
    '--reading-w-wide': '980px',
    '--control-h-sm': '26px'
  },
  workbench: {
    ...SHARED,
    '--font-ui':
      '"Segoe UI Variable Text", "Segoe UI", system-ui, -apple-system, "Noto Sans", ' +
      '"Noto Sans Arabic", Tahoma, sans-serif',
    '--font-display': '"Segoe UI Variable Display", "Segoe UI", system-ui, -apple-system, sans-serif',
    '--font-mono': '"Cascadia Code", "Cascadia Mono", Consolas, "SFMono-Regular", Menlo, monospace',
    '--fs-lg': '16px',
    '--fs-xl': '19px',
    '--fs-3xl': '32px',
    '--lh-ui': '1.35',
    '--lh-read': '1.55',
    '--titlebar-h': '42px',
    '--nav-w': '216px',
    '--nav-rail-w': '60px',
    '--history-w': '276px',
    '--reading-w': '860px',
    '--reading-w-wide': '1040px',
    '--control-h-sm': '28px'
  }
}

/**
 * What a skin changes on top of its structural design's static tokens.
 * They reach the page under `html[data-design][data-skin="…"]` in
 * `design-tokens.css`, which outranks the design's own block.
 *
 * Stitch brings back the Flutter build's type and its rounder corners (Flutter's
 * 8 / 12 / 16 / 24 radius scale, eased one step so the controls Signal sizes
 * keep their proportions). The composer's 24px corner stays close to Signal's
 * 22px: the dock is Signal's.
 */
export const SKIN_STATIC_OVERRIDES: Readonly<Record<DesignSkin, StaticTokens>> = {
  stitch: {
    '--font-ui':
      '"Segoe UI Variable", "Segoe UI Variable Text", "Segoe UI", system-ui, -apple-system, ' +
      '"Noto Sans", "Noto Sans Arabic", Tahoma, sans-serif',
    '--font-display':
      '"Segoe UI Variable Display", "Segoe UI Variable", "Segoe UI", system-ui, -apple-system, ' +
      '"Noto Sans Arabic", Tahoma, sans-serif',
    '--font-mono': 'Consolas, "Cascadia Code", "Cascadia Mono", ui-monospace, Menlo, monospace',
    '--r-sm': '8px',
    '--r-md': '10px',
    '--r-lg': '14px',
    '--r-xl': '20px',
    '--r-2xl': '24px'
  }
}

/** The motion durations, which reduced motion overrides centrally. */
export const DURATION_TOKENS = ['--dur-1', '--dur-2', '--dur-3', '--dur-4'] as const

/**
 * What every duration becomes under `prefers-reduced-motion: reduce`, in both
 * designs (motion.md §4.1). Not zero, so `transitionend` and `animationend`
 * still fire for code that waits on them.
 */
export const REDUCED_MOTION_DURATION = '0.01ms'

/**
 * The document body's type, per design (tokens.md §3.1): Signal's body is
 * `--fs-sm` at `--lh-ui`, Workbench's is `--fs-md` at `--lh-read`.
 */
export const BODY_TYPE: Readonly<
  Record<DesignStyle, { readonly fontSize: StaticTokenName; readonly lineHeight: StaticTokenName }>
> = {
  signal: { fontSize: '--fs-sm', lineHeight: '--lh-ui' },
  workbench: { fontSize: '--fs-md', lineHeight: '--lh-read' }
}
