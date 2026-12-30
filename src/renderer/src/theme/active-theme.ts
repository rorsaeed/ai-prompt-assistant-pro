import {
  skinOf,
  structuralDesignOf,
  type DesignChoice,
  type DesignSkin,
  type DesignStyle
} from '@shared/config'
import {
  COLOR_TOKEN_NAMES,
  designThemeIdOf,
  resolveDesignTokens,
  tokenVar,
  type ColorMode,
  type ColorTokens,
  type CompositeTokens,
  type DesignThemeId
} from './design-tokens'
import { customAccentOf } from './custom-accent'
import { isPaintableColor } from './srgb'

/**
 * What `ThemeProvider` puts on the page: the active design,
 * mode and theme resolved through the resolver into concrete colours.
 *
 * Colour tokens go inline on `<html>`, so JavaScript reads the same strings
 * the page paints (tokens.md §1). The non-colour tokens are static CSS in
 * `design-tokens.css`, keyed on the `data-design` and `data-theme` this sets.
 *
 * A skin (Stitch) sets `data-design` to the structural design it wears,
 * so every layout rule applies as-is, and adds `data-skin`, which its own static
 * tokens, composites and stylesheet key on.
 */

export interface ActiveTheme {
  /** The structural design: what layout, glyphs and arrangement key on. */
  readonly design: DesignStyle
  /** What the user picked, skins included. */
  readonly choice: DesignChoice
  readonly skin: DesignSkin | null
  readonly mode: ColorMode
  /** The stored `theme_name`, with anything unknown read as `signature`. */
  readonly themeId: DesignThemeId
  /**
   * The colour the custom theme is wearing, or `null` when a preset is: then
   * `themeId` names it. While it is set, `themeId` is `signature`, whose surfaces it wears.
   */
  readonly customAccent: string | null
  readonly colors: ColorTokens
  /** The composites with every colour reference resolved, for code that paints them itself. */
  readonly composites: CompositeTokens
}

export function resolveActiveTheme(
  choice: DesignChoice,
  mode: ColorMode,
  themeName: string,
  customAccent?: string | null
): ActiveTheme {
  const { colors, composites } = resolveDesignTokens(choice, mode, themeName, customAccent)
  return {
    design: structuralDesignOf(choice),
    choice,
    skin: skinOf(choice),
    mode,
    themeId: designThemeIdOf(themeName),
    customAccent: customAccentOf(themeName, customAccent),
    colors,
    composites
  }
}

/** Every inline custom property on `<html>`: the 58 contract tokens. */
export function themeProperties(theme: ActiveTheme): ReadonlyArray<readonly [string, string]> {
  return COLOR_TOKEN_NAMES.map((name) => [tokenVar(name), theme.colors[name]] as const)
}

/**
 * The completeness guard: a missing or unpaintable token must fail loudly,
 * not fall back to an inherited value.
 */
export function assertThemeComplete(theme: ActiveTheme): void {
  for (const [name, value] of themeProperties(theme)) {
    if (typeof value !== 'string' || !isPaintableColor(value)) {
      throw new Error(`Theme token ${name} is missing or not a concrete colour: ${String(value)}`)
    }
  }
}

/** Applies a validated theme to `root` (the document element). */
export function applyTheme(root: HTMLElement, theme: ActiveTheme): void {
  assertThemeComplete(theme)
  for (const [name, value] of themeProperties(theme)) root.style.setProperty(name, value)
  root.dataset['design'] = theme.design
  if (theme.skin === null) delete root.dataset['skin']
  else root.dataset['skin'] = theme.skin
  root.dataset['theme'] = theme.mode
  root.style.colorScheme = theme.mode
}
