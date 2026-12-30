import {
  DEFAULT_DESIGN_STYLE,
  DESIGN_CHOICES,
  DESIGN_STYLES,
  skinOf,
  structuralDesignOf,
  type DesignChoice,
  type DesignSkin,
  type DesignStyle
} from '@shared/config'
import { useConfigStore } from '../stores/config'

/**
 * The active visual identity. `ThemeProvider` mirrors it onto
 * `<html data-design="…">`, which is what every token and Tailwind variant
 * keys on; this hook is for the rare JSX branch that a token or a variant
 * cannot express — an arrangement or a glyph choice.
 *
 * A skin (Stitch) is a choice the user makes beside the two designs. It
 * wears one design's structure, so `useDesign` reports that design and every
 * branch, layout row and glyph keyed on it applies unchanged; only the colours
 * and the `html[data-skin]` stylesheet differ. Code that must know the choice
 * itself — the pickers and the theme resolver — reads `useDesignChoice`.
 */

export { DESIGN_CHOICES, DESIGN_STYLES, DEFAULT_DESIGN_STYLE, skinOf, structuralDesignOf }
export type { DesignChoice, DesignSkin, DesignStyle }

/** User-facing names, in the order the pickers list them. */
export const DESIGN_LABELS: Record<DesignChoice, string> = {
  signal: 'Signal',
  workbench: 'Workbench',
  stitch: 'Stitch'
}

/** Reads the chosen design or skin out of a (possibly not yet loaded) config. */
export function designChoiceOf(
  config: { design_style?: DesignChoice } | null | undefined
): DesignChoice {
  return config?.design_style ?? DEFAULT_DESIGN_STYLE
}

/** Reads the structural design out of a (possibly not yet loaded) config. */
export function designOf(config: { design_style?: DesignChoice } | null | undefined): DesignStyle {
  return structuralDesignOf(designChoiceOf(config))
}

export function useDesign(): DesignStyle {
  return useConfigStore((s) => designOf(s.config))
}

/** The choice itself, skins included: for the pickers and the theme resolver only. */
export function useDesignChoice(): DesignChoice {
  return useConfigStore((s) => designChoiceOf(s.config))
}
