
import { LEGACY_LOCAL_ENHANCER_LABEL, LOCAL_ENHANCER_PROVIDER_ID } from './config'

/**
 * Editing a custom provider: its display name and its colour, never its id.
 *
 * A custom provider's id is its record key in `custom_providers` (the name it was added
 * under), and conversations, `providers` and `visible_providers` refer to it, so it never
 * changes. What the user edits is the entry's `display_name` and `color`, which until now were
 * set once, when the provider was added. MAIN and the renderer apply the same rules, from here.
 */

/** The colour a custom provider starts with: `ConfigProvider.addCustomProvider`'s indigo. */
export const DEFAULT_CUSTOM_PROVIDER_COLOR = 0xff6366f1

/**
 * The colours a custom provider can wear, in the schema's own form (0xAARRGGBB, opaque), the
 * default first. They are drawn from the brand dots API Settings already paints for the
 * built-in providers, so a custom provider's dot sits among them as one of the family.
 */
export const CUSTOM_PROVIDER_COLORS: readonly { readonly value: number; readonly name: string }[] = [
  { value: DEFAULT_CUSTOM_PROVIDER_COLOR, name: 'Indigo' },
  { value: 0xff3b82f6, name: 'Blue' },
  { value: 0xff0ea5e9, name: 'Sky' },
  { value: 0xff14b8a6, name: 'Teal' },
  { value: 0xff4caf50, name: 'Green' },
  { value: 0xffd97706, name: 'Amber' },
  { value: 0xfff55036, name: 'Red' },
  { value: 0xffe91e63, name: 'Pink' },
  { value: 0xff8b5cf6, name: 'Violet' }
]

/** A stored colour as the `#rrggbb` a style takes; the alpha byte is ignored, as it always was. */
export function customProviderColorHex(color: number | null | undefined): string {
  return `#${((color ?? DEFAULT_CUSTOM_PROVIDER_COLOR) & 0xffffff).toString(16).padStart(6, '0')}`
}

/**
 * Why a custom provider cannot take this display name, or null when it can. The name must not
 * be blank, must not be a CLI engine's, and must not be any other provider's id or shown name
 * (compared without regard to case or surrounding spaces). The provider's own id and own
 * current name are always allowed, so a rename back, or a save that only changes the colour,
 * passes.
 *
 * `others` holds every other provider as `{ id, label }`: the built-ins, the CLI engines and
 * the other custom providers.
 */
export function customProviderNameProblem(
  name: string,
  id: string,
  others: readonly { readonly id: string; readonly label: string }[]
): string | null {
  const trimmed = name.trim()
  if (trimmed.length === 0) return 'Name is required'
  const key = trimmed.toLocaleLowerCase()
  if (key === id.trim().toLocaleLowerCase()) return null
  // The Local Enhancer's old name stays its own, because the agent still finds it by that name.
  const legacy = key === LEGACY_LOCAL_ENHANCER_LABEL.toLocaleLowerCase() && others.some((other) => other.id === LOCAL_ENHANCER_PROVIDER_ID)
  const taken =
    legacy ||
    others.some(
      (other) =>
        other.id !== id &&
        (other.id.trim().toLocaleLowerCase() === key || other.label.trim().toLocaleLowerCase() === key)
    )
  return taken ? 'A provider with this name already exists' : null
}
