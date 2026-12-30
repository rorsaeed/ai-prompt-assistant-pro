import { Resvg } from '@resvg/resvg-js'
import { bitmapFromRgba, encodeIco, type IcoImage } from './ico'

/**
 * The app icon's generated form. The drawing is two files under
 * `src/renderer/src/assets/`: `app-icon.svg`, and `app-icon-small.svg`, the same mark
 * drawn bolder for the sizes where the full one blurs. The renderer shows them as they
 * are, and this renders them into `resources/app-icon.ico` for the executable, the
 * installer and the window. `tests/unit/app-icon.test.ts` fails when the drawings and
 * the icon are out of step.
 */

/** The drawing, from the repository root. */
export const APP_ICON_SOURCE = 'src/renderer/src/assets/app-icon.svg'

/** The drawing for small sizes, from the repository root. */
export const APP_ICON_SMALL_SOURCE = 'src/renderer/src/assets/app-icon-small.svg'

/**
 * The largest size, in pixels, drawn from the small drawing. The renderer's `AppIcon`
 * draws the same line (`APP_ICON_SMALL_MAX` in `components/ui/AppIcon.tsx`).
 */
export const APP_ICON_SMALL_MAX_SIZE = 24

/** The two drawings, as text. */
export interface AppIconDrawings {
  full: string
  small: string
}

/** The generated icon, from the repository root. */
export const APP_ICON_OUTPUT = 'resources/app-icon.ico'

/**
 * The sizes the icon carries: the ones Windows asks for at 100 to 250 % scale in the
 * title bar, the taskbar and Explorer's views, and 256 for the large views.
 */
export const APP_ICON_SIZES = [16, 20, 24, 32, 40, 48, 64, 256] as const

/** The size stored as a PNG; every smaller one is a bitmap. */
const PNG_SIZE = 256

interface RenderedIcon {
  /** Straight-alpha RGBA, row by row from the top. */
  rgba: Uint8Array
  png: Buffer
}

function render(svg: string, size: number): RenderedIcon {
  const image = new Resvg(svg, {
    fitTo: { mode: 'width', value: size },
    font: { loadSystemFonts: false }
  }).render()
  if (image.width !== size || image.height !== size) {
    throw new Error(`The icon rendered at ${image.width}x${image.height}, not ${size}x${size}: it must be square.`)
  }
  return { rgba: straightAlpha(image.pixels), png: image.asPng() }
}

/** The renderer hands back premultiplied alpha; an icon bitmap stores it straight. */
function straightAlpha(premultiplied: Uint8Array): Uint8Array {
  const out = new Uint8Array(premultiplied.length)
  for (let index = 0; index < premultiplied.length; index += 4) {
    const alpha = premultiplied[index + 3] ?? 0
    if (alpha === 0) continue
    for (let channel = 0; channel < 3; channel += 1) {
      const value = premultiplied[index + channel] ?? 0
      out[index + channel] = Math.min(255, Math.round((value * 255) / alpha))
    }
    out[index + 3] = alpha
  }
  return out
}

function drawingFor(drawings: AppIconDrawings, size: number): string {
  return size <= APP_ICON_SMALL_MAX_SIZE ? drawings.small : drawings.full
}

/** The icon as a PNG of one size, for a preview. */
export function renderAppIconPng(drawings: AppIconDrawings, size: number): Buffer {
  return render(drawingFor(drawings, size), size).png
}

/** The icon as the `.ico` file the app ships. */
export function renderAppIco(drawings: AppIconDrawings): Buffer {
  const images: IcoImage[] = APP_ICON_SIZES.map((size) => {
    const rendered = render(drawingFor(drawings, size), size)
    return { size, payload: size === PNG_SIZE ? rendered.png : bitmapFromRgba(size, rendered.rgba) }
  })
  return encodeIco(images)
}
