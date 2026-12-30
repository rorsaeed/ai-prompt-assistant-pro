import fullDrawing from '../../assets/app-icon.svg'
import smallDrawing from '../../assets/app-icon-small.svg'

/**
 * The app's one icon, drawn the same in every design, theme and mode: its
 * colours are the drawing's own, not tokens. It is the mark on the executable, the
 * installer and the window (`resources/app-icon.ico`, generated from these same two
 * drawings by `npm run icon:build`), so the title bar and About show what the taskbar
 * shows.
 *
 * Up to `APP_ICON_SMALL_MAX` pixels it is the small drawing: the same mark with a
 * heavier ring and wand and one star, because the full one blurs at that size. The
 * generator draws the same line (`APP_ICON_SMALL_MAX_SIZE` in tools/app-icon/build.ts).
 *
 * Decoration: the app's name is always beside it, so it has no text alternative.
 */

/** The largest size, in CSS pixels, drawn from the small drawing. */
export const APP_ICON_SMALL_MAX = 24

export function AppIcon({
  size,
  className = '',
  testId
}: {
  /** The edge of the square, in CSS pixels. */
  size: number
  className?: string
  testId?: string
}): React.JSX.Element {
  return (
    <img
      className={`kit-app-icon ${className}`}
      src={size <= APP_ICON_SMALL_MAX ? smallDrawing : fullDrawing}
      width={size}
      height={size}
      alt=""
      draggable={false}
      data-testid={testId}
    />
  )
}
