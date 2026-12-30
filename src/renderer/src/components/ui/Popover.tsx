import { Popover as BasePopover } from '@base-ui/react/popover'
import type { ComponentProps, ReactNode } from 'react'
import { OVERLAY_COLLISION_PADDING, OVERLAY_SIDE_OFFSET } from './Menu'

/**
 * The kit popover (the measurements): the menu's glass surface
 * around free content — a picker, a short form, a detail card. Base UI owns focus (it moves into
 * the popup on open and back to the trigger on close), Escape, outside click and collision
 * flipping; kit.css (`kit-popover`) owns the look in each design.
 *
 *   <Popover>
 *     <PopoverTrigger render={<Button variant="outlined" />}>Aspect</PopoverTrigger>
 *     <PopoverPopup label="Aspect ratio" title="Aspect ratio">…</PopoverPopup>
 *   </Popover>
 */

export const Popover = BasePopover.Root
export const PopoverTrigger = BasePopover.Trigger
export const PopoverClose = BasePopover.Close

type PositionerProps = ComponentProps<typeof BasePopover.Positioner>

export interface PopoverPopupProps {
  children: ReactNode
  /** The popup's accessible name, when it has no visible title. */
  label?: string
  /** A visible heading, which also names the popup. */
  title?: ReactNode
  testId?: string
  side?: PositionerProps['side']
  align?: PositionerProps['align']
  sideOffset?: number
  anchor?: PositionerProps['anchor']
  className?: string
  initialFocus?: ComponentProps<typeof BasePopover.Popup>['initialFocus']
  finalFocus?: ComponentProps<typeof BasePopover.Popup>['finalFocus']
  /**
   * Draws a pointer from the popup to its anchor, for a popup that explains the control it
   * points at. The popup then takes the solid overlay surface, so the pointer and the popup are one
   * shape.
   */
  arrow?: boolean
}

export function PopoverPopup({
  children,
  label,
  title,
  testId,
  side = 'bottom',
  align = 'start',
  sideOffset = OVERLAY_SIDE_OFFSET,
  anchor,
  className = '',
  initialFocus,
  finalFocus,
  arrow = false
}: PopoverPopupProps): React.JSX.Element {
  return (
    <BasePopover.Portal>
      <BasePopover.Positioner
        className="kit-overlay-positioner"
        side={side}
        align={align}
        sideOffset={sideOffset}
        collisionPadding={OVERLAY_COLLISION_PADDING}
        anchor={anchor}
      >
        <BasePopover.Popup
          aria-label={title === undefined ? label : undefined}
          data-testid={testId}
          data-arrowed={arrow ? 'true' : undefined}
          initialFocus={initialFocus}
          finalFocus={finalFocus}
          className={(state) =>
            `kit-popover ${state.side === 'top' ? 'motion-popover-in-above' : 'motion-popover-in'} ${className}`
          }
        >
          {arrow && <BasePopover.Arrow className="kit-popover-arrow" />}
          {title !== undefined && <BasePopover.Title className="kit-popover-title">{title}</BasePopover.Title>}
          {children}
        </BasePopover.Popup>
      </BasePopover.Positioner>
    </BasePopover.Portal>
  )
}
