import { Menu as BaseMenu } from '@base-ui/react/menu'
import type { ComponentProps, ReactNode } from 'react'
import { CheckIcon } from '../icons'

/**
 * The kit menu (the measurements"Menu / popover").
 *
 * A thin layer over `@base-ui/react/menu`: Base UI owns the behaviour (role="menu", arrow-key
 * roving, Home / End, typing to jump, Enter to activate, Escape or Tab to close and return focus
 * to the trigger, outside click, collision flipping), and this file owns the look. Every look is
 * a `kit-menu*` class in kit.css, Signal's in every design: glass
 * (`--surface-glass-strong`, blur 28px), 30px rows, the check mark at the end. Nothing here
 * branches on the design. It mirrors under right-to-left, because the check column is placed
 * with flex `order`, which follows the inline direction.
 *
 * Usage:
 *
 *   <Menu>
 *     <MenuTrigger render={<IconButton label="More" />}><MoreIcon /></MenuTrigger>
 *     <MenuPopup label="Conversation actions">
 *       <MenuItem icon={<EditIcon />} onClick={rename}>Rename</MenuItem>
 *       <MenuSeparator />
 *       <MenuItem danger onClick={remove}>Delete</MenuItem>
 *     </MenuPopup>
 *   </Menu>
 */

/** The gap between the anchor and the popup, px (6px in both designs). */
export const OVERLAY_SIDE_OFFSET = 6
/** How close to the window edge a popup may sit before it flips or shifts, px. */
export const OVERLAY_COLLISION_PADDING = 8

export const Menu = BaseMenu.Root
export const MenuTrigger = BaseMenu.Trigger

type PositionerProps = ComponentProps<typeof BaseMenu.Positioner>

export interface MenuPopupProps {
  children: ReactNode
  /** The popup's accessible name. */
  label?: string
  testId?: string
  side?: PositionerProps['side']
  align?: PositionerProps['align']
  sideOffset?: number
  /** Opens the menu against something other than its trigger, e.g. a point under the pointer. */
  anchor?: PositionerProps['anchor']
  /** Adds to the popup's own classes (a width, for instance). */
  className?: string
  /** Where focus goes when the menu closes; Base UI returns it to the trigger by default. */
  finalFocus?: ComponentProps<typeof BaseMenu.Popup>['finalFocus']
}

/**
 * The menu's portal, positioner and popup. The enter preset follows the side the popup
 * actually opened on, so a menu that flipped above its anchor rises instead of dropping.
 */
export function MenuPopup({
  children,
  label,
  testId,
  side = 'bottom',
  align = 'start',
  sideOffset = OVERLAY_SIDE_OFFSET,
  anchor,
  className = '',
  finalFocus
}: MenuPopupProps): React.JSX.Element {
  return (
    <BaseMenu.Portal>
      <BaseMenu.Positioner
        className="kit-overlay-positioner"
        side={side}
        align={align}
        sideOffset={sideOffset}
        collisionPadding={OVERLAY_COLLISION_PADDING}
        anchor={anchor}
      >
        <BaseMenu.Popup
          aria-label={label}
          data-testid={testId}
          finalFocus={finalFocus}
          className={(state) =>
            `kit-menu ${state.side === 'top' ? 'motion-popover-in-above' : 'motion-popover-in'} ${className}`
          }
        >
          {children}
        </BaseMenu.Popup>
      </BaseMenu.Positioner>
    </BaseMenu.Portal>
  )
}

interface ItemDecoration {
  /** A 16px glyph before the label. */
  icon?: ReactNode
  /** A shortcut shown at the end of the row, e.g. "Ctrl+N". */
  shortcut?: string
  /** A second, smaller line under the label. */
  hint?: ReactNode
  testId?: string
}

function ItemContent({
  icon,
  shortcut,
  hint,
  children
}: ItemDecoration & { children: ReactNode }): React.JSX.Element {
  return (
    <>
      {icon !== undefined && (
        <span className="kit-menu-icon" aria-hidden="true">
          {icon}
        </span>
      )}
      <span className="kit-menu-label">
        <span>{children}</span>
        {hint !== undefined && <span className="kit-menu-hint">{hint}</span>}
      </span>
      {shortcut !== undefined && (
        <span className="kit-menu-shortcut" aria-hidden="true">
          {shortcut}
        </span>
      )}
    </>
  )
}

export type MenuItemProps = Omit<ComponentProps<typeof BaseMenu.Item>, 'className' | 'children'> &
  ItemDecoration & {
    children: ReactNode
    /** The destructive treatment (`--danger-text`). */
    danger?: boolean
    className?: string
  }

export function MenuItem({
  icon,
  shortcut,
  hint,
  testId,
  danger = false,
  className = '',
  children,
  ...rest
}: MenuItemProps): React.JSX.Element {
  return (
    <BaseMenu.Item
      className={`kit-menu-item ${className}`}
      data-danger={danger ? 'true' : undefined}
      data-testid={testId}
      {...rest}
    >
      <ItemContent icon={icon} shortcut={shortcut} hint={hint}>
        {children}
      </ItemContent>
    </BaseMenu.Item>
  )
}

/** The check column: present on every checkable row, so labels line up whether checked or not. */
function CheckColumn({ indicator }: { indicator: ReactNode }): React.JSX.Element {
  return (
    <span className="kit-menu-check" aria-hidden="true">
      {indicator}
    </span>
  )
}

export const MenuRadioGroup = BaseMenu.RadioGroup

export type MenuRadioItemProps = Omit<ComponentProps<typeof BaseMenu.RadioItem>, 'className' | 'children'> &
  ItemDecoration & { children: ReactNode; className?: string }

/** One choice of a `MenuRadioGroup` (`role="menuitemradio"`). */
export function MenuRadioItem({
  icon,
  shortcut,
  hint,
  testId,
  className = '',
  children,
  ...rest
}: MenuRadioItemProps): React.JSX.Element {
  return (
    <BaseMenu.RadioItem
      className={`kit-menu-item kit-menu-checkable ${className}`}
      data-testid={testId}
      {...rest}
    >
      <CheckColumn
        indicator={
          <BaseMenu.RadioItemIndicator className="kit-menu-indicator">
            <CheckIcon size={16} />
          </BaseMenu.RadioItemIndicator>
        }
      />
      <ItemContent icon={icon} shortcut={shortcut} hint={hint}>
        {children}
      </ItemContent>
    </BaseMenu.RadioItem>
  )
}

export function MenuGroup({ children }: { children: ReactNode }): React.JSX.Element {
  return <BaseMenu.Group className="kit-menu-group">{children}</BaseMenu.Group>
}

/** A group's eyebrow heading (11px, uppercase). */
export function MenuGroupLabel({ children }: { children: ReactNode }): React.JSX.Element {
  return <BaseMenu.GroupLabel className="kit-menu-head">{children}</BaseMenu.GroupLabel>
}

export function MenuSeparator(): React.JSX.Element {
  return <BaseMenu.Separator className="kit-menu-sep" />
}
