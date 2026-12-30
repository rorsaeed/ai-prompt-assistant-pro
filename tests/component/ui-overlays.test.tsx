import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useState } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { defaultConfig, redactConfig, type DesignStyle } from '@shared/config'
import { useConfigStore } from '@/stores/config'
import { useShellStore } from '@/stores/shell'
import { Dialog, DialogActions, DialogBody, DialogTitle, scrimColour } from '@/components/ui/Dialog'
import { Drawer } from '@/components/ui/Drawer'
import { ConfirmDialog } from '@/components/ui/ConfirmDialog'
import { MediaViewer } from '@/components/ui/MediaViewer'
import {
  Menu,
  MenuGroup,
  MenuGroupLabel,
  MenuItem,
  MenuPopup,
  MenuRadioGroup,
  MenuRadioItem,
  MenuSeparator,
  MenuTrigger
} from '@/components/ui/Menu'
import { Popover, PopoverPopup, PopoverTrigger } from '@/components/ui/Popover'
import { SnackbarHost, TOAST_EXIT_MS, showSnackbar, useSnackbarStore } from '@/components/ui/Snackbar'
import { TOAST_LAYOUT } from '@/theme/layout'

/**
 * The kit's overlay layer in both designs: the menu's keyboard model and its
 * checked and disabled rows, the popover's focus round trip, the dialog's focus trap, focus
 * return, non-dismissible mode and modal count, the drawer's two sides, the toast's queue limit,
 * action and per-design placement (read from the layout table, which jsdom can see), and that no
 * overlay leaves a timer or a listener behind when it unmounts while open.
 */

const DESIGNS: readonly DesignStyle[] = ['signal', 'workbench']

// jsdom has no PointerEvent, and Base UI dispatches one when Enter activates a menu row.
if (typeof window.PointerEvent === 'undefined') {
  class PointerEventShim extends MouseEvent {
    readonly pointerId: number
    readonly pointerType: string
    constructor(type: string, init: PointerEventInit = {}) {
      super(type, init)
      this.pointerId = init.pointerId ?? 0
      this.pointerType = init.pointerType ?? ''
    }
  }
  Object.defineProperty(window, 'PointerEvent', { value: PointerEventShim, configurable: true, writable: true })
}

function setDesign(design: DesignStyle): void {
  document.documentElement.dataset['design'] = design
  useConfigStore.setState({ config: { ...redactConfig(defaultConfig()), design_style: design } })
}

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.restoreAllMocks()
  useConfigStore.setState({ config: null })
  useSnackbarStore.setState({ entries: [] })
  document.documentElement.dataset['design'] = 'signal'
})

function modalDepth(): number {
  return useShellStore.getState().modalDepth
}

function TestMenu({
  onAction,
  onRename
}: {
  onAction: (name: string) => void
  onRename?: () => void
}): React.JSX.Element {
  const [sort, setSort] = useState('date')
  return (
    <Menu>
      <MenuTrigger data-testid="menu-trigger">Actions</MenuTrigger>
      <MenuPopup label="Actions" testId="menu-popup">
        <MenuGroup>
          <MenuGroupLabel>Edit</MenuGroupLabel>
          <MenuItem label="Rename" onClick={onRename ?? (() => onAction('rename'))} shortcut="F2">
            Rename
          </MenuItem>
          <MenuItem label="Duplicate" onClick={() => onAction('duplicate')}>
            Duplicate
          </MenuItem>
          <MenuItem label="Archive" disabled onClick={() => onAction('archive')}>
            Archive
          </MenuItem>
        </MenuGroup>
        <MenuSeparator />
        <MenuRadioGroup value={sort} onValueChange={(value: string) => setSort(value)}>
          <MenuRadioItem label="By date" value="date" testId="menu-sort-date">
            By date
          </MenuRadioItem>
          <MenuRadioItem label="By name" value="name" testId="menu-sort-name">
            By name
          </MenuRadioItem>
        </MenuRadioGroup>
        <MenuSeparator />
        <MenuItem label="Delete" danger onClick={() => onAction('delete')} testId="menu-delete">
          Delete
        </MenuItem>
      </MenuPopup>
    </Menu>
  )
}

function highlightedName(): string | null {
  const active = document.activeElement
  return active instanceof HTMLElement && active.getAttribute('role')?.startsWith('menuitem') === true
    ? active.textContent
    : null
}

describe.each(DESIGNS)('the menu in %s', (design) => {
  beforeEach(() => setDesign(design))

  it('is a role="menu" whose rows move with the arrows, Home and End', async () => {
    const user = userEvent.setup()
    render(<TestMenu onAction={() => undefined} />)
    screen.getByTestId('menu-trigger').focus()
    await user.keyboard('{ArrowDown}')
    const menu = await screen.findByRole('menu')
    expect(menu).toHaveAttribute('aria-label', 'Actions')
    await waitFor(() => expect(highlightedName()).toContain('Rename'))

    await user.keyboard('{ArrowDown}')
    expect(highlightedName()).toContain('Duplicate')
    await user.keyboard('{End}')
    expect(highlightedName()).toContain('Delete')
    await user.keyboard('{ArrowUp}')
    expect(highlightedName()).toContain('By name')
    await user.keyboard('{Home}')
    expect(highlightedName()).toContain('Rename')
  })

  it('jumps to a row by typing its first letters', async () => {
    const user = userEvent.setup()
    render(<TestMenu onAction={() => undefined} />)
    screen.getByTestId('menu-trigger').focus()
    await user.keyboard('{ArrowDown}')
    await screen.findByRole('menu')
    await waitFor(() => expect(highlightedName()).toContain('Rename'))
    await user.keyboard('du')
    expect(highlightedName()).toContain('Duplicate')
  })

  it('activates a row on Enter, closes, and returns focus to the trigger', async () => {
    const user = userEvent.setup()
    const onAction = vi.fn()
    render(<TestMenu onAction={onAction} />)
    const trigger = screen.getByTestId('menu-trigger')
    trigger.focus()
    await user.keyboard('{ArrowDown}')
    await screen.findByRole('menu')
    await waitFor(() => expect(highlightedName()).toContain('Rename'))
    await user.keyboard('{ArrowDown}{Enter}')
    expect(onAction).toHaveBeenCalledWith('duplicate')
    await waitFor(() => expect(screen.queryByRole('menu')).toBeNull())
    expect(trigger).toHaveFocus()
  })

  it('closes on Escape without acting and returns focus to the trigger', async () => {
    const user = userEvent.setup()
    const onAction = vi.fn()
    render(<TestMenu onAction={onAction} />)
    const trigger = screen.getByTestId('menu-trigger')
    await user.click(trigger)
    await screen.findByRole('menu')
    await user.keyboard('{Escape}')
    await waitFor(() => expect(screen.queryByRole('menu')).toBeNull())
    expect(onAction).not.toHaveBeenCalled()
    expect(trigger).toHaveFocus()
  })

  it('skips and refuses a disabled row', async () => {
    const user = userEvent.setup()
    const onAction = vi.fn()
    render(<TestMenu onAction={onAction} />)
    await user.click(screen.getByTestId('menu-trigger'))
    const archive = await screen.findByRole('menuitem', { name: /Archive/ })
    expect(archive).toHaveAttribute('aria-disabled', 'true')
    await user.click(archive)
    expect(onAction).not.toHaveBeenCalled()
  })

  it('moves a radio choice, with a check column', async () => {
    const user = userEvent.setup()
    render(<TestMenu onAction={() => undefined} />)
    await user.click(screen.getByTestId('menu-trigger'))
    const byName = await screen.findByTestId('menu-sort-name')
    expect(byName).toHaveAttribute('role', 'menuitemradio')
    expect(screen.getByTestId('menu-sort-date')).toHaveAttribute('aria-checked', 'true')
    await user.click(byName)
    expect(screen.getByTestId('menu-sort-name')).toHaveAttribute('aria-checked', 'true')
    expect(screen.getByTestId('menu-sort-date')).toHaveAttribute('aria-checked', 'false')
  })

  it('draws the kit surface, rows, eyebrow, separator and danger row', async () => {
    const user = userEvent.setup()
    render(<TestMenu onAction={() => undefined} />)
    await user.click(screen.getByTestId('menu-trigger'))
    const popup = await screen.findByTestId('menu-popup')
    expect(popup).toHaveClass('kit-menu')
    expect(popup.className).toMatch(/motion-popover-in/)
    expect(popup.querySelectorAll('.kit-menu-sep')).toHaveLength(2)
    expect(popup.querySelector('.kit-menu-head')?.textContent).toBe('Edit')
    expect(screen.getByTestId('menu-delete')).toHaveAttribute('data-danger', 'true')
    expect(screen.getByRole('menuitem', { name: /Rename/ }).querySelector('.kit-menu-shortcut')?.textContent).toBe('F2')
  })
})

describe.each(DESIGNS)('the popover in %s', (design) => {
  beforeEach(() => setDesign(design))

  it('moves focus in on open, closes on Escape and returns focus to its trigger', async () => {
    const user = userEvent.setup()
    render(
      <Popover>
        <PopoverTrigger data-testid="pop-trigger">Aspect</PopoverTrigger>
        <PopoverPopup title="Aspect ratio" testId="pop">
          <button type="button">16:9</button>
          <button type="button">1:1</button>
        </PopoverPopup>
      </Popover>
    )
    const trigger = screen.getByTestId('pop-trigger')
    await user.click(trigger)
    const popup = await screen.findByTestId('pop')
    expect(popup).toHaveClass('kit-popover')
    expect(screen.getByRole('dialog', { name: 'Aspect ratio' })).toBe(popup)
    await waitFor(() => expect(popup.contains(document.activeElement)).toBe(true))
    await user.keyboard('{Escape}')
    await waitFor(() => expect(screen.queryByTestId('pop')).toBeNull())
    expect(trigger).toHaveFocus()
  })
})

function DialogHarness({
  dismissible = true,
  initiallyOpen = false
}: {
  dismissible?: boolean
  initiallyOpen?: boolean
}): React.JSX.Element {
  const [open, setOpen] = useState(initiallyOpen)
  return (
    <>
      <button type="button" data-testid="opener" onClick={() => setOpen(true)}>
        Open
      </button>
      <Dialog open={open} onClose={() => setOpen(false)} label="Rename" testId="dlg" dismissible={dismissible}>
        <DialogTitle>Rename</DialogTitle>
        <DialogBody>
          <input aria-label="Name" data-testid="dlg-input" />
        </DialogBody>
        <DialogActions>
          <button type="button" data-testid="dlg-cancel" onClick={() => setOpen(false)}>
            Cancel
          </button>
          <button type="button" data-testid="dlg-save">
            Save
          </button>
        </DialogActions>
      </Dialog>
    </>
  )
}

describe.each(DESIGNS)('the dialog in %s', (design) => {
  beforeEach(() => setDesign(design))

  it('traps Tab inside on the key press and returns focus to the opener on close', async () => {
    const user = userEvent.setup()
    render(<DialogHarness />)
    const opener = screen.getByTestId('opener')
    await user.click(opener)
    const dialog = await screen.findByTestId('dlg')
    expect(dialog).toHaveClass('kit-dialog', 'motion-dialog-in')
    await waitFor(() => expect(screen.getByTestId('dlg-input')).toHaveFocus())

    // Tab and Shift+Tab wrap at the dialog's edges on the key press itself, so nothing
    // outside it takes the focus on the way round, not even Base UI's focus guards beside it.
    const outside: string[] = []
    const record = (event: FocusEvent): void => {
      if (event.target instanceof Element && !dialog.contains(event.target)) outside.push(event.target.outerHTML)
    }
    document.addEventListener('focusin', record, true)
    for (const id of ['dlg-cancel', 'dlg-save', 'dlg-input', 'dlg-cancel', 'dlg-save', 'dlg-input']) {
      await user.tab()
      expect(screen.getByTestId(id)).toHaveFocus()
    }
    for (const id of ['dlg-save', 'dlg-cancel', 'dlg-input', 'dlg-save']) {
      await user.tab({ shift: true })
      expect(screen.getByTestId(id)).toHaveFocus()
    }
    document.removeEventListener('focusin', record, true)
    expect(outside).toEqual([])

    await user.keyboard('{Escape}')
    await waitFor(() => expect(screen.queryByTestId('dlg')).toBeNull())
    await waitFor(() => expect(opener).toHaveFocus())
  })

  it('wraps past a native radio group as one stop, and leaves a Tab a control has taken alone', async () => {
    const user = userEvent.setup()
    render(
      <Dialog open onClose={() => undefined} label="Size" testId="dlg">
        <DialogBody>
          {['small', 'medium', 'large'].map((size) => (
            <label key={size}>
              <input type="radio" name="size" value={size} defaultChecked={size === 'medium'} data-testid={`dlg-${size}`} />
              {size}
            </label>
          ))}
          <textarea
            aria-label="Notes"
            data-testid="dlg-notes"
            onKeyDown={(event) => {
              if (event.key === 'Tab' && event.currentTarget.value === 'indent') {
                event.preventDefault()
              }
            }}
          />
        </DialogBody>
      </Dialog>
    )
    const medium = screen.getByTestId('dlg-medium')
    const notes = screen.getByTestId('dlg-notes')
    await waitFor(() => expect(medium).toHaveFocus())

    // The chosen radio is the group's one stop, at either end of the wrap.
    await user.tab()
    expect(notes).toHaveFocus()
    await user.tab()
    expect(medium).toHaveFocus()
    await user.tab({ shift: true })
    expect(notes).toHaveFocus()

    // A control that takes Tab for itself keeps it: the dialog does not move the focus.
    await user.type(notes, 'indent')
    await user.tab()
    expect(notes).toHaveFocus()
  })

  it('in non-dismissible mode ignores Escape and the backdrop; only its own control closes it', async () => {
    const user = userEvent.setup()
    render(<DialogHarness dismissible={false} />)
    await user.click(screen.getByTestId('opener'))
    const dialog = await screen.findByTestId('dlg')
    expect(dialog).toHaveAttribute('data-dismissible', 'false')
    await user.keyboard('{Escape}')
    fireEvent.click(screen.getByTestId('dlg-backdrop'))
    expect(screen.getByTestId('dlg')).toBeInTheDocument()
    await user.click(screen.getByTestId('dlg-cancel'))
    await waitFor(() => expect(screen.queryByTestId('dlg')).toBeNull())
  })

  it('counts itself in modalDepth while open, and not after close or unmount', async () => {
    const user = userEvent.setup()
    const before = modalDepth()
    const { unmount } = render(<DialogHarness />)
    expect(modalDepth()).toBe(before)
    await user.click(screen.getByTestId('opener'))
    await screen.findByTestId('dlg')
    expect(modalDepth()).toBe(before + 1)
    await user.click(screen.getByTestId('dlg-cancel'))
    await waitFor(() => expect(screen.queryByTestId('dlg')).toBeNull())
    expect(modalDepth()).toBe(before)

    await user.click(screen.getByTestId('opener'))
    await screen.findByTestId('dlg')
    expect(modalDepth()).toBe(before + 1)
    unmount()
    expect(modalDepth()).toBe(before)
  })

  it('takes the design scrim by default and scales it for another barrier opacity', () => {
    expect(scrimColour(40)).toBe('var(--scrim)')
    expect(scrimColour(45)).toContain('from var(--scrim)')
    expect(scrimColour(45)).toContain('1.1250')
    expect(scrimColour(35)).toContain('0.8750')
  })

  it('the confirm pattern focuses Cancel when destructive and reports each choice', async () => {
    const user = userEvent.setup()
    const onConfirm = vi.fn()
    const onCancel = vi.fn()
    const before = modalDepth()
    render(
      <ConfirmDialog
        open
        title="Delete conversation?"
        label="Delete conversation"
        message="This cannot be undone."
        confirmLabel="Delete"
        destructive
        onConfirm={onConfirm}
        onCancel={onCancel}
        testId="confirm"
      />
    )
    expect(modalDepth()).toBe(before + 1)
    await waitFor(() => expect(screen.getByTestId('confirm-cancel')).toHaveFocus())
    expect(screen.getByTestId('confirm-confirm')).toHaveAttribute('data-variant', 'danger-solid')
    await user.click(screen.getByTestId('confirm-confirm'))
    expect(onConfirm).toHaveBeenCalledTimes(1)
    await user.keyboard('{Escape}')
    expect(onCancel).toHaveBeenCalledTimes(1)
  })

  it('the media viewer closes on Escape and on the stage, not on a click on its media', async () => {
    const user = userEvent.setup()
    const onClose = vi.fn()
    const before = modalDepth()
    render(
      <MediaViewer open onClose={onClose} label="Image preview" testId="viewer" zoom={{ minScale: 0.5, maxScale: 5 }}>
        <img alt="generated" data-testid="viewer-image" />
      </MediaViewer>
    )
    expect(modalDepth()).toBe(before + 1)
    expect(screen.getByRole('dialog', { name: 'Image preview' })).toBe(screen.getByTestId('viewer'))
    await user.click(screen.getByTestId('viewer-image'))
    expect(onClose).not.toHaveBeenCalled()
    fireEvent.click(screen.getByTestId('viewer-stage'))
    expect(onClose).toHaveBeenCalledTimes(1)
    await user.keyboard('{Escape}')
    expect(onClose).toHaveBeenCalledTimes(2)
  })

  it('the media viewer zooms on the plain wheel and leaves Ctrl + wheel to the interface size', () => {
    render(
      <MediaViewer open onClose={() => undefined} label="Image preview" testId="viewer" zoom={{ minScale: 0.5, maxScale: 5 }}>
        <img alt="generated" data-testid="viewer-image" />
      </MediaViewer>
    )
    const stage = screen.getByTestId('viewer-stage')
    const transform = (): string => screen.getByTestId('viewer-image').parentElement?.style.transform ?? ''
    expect(transform()).toContain('scale(1)')

    fireEvent.wheel(stage, { deltaY: -120, ctrlKey: true })
    expect(transform()).toContain('scale(1)')

    fireEvent.wheel(stage, { deltaY: -120 })
    expect(transform()).not.toContain('scale(1)')
  })
})

describe.each(DESIGNS)('the drawer in %s', (design) => {
  beforeEach(() => setDesign(design))

  it.each([
    ['left', 'start'],
    ['right', 'end']
  ] as const)('opens on the %s side as the inline %s edge and closes on Escape', async (side, edge) => {
    const user = userEvent.setup()
    const onClose = vi.fn()
    render(
      <Drawer open side={side} width={320} label="History" onClose={onClose}>
        <button type="button">Row</button>
      </Drawer>
    )
    const drawer = screen.getByTestId(`drawer-${side}`)
    expect(drawer).toHaveAttribute('data-side', edge)
    expect(drawer).toHaveClass('kit-drawer', `motion-drawer-${edge}`)
    expect(screen.getByRole('dialog', { name: 'History' })).toBe(drawer)
    await user.keyboard('{Escape}')
    expect(onClose).toHaveBeenCalledTimes(1)
  })
})

describe.each(DESIGNS)('the toast in %s', (design) => {
  beforeEach(() => setDesign(design))

  it('sits at the top, 12px under the title bar, in every design', () => {
    // Signal's placement for both designs.
    expect(TOAST_LAYOUT).toEqual({ placement: 'top', offsetPx: 12, limit: 3 })
    render(<SnackbarHost />)
    const host = screen.getByTestId('snackbar-host')
    expect(host).toHaveAttribute('data-placement', 'top')
    expect(host).toHaveAttribute('role', 'status')
    expect(host.style.getPropertyValue('--toast-offset')).toBe('12px')
  })

  it('shows at most the newest three, then the next one as an older one leaves', () => {
    vi.useFakeTimers()
    render(<SnackbarHost />)
    act(() => {
      showSnackbar('one', 1000)
      showSnackbar('two', 5000)
      showSnackbar('three', 5000)
      showSnackbar('four', 5000)
    })
    const limit = TOAST_LAYOUT.limit
    expect(limit).toBe(3)
    expect(screen.getAllByTestId('snackbar').map((el) => el.textContent)).toEqual(['two', 'three', 'four'])
    expect(useSnackbarStore.getState().entries).toHaveLength(4)

    act(() => {
      vi.advanceTimersByTime(1000)
    })
    act(() => {
      vi.advanceTimersByTime(TOAST_EXIT_MS)
    })
    expect(useSnackbarStore.getState().entries.map((e) => e.message)).toEqual(['two', 'three', 'four'])
  })

  it('plays toast-out after its time, then leaves the queue', () => {
    vi.useFakeTimers()
    render(<SnackbarHost />)
    act(() => showSnackbar('Saved', 4000))
    const toast = screen.getByTestId('snackbar')
    expect(toast).toHaveClass('kit-toast', 'motion-toast-in')
    act(() => {
      vi.advanceTimersByTime(4000)
    })
    expect(screen.getByTestId('snackbar')).toHaveClass('motion-toast-out')
    expect(screen.getByTestId('snackbar')).toHaveAttribute('data-leaving', 'true')
    act(() => {
      vi.advanceTimersByTime(TOAST_EXIT_MS)
    })
    expect(screen.queryByTestId('snackbar')).toBeNull()
    expect(vi.getTimerCount()).toBe(0)
  })

  it('rewrites a keyed toast in place and restarts its clock, beside ordinary ones', () => {
    vi.useFakeTimers()
    render(<SnackbarHost />)
    act(() => {
      showSnackbar('Saved', 4000)
      showSnackbar('Zoom 110%', 1600, undefined, 'ui-zoom')
    })
    act(() => {
      vi.advanceTimersByTime(1500)
    })
    act(() => showSnackbar('Zoom 120%', 1600, undefined, 'ui-zoom'))
    // Still two toasts: the keyed one changed its text and kept its place.
    expect(screen.getAllByTestId('snackbar').map((el) => el.textContent)).toEqual(['Saved', 'Zoom 120%'])

    // Its first clock would have ended here; the restart keeps it up.
    act(() => {
      vi.advanceTimersByTime(1500)
    })
    expect(screen.getAllByTestId('snackbar').map((el) => el.textContent)).toEqual(['Saved', 'Zoom 120%'])
    expect(screen.getAllByTestId('snackbar')[1]).not.toHaveAttribute('data-leaving', 'true')

    // Shown again while it is leaving, it comes back instead of a second one appearing.
    act(() => {
      vi.advanceTimersByTime(100)
    })
    expect(screen.getAllByTestId('snackbar')[1]).toHaveAttribute('data-leaving', 'true')
    act(() => showSnackbar('Zoom 130%', 1600, undefined, 'ui-zoom'))
    expect(screen.getAllByTestId('snackbar').map((el) => el.textContent)).toEqual(['Saved', 'Zoom 130%'])
    expect(screen.getAllByTestId('snackbar')[1]).not.toHaveAttribute('data-leaving', 'true')

    act(() => {
      vi.advanceTimersByTime(1600 + TOAST_EXIT_MS)
    })
    expect(useSnackbarStore.getState().entries.map((e) => e.message)).toEqual([])
    expect(vi.getTimerCount()).toBe(0)

    // A key that is gone starts a new toast.
    act(() => showSnackbar('Zoom 100%', 1600, undefined, 'ui-zoom'))
    expect(screen.getAllByTestId('snackbar')).toHaveLength(1)
  })

  it('keeps its action button, which dismisses the toast and clears its timer', async () => {
    const user = userEvent.setup()
    render(<SnackbarHost />)
    act(() => showSnackbar('Prompt imported', 4000, 'OK'))
    await user.click(screen.getByTestId('snackbar-action'))
    expect(screen.queryByTestId('snackbar')).toBeNull()
    expect(useSnackbarStore.getState().entries).toHaveLength(0)
  })
})

/**
 * Every timer and listener an overlay starts goes when it unmounts, even unmounted while open.
 * The overlay is opened and settled first, the timers and listeners that exist then are the
 * baseline, and after unmounting there must be none left over that the overlay added.
 */
describe.each(DESIGNS)('nothing survives unmounting an open overlay in %s', (design) => {
  beforeEach(() => setDesign(design))

  /**
   * Counts the listeners added to `window` and `document` that are still attached. Listeners
   * on the overlay's own nodes go with the nodes; these two outlive any component.
   */
  function trackListeners(): () => number {
    const live = new Map<string, number>()
    const ids = new WeakMap<object, number>()
    let next = 0
    const listenerId = (listener: EventListenerOrEventListenerObject | null): number => {
      if (listener === null) return -1
      const existing = ids.get(listener)
      if (existing !== undefined) return existing
      ids.set(listener, next)
      next += 1
      return next - 1
    }
    const keyOf = (
      target: EventTarget,
      type: string,
      listener: EventListenerOrEventListenerObject | null,
      options: boolean | EventListenerOptions | undefined
    ): string | null => {
      if (target !== window && target !== document) return null
      const capture = typeof options === 'boolean' ? options : options?.capture === true
      return `${target === window ? 'w' : 'd'}|${type}|${String(capture)}|${listenerId(listener)}`
    }
    // Plain spies call through; their recorded calls and `this` values are tallied on demand.
    const adds = vi.spyOn(EventTarget.prototype, 'addEventListener')
    const removes = vi.spyOn(EventTarget.prototype, 'removeEventListener')
    return () => {
      live.clear()
      adds.mock.calls.forEach(([type, listener, options], index) => {
        const target: unknown = adds.mock.contexts[index]
        const key = target instanceof EventTarget ? keyOf(target, type, listener, options) : null
        if (key !== null) live.set(key, (live.get(key) ?? 0) + 1)
      })
      removes.mock.calls.forEach(([type, listener, options], index) => {
        const target: unknown = removes.mock.contexts[index]
        const key = target instanceof EventTarget ? keyOf(target, type, listener, options) : null
        if (key === null) return
        const count = live.get(key) ?? 0
        if (count <= 1) live.delete(key)
        else live.set(key, count - 1)
      })
      return live.size
    }
  }

  const overlays: ReadonlyArray<readonly [string, () => React.JSX.Element]> = [
    [
      'dialog',
      () => (
        <Dialog open onClose={() => undefined} label="Probe" testId="probe">
          <button type="button">Inside</button>
        </Dialog>
      )
    ],
    [
      'drawer',
      () => (
        <Drawer open side="left" width={300} label="Probe" onClose={() => undefined}>
          <button type="button">Inside</button>
        </Drawer>
      )
    ],
    [
      'media viewer',
      () => (
        <MediaViewer open onClose={() => undefined} label="Probe" zoom>
          <img alt="probe" />
        </MediaViewer>
      )
    ],
    [
      'menu',
      () => (
        <Menu open>
          <MenuTrigger>Probe</MenuTrigger>
          <MenuPopup label="Probe">
            <MenuItem>One</MenuItem>
          </MenuPopup>
        </Menu>
      )
    ],
    [
      'popover',
      () => (
        <Popover open>
          <PopoverTrigger>Probe</PopoverTrigger>
          <PopoverPopup label="Probe">
            <button type="button">Inside</button>
          </PopoverPopup>
        </Popover>
      )
    ],
    ['toast host', () => <SnackbarHost />]
  ]

  it.each(overlays)('%s', async (name, Overlay) => {
    vi.useFakeTimers()
    const liveListeners = trackListeners()
    const timersBefore = vi.getTimerCount()
    const depthBefore = modalDepth()
    const { unmount } = render(<Overlay />)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(50)
    })
    // The tracker sees what an open overlay attaches (Base UI's outside-press and focus
    // listeners), so a zero afterwards means they went, not that nothing was watched.
    if (name !== 'toast host') expect(liveListeners()).toBeGreaterThan(0)
    unmount()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(liveListeners()).toBe(0)
    expect(vi.getTimerCount()).toBe(timersBefore)
    expect(modalDepth()).toBe(depthBefore)
  })
})
