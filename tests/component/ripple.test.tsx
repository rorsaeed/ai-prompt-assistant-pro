import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fireEvent, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DESIGN_STYLES } from '@shared/config'
import { RippleButton, RippleSurface } from '@/components/Ripple'

/**
 * `RippleButton` and `RippleSurface` keep their API but no longer splash.
 * They render the active design's `hover` state layer and `press` scale (the motion-hover
 * and motion-press presets of theme/motion.css), and mark a press with `data-pressed` so it
 * can be seen from React and from here. The old splash kept a 400 ms timer per press, which
 * fired after unmount when a press closed its own dialog; the feedback now keeps no timer
 * at all, so nothing can outlive the host.
 */

const MOTION_CSS = readFileSync(join('src', 'renderer', 'src', 'theme', 'motion.css'), 'utf8').replace(
  /\r\n/g,
  '\n'
)

/**
 * The motion tokens a design gets: the declarations of `html[data-design] { ... }` in
 * motion.css. Motion is Workbench's in every design, so there is one block and
 * no design has a block of its own.
 */
function designBlock(design: string): Map<string, string> {
  expect(MOTION_CSS).not.toContain(`html[data-design='${design}']`)
  const body = /html\[data-design\] \{([^}]*)\}/.exec(MOTION_CSS)?.[1] ?? ''
  return new Map(
    [...body.replace(/\/\*[\s\S]*?\*\//g, '').matchAll(/(--[a-z0-9-]+)\s*:\s*([^;]+);/g)].map(([, n, v]) => [
      n!,
      v!.trim()
    ])
  )
}

/**
 * jsdom's `PointerEvent` may not carry `button` through `fireEvent.pointerDown`'s init
 * dict; a `MouseEvent` typed `pointerdown` reaches React's `onPointerDown` with it.
 */
function pointer(target: Element, type: 'pointerdown' | 'pointerup' | 'pointerleave' | 'pointercancel'): void {
  // React derives onPointerLeave from pointerout, which fireEvent.pointerLeave also sends.
  if (type === 'pointerleave') fireEvent.pointerLeave(target)
  else fireEvent(target, new MouseEvent(type, { button: 0, bubbles: true }))
}

describe.each(DESIGN_STYLES)('the shared hover and press feedback in %s', (design) => {
  beforeEach(() => {
    document.documentElement.dataset.design = design
    vi.useFakeTimers()
  })
  afterEach(() => {
    vi.useRealTimers()
    delete document.documentElement.dataset.design
  })

  it("takes Workbench's press scale and hover layer in that design", () => {
    const tokens = designBlock(design)
    // A button and a card both shrink while pressed, and the hover is a state layer.
    expect(tokens.get('--press-scale-button')).toBe('0.97')
    expect(tokens.get('--press-scale-card')).toBe('0.98')
    expect(tokens.get('--hover-dur')).toBe('var(--dur-2)')
    expect(MOTION_CSS).toContain('background-color: var(--state-hover);')
    expect(MOTION_CSS).toContain('background-color: var(--state-active);')
  })

  it('renders the presets, not a splash', () => {
    const view = render(
      <>
        <RippleButton>Press</RippleButton>
        <RippleSurface data-testid="row">Row</RippleSurface>
      </>
    )
    const button = view.getByRole('button')
    const row = view.getByTestId('row')
    expect(button.className.split(' ')).toEqual(expect.arrayContaining(['ripple-host', 'motion-hover', 'motion-press']))
    expect(row.className.split(' ')).toEqual(
      expect.arrayContaining(['ripple-host', 'motion-hover', 'motion-press', 'motion-press-card'])
    )
    pointer(button, 'pointerdown')
    pointer(row, 'pointerdown')
    expect(view.container.querySelectorAll('.ripple-splash')).toHaveLength(0)
    expect(button.childNodes).toHaveLength(1)
    expect(row.childNodes).toHaveLength(1)
  })

  it('shows the press while the pointer is down and clears it on release, leave and cancel', () => {
    const view = render(<RippleButton>Press</RippleButton>)
    const button = view.getByRole('button')
    expect(button).not.toHaveAttribute('data-pressed')

    pointer(button, 'pointerdown')
    expect(button).toHaveAttribute('data-pressed', 'true')
    pointer(button, 'pointerup')
    expect(button).not.toHaveAttribute('data-pressed')

    pointer(button, 'pointerdown')
    pointer(button, 'pointerleave')
    expect(button).not.toHaveAttribute('data-pressed')

    pointer(button, 'pointerdown')
    pointer(button, 'pointercancel')
    expect(button).not.toHaveAttribute('data-pressed')

    pointer(button, 'pointerdown')
    fireEvent.blur(button)
    expect(button).not.toHaveAttribute('data-pressed')
    // The press schedules nothing.
    expect(vi.getTimerCount()).toBe(0)
  })

  it('shows a keyboard press on a surface until the key is released', () => {
    const view = render(
      <RippleSurface data-testid="row" role="button" tabIndex={0}>
        Row
      </RippleSurface>
    )
    const row = view.getByTestId('row')
    fireEvent.keyDown(row, { key: 'Enter' })
    expect(row).toHaveAttribute('data-pressed', 'true')
    fireEvent.keyUp(row, { key: 'Enter' })
    expect(row).not.toHaveAttribute('data-pressed')
    fireEvent.keyDown(row, { key: ' ' })
    expect(row).toHaveAttribute('data-pressed', 'true')
    fireEvent.keyUp(row, { key: ' ' })
    expect(row).not.toHaveAttribute('data-pressed')
    fireEvent.keyDown(row, { key: 'a' })
    expect(row).not.toHaveAttribute('data-pressed')
  })

  it("still runs the caller's own handlers", () => {
    const onPointerDown = vi.fn()
    const onPointerUp = vi.fn()
    const onKeyDown = vi.fn()
    const onBlur = vi.fn()
    const onClick = vi.fn()
    const view = render(
      <RippleButton onPointerDown={onPointerDown} onPointerUp={onPointerUp} onKeyDown={onKeyDown} onBlur={onBlur} onClick={onClick}>
        Press
      </RippleButton>
    )
    const button = view.getByRole('button')
    pointer(button, 'pointerdown')
    pointer(button, 'pointerup')
    fireEvent.click(button)
    fireEvent.keyDown(button, { key: 'Enter' })
    fireEvent.blur(button)
    expect(onPointerDown).toHaveBeenCalledTimes(1)
    expect(onPointerUp).toHaveBeenCalledTimes(1)
    expect(onClick).toHaveBeenCalledTimes(1)
    expect(onKeyDown).toHaveBeenCalledTimes(1)
    expect(onBlur).toHaveBeenCalledTimes(1)
  })

  it('shows no press while disabled, and drops a press when the control is disabled', () => {
    const view = render(<RippleSurface data-testid="row">Row</RippleSurface>)
    const row = view.getByTestId('row')
    pointer(row, 'pointerdown')
    expect(row).toHaveAttribute('data-pressed', 'true')

    view.rerender(
      <RippleSurface data-testid="row" disabled>
        Row
      </RippleSurface>
    )
    expect(row).not.toHaveAttribute('data-pressed')
    expect(row).toHaveAttribute('data-disabled', 'true')
    pointer(row, 'pointerdown')
    fireEvent.keyDown(row, { key: 'Enter' })
    expect(row).not.toHaveAttribute('data-pressed')

    view.rerender(<RippleSurface data-testid="row">Row</RippleSurface>)
    expect(row).not.toHaveAttribute('data-pressed')
    expect(row).not.toHaveAttribute('data-disabled')
  })

  it('leaves nothing behind when a pressed host unmounts', () => {
    const errors = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    try {
      const view = render(
        <>
          <RippleButton>Press</RippleButton>
          <RippleSurface data-testid="row">Row</RippleSurface>
        </>
      )
      pointer(view.getByRole('button'), 'pointerdown')
      pointer(view.getByTestId('row'), 'pointerdown')
      expect(vi.getTimerCount()).toBe(0)

      view.unmount()
      expect(view.container.childNodes).toHaveLength(0)
      expect(vi.getTimerCount()).toBe(0)
      vi.runAllTimers()
      expect(errors).not.toHaveBeenCalled()
    } finally {
      errors.mockRestore()
    }
  })
})
