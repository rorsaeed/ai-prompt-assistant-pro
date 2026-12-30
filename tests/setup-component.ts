import { configure } from '@testing-library/react'

/**
 * Testing Library's own wait (`findBy…`, `waitFor`) defaults to 1 s, and under the full parallel run
 * that was crossed by renders that take well under a second alone: `global-dialogs`' nav-settings
 * check and `settings-page-gathered`'s agent row each failed a gate on it once during and
 * passed on every rerun. The same reasoning as the component project's 15 s test timeout in
 * `vitest.config.ts`: 5 s still fails a query that will never match, well inside a test's 15 s,
 * without failing the suite on load. No test relies on a query rejecting quickly.
 */
configure({ asyncUtilTimeout: 5_000 })

/**
 * jsdom has no `PointerEvent`. Base UI's buttons (the kit `Select`'s trigger and rows) turn a
 * keyboard Enter into a synthetic click by constructing one, which threw in jsdom. A `MouseEvent`
 * carrying the pointer fields Base UI reads is enough for every test.
 */
if (typeof window !== 'undefined' && typeof window.PointerEvent === 'undefined') {
  class JsdomPointerEvent extends MouseEvent {
    readonly pointerId: number
    readonly pointerType: string
    readonly isPrimary: boolean
    readonly width: number
    readonly height: number
    readonly pressure: number
    constructor(type: string, init: PointerEventInit = {}) {
      super(type, init)
      this.pointerId = init.pointerId ?? 1
      this.pointerType = init.pointerType ?? ''
      this.isPrimary = init.isPrimary ?? true
      this.width = init.width ?? 0
      this.height = init.height ?? 0
      this.pressure = init.pressure ?? 0
    }
  }
  Object.defineProperty(window, 'PointerEvent', { value: JsdomPointerEvent, configurable: true, writable: true })
}
