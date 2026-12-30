import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { redactConfig } from '@shared/config'
import { useConfigStore } from '@/stores/config'
import { patchAppearance, revealFrom, THEME_TRANSITION_FALLBACK_MS } from '@/theme/theme-transition'
import { installMockBridge, type MockBridgeState } from './mock-bridge'

/**
 * the `theme-change` motion (`theme/theme-transition.ts`): a View Transition
 * started from JavaScript, so everything `theme/motion.css` cannot guard is proved here:
 * it stands down with no API, a hidden document or reduced motion; the update always runs,
 * exactly once; `data-theme-transition` is owned by the latest transition; and the store's
 * optimistic commit lands inside the callback and survives late replies.
 */

interface FakeTransition {
  /** Runs the update callback, as the browser does once it has the old snapshot. */
  run: () => void
  /** Settles `finished`, as the browser does when the pictures are done. */
  finish: () => void
  /** Rejects `finished`, as the browser does for a transition a later one skipped. */
  skip: () => void
}

let transitions: FakeTransition[]

function stubViewTransitions(): void {
  transitions = []
  const start = vi.fn((callback: () => void) => {
    let done: () => void = () => {}
    let settle: () => void = () => {}
    let fail: (reason: unknown) => void = () => {}
    const updateCallbackDone = new Promise<void>((resolve) => {
      done = resolve
    })
    const finished = new Promise<void>((resolve, reject) => {
      settle = resolve
      fail = reject
    })
    transitions.push({
      run: () => {
        callback()
        done()
      },
      finish: settle,
      skip: () => fail(new DOMException('skipped', 'AbortError'))
    })
    return { updateCallbackDone, finished, ready: Promise.resolve(), skipTransition: () => {} }
  })
  Object.defineProperty(document, 'startViewTransition', { value: start, configurable: true })
}

function stubReducedMotion(matches: boolean): void {
  vi.spyOn(window, 'matchMedia').mockImplementation(
    (query: string) =>
      ({
        matches: matches && query === '(prefers-reduced-motion: reduce)',
        media: query,
        addEventListener: () => {},
        removeEventListener: () => {}
      }) as unknown as MediaQueryList
  )
}

function originAt(left: number, top: number, width: number, height: number): HTMLElement {
  const origin = document.createElement('button')
  document.body.append(origin)
  origin.getBoundingClientRect = () =>
    ({ left, top, width, height, right: left + width, bottom: top + height, x: left, y: top }) as DOMRect
  return origin
}

/** Lets the promise callbacks queued by a settled transition run. */
async function settled(): Promise<void> {
  await Promise.resolve()
  await Promise.resolve()
}

const root = document.documentElement

beforeEach(() => {
  if (typeof window.matchMedia !== 'function') {
    Object.defineProperty(window, 'matchMedia', { value: () => ({ matches: false }), configurable: true })
  }
  stubReducedMotion(false)
})

afterEach(() => {
  vi.useRealTimers()
  vi.restoreAllMocks()
  Reflect.deleteProperty(document, 'startViewTransition')
  delete root.dataset['themeTransition']
  document.body.replaceChildren()
})

describe('revealFrom', () => {
  it('just runs the update where View Transitions do not exist', async () => {
    const update = vi.fn()
    await revealFrom(originAt(10, 10, 20, 20), update)
    expect(update).toHaveBeenCalledTimes(1)
    expect(root.dataset['themeTransition']).toBeUndefined()
  })

  it('stands down under reduced motion and in a hidden document', async () => {
    stubViewTransitions()
    const update = vi.fn()

    stubReducedMotion(true)
    await revealFrom(originAt(10, 10, 20, 20), update)
    expect(update).toHaveBeenCalledTimes(1)

    stubReducedMotion(false)
    vi.spyOn(document, 'visibilityState', 'get').mockReturnValue('hidden')
    await revealFrom(originAt(10, 10, 20, 20), update)
    expect(update).toHaveBeenCalledTimes(2)

    expect(transitions).toHaveLength(0)
    expect(root.dataset['themeTransition']).toBeUndefined()
  })

  it('reveals from the centre of the control, out to the farthest corner', async () => {
    stubViewTransitions()
    Object.defineProperty(window, 'innerWidth', { value: 1000, configurable: true })
    Object.defineProperty(window, 'innerHeight', { value: 600, configurable: true })
    const update = vi.fn()

    const done = revealFrom(originAt(880, 20, 40, 20), update)
    expect(root.dataset['themeTransition']).toBe('reveal')
    expect(root.style.getPropertyValue('--theme-reveal-x')).toBe('900px')
    expect(root.style.getPropertyValue('--theme-reveal-y')).toBe('30px')
    // The farthest corner from (900, 30) is the bottom-left one: hypot(900, 570).
    expect(Number.parseFloat(root.style.getPropertyValue('--theme-reveal-r'))).toBeCloseTo(
      Math.hypot(900, 570),
      3
    )
    // The update waits for the browser's old snapshot.
    expect(update).not.toHaveBeenCalled()

    transitions[0]?.run()
    await done
    expect(update).toHaveBeenCalledTimes(1)
    // The attribute stays while the pictures animate, and goes when they finish.
    expect(root.dataset['themeTransition']).toBe('reveal')
    transitions[0]?.finish()
    await settled()
    expect(root.dataset['themeTransition']).toBeUndefined()
  })

  it('cross-fades when there is no control to grow from', async () => {
    stubViewTransitions()
    const done = revealFrom(null, vi.fn())
    expect(root.dataset['themeTransition']).toBe('fade')
    transitions[0]?.run()
    await done

    const detached = document.createElement('button')
    void revealFrom(detached, vi.fn())
    expect(root.dataset['themeTransition']).toBe('fade')
  })

  it('still runs the update, once, when the browser never calls back', async () => {
    vi.useFakeTimers()
    stubViewTransitions()
    const update = vi.fn()

    const done = revealFrom(originAt(10, 10, 20, 20), update)
    vi.advanceTimersByTime(THEME_TRANSITION_FALLBACK_MS - 1)
    expect(update).not.toHaveBeenCalled()
    vi.advanceTimersByTime(1)
    expect(update).toHaveBeenCalledTimes(1)
    await done

    // A callback that arrives late does not run the update a second time.
    transitions[0]?.run()
    expect(update).toHaveBeenCalledTimes(1)
  })

  it('leaves the attribute to a later transition that took it over', async () => {
    stubViewTransitions()
    void revealFrom(originAt(10, 10, 20, 20), vi.fn())
    void revealFrom(null, vi.fn())
    expect(root.dataset['themeTransition']).toBe('fade')

    // The first one is skipped by the second: its end must not clear the second's attribute.
    transitions[0]?.skip()
    await settled()
    expect(root.dataset['themeTransition']).toBe('fade')

    transitions[1]?.run()
    transitions[1]?.finish()
    await settled()
    expect(root.dataset['themeTransition']).toBeUndefined()
  })
})

describe('patchAppearance', () => {
  let bridge: MockBridgeState

  beforeEach(() => {
    bridge = installMockBridge()
    useConfigStore.setState({ config: redactConfig(bridge.config) })
  })

  it('commits the new look inside the transition, before main is told', async () => {
    stubViewTransitions()
    const patched = vi.mocked(window.api.config.patch)

    const done = patchAppearance({ theme_name: 'forest' }, originAt(10, 10, 20, 20))
    expect(useConfigStore.getState().config?.theme_name).toBe('signature')

    transitions[0]?.run()
    // Applied locally in the callback; the IPC call has not been made yet.
    expect(useConfigStore.getState().config?.theme_name).toBe('forest')
    expect(patched).not.toHaveBeenCalled()

    await done
    expect(patched).toHaveBeenCalledWith({ theme_name: 'forest' })
    expect(bridge.config.theme_name).toBe('forest')
    expect(useConfigStore.getState().config?.theme_name).toBe('forest')
  })

  it('does not flash an earlier choice back when its reply arrives late', async () => {
    const replies: Array<() => void> = []
    vi.mocked(window.api.config.patch).mockImplementation((patch) => {
      Object.assign(bridge.config, patch)
      const reply = redactConfig({ ...bridge.config })
      return new Promise((resolve) => {
        replies.push(() => resolve(reply))
      })
    })

    const first = patchAppearance({ theme_name: 'ocean' }, null)
    const second = patchAppearance({ theme_name: 'rose' }, null)
    await settled()
    expect(useConfigStore.getState().config?.theme_name).toBe('rose')

    // The reply to the first patch says `ocean`; `rose` is still in flight and stays shown.
    replies[0]?.()
    await first
    expect(useConfigStore.getState().config?.theme_name).toBe('rose')
    // So does a broadcast from main carrying the earlier value.
    useConfigStore.getState().replace(redactConfig({ ...bridge.config, theme_name: 'ocean' }))
    expect(useConfigStore.getState().config?.theme_name).toBe('rose')

    replies[1]?.()
    await second
    expect(useConfigStore.getState().config?.theme_name).toBe('rose')
  })

  it('reads the stored config back when main rejects the patch', async () => {
    vi.mocked(window.api.config.patch).mockRejectedValueOnce(new Error('disk full'))

    await expect(patchAppearance({ theme_mode: 'dark' }, null)).rejects.toThrow('disk full')
    expect(useConfigStore.getState().config?.theme_mode).toBe(bridge.config.theme_mode)
  })
})
