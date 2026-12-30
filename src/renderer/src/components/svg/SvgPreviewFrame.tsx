import {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  useState
} from 'react'
import { Spinner } from '../ui/feedback'
import { useResolvedColors, type ResolvedTheme } from '../../theme/ThemeProvider'

/**
 * The isolated renderer for one result's SVG, and the capture endpoint the
 * exports drive.
 *
 * Flutter uses two engines: `flutter_svg` in-process for static results
 * and a WebView2 for animated ones (`:1551`).
 * Electron is Chromium either way, so both land here — risk 2
 * records that the static/animated rendering difference disappears, and that it
 * is unavoidable rather than a choice.
 *
 * What *is* a choice is the sandbox. See `svg-frame.html` for the policy and
 * `@shared/svg-sanitize` for the pass MAIN applies first.
 *
 * The capture protocol replaces the Dart's poll-a-window-global dance
 * (`:709-807`), which existed only because WebView2's `executeScript` cannot
 * await a promise. The **timeouts** it implies are kept: 20 × 300 ms for a PNG
 * (`:824-825`) and 80 × 500 ms for a frame set (`:878-879`), both surfacing as
 * `Capture timed out` (`:806`).
 */

/** `_pollWebView`'s PNG budget — 20 attempts at 300 ms (`:824-825`). */
export const PNG_CAPTURE_TIMEOUT_MS = 6_000
/** `_captureAnimationFrames`' budget — 80 attempts at 500 ms (`:878-879`). */
export const FRAME_CAPTURE_TIMEOUT_MS = 40_000

export interface SvgPreviewHandle {
  /** `_jsStartPngCapture` + its poll. Resolves with base64 PNG, no data prefix. */
  capturePng: () => Promise<string>
  /** `_captureAnimationFrames`. Resolves with one base64 PNG per frame. */
  captureFrames: (frameCount: number) => Promise<string[]>
}

/**
 * Discriminated on `kind`, so the resolver's type follows the reply that is
 * allowed to settle it. A single `resolve: (value: never) => void` needed an
 * `as never` at both settle sites, which meant swapping the two branches would
 * have compiled — and handed `savePng` a comma-joined frame list.
 */
/**
 * The stage a result is drawn on (one stage in every design):
 * the checkerboard vector art sits on, resolved to concrete colours because the frame is a
 * separate document that can read none of the app's custom properties. Signal's: the hover
 * tint in 18px squares over the sunken well. It follows the theme and
 * the mode, and the string is the CSS `background` the frame paints, so a theme switch
 * repaints it too.
 */
export function svgStageBackground(theme: Pick<ResolvedTheme, 'colors'>): string {
  const { colors } = theme
  return `repeating-conic-gradient(${colors['state-hover']} 0 25%, transparent 0 50%) 0 0 / 18px 18px, ${colors['surface-sunken']}`
}

type PendingCapture =
  | { kind: 'png'; resolve: (value: string) => void; reject: (error: Error) => void; timer: number }
  | {
      kind: 'frames'
      resolve: (value: string[]) => void
      reject: (error: Error) => void
      timer: number
    }

export const SvgPreviewFrame = forwardRef<
  SvgPreviewHandle,
  {
    svgContent: string
    mode: 'static' | 'animated'
    /**
     * `widget.backgroundColor` (`:1326`) — `colorScheme.surface` at both call
     * sites in the original. `'stage'` is the active design's checkerboard
     * (`svgStageBackground`) and `'surface'` the plain surface, both resolved
     * against the live palette; anything else is passed through, so a test can
     * pin a colour.
     */
    background: string
    /**
     * `_AnimatedSvgPreviewState._isReady` (`:1422`) gates the animated branch
     * behind a spinner (`:1534-1545`). The static branch has no such gate —
     * `SvgPicture.string`'s `placeholderBuilder` is what covers it there, and it
     * rarely shows.
     */
    showLoadingUntilReady: boolean
    /** 32 for the animated branch, 48 for `placeholderBuilder`'s. */
    loadingSize?: number
    testId?: string
    /** `_errorMsg` (`:1423`) — see the note on the failure branch in the card. */
    onLoadFailed?: () => void
  }
>(function SvgPreviewFrame(
  { svgContent, mode, background, showLoadingUntilReady, loadingSize = 32, testId, onLoadFailed },
  ref
) {
  const frameRef = useRef<HTMLIFrameElement | null>(null)
  const pending = useRef(new Map<string, PendingCapture>())
  const readyRef = useRef(false)
  const [ready, setReady] = useState(false)

  /**
   * The frame is a separate document and inherits none of the app's custom
   * properties, so a custom-property reference means nothing inside it — and an
   * iframe whose document sets no background paints the UA's white canvas,
   * which is exactly what showed through on a dark theme.
   *
   * `_initWebView` has the same problem and solves it the same way: it resolves
   * `widget.backgroundColor` to a literal `#rrggbb` before interpolating it into
   * the HTML. The resolved palette is
   * read straight from the theme here rather than parsed back out of CSS, and
   * it re-resolves whenever the design, the palette or the mode changes.
   */
  const theme = useResolvedColors()
  const resolvedBackground =
    background === 'stage'
      ? svgStageBackground(theme)
      : background === 'surface'
        ? theme.colors.surface
        : background

  const send = useCallback((message: Record<string, unknown>): boolean => {
    const target = frameRef.current?.contentWindow
    if (target === null || target === undefined) return false
    target.postMessage(message, '*')
    return true
  }, [])

  const pushContent = useCallback(() => {
    send({ type: 'apa-svg:render', svg: svgContent, mode, background: resolvedBackground })
  }, [resolvedBackground, mode, send, svgContent])

  /**
   * The listener below must not be torn down and rebuilt when the content or
   * the palette changes: a capture can be in flight for up to 40 s, and
   * re-running the effect used to clear its timer and drop it from the map, so
   * the frame's eventual reply matched nothing and the promise never settled —
   * leaving `runExport`'s `finally` unreached and the export menu disabled for
   * the life of the card. The latest push lives in a ref instead.
   */
  const pushContentRef = useRef(pushContent)
  pushContentRef.current = pushContent

  /** Set while a re-render is owed to a capture that is still running. */
  const deferredPush = useRef(false)

  /**
   * A render owed to a palette or content change was held back so it could not
   * reset the animation and detach the nodes a capture was walking. Released
   * once the last capture leaves the map — by its reply or by its timeout.
   */
  const releaseDeferredPush = useCallback((): void => {
    if (deferredPush.current && pending.current.size === 0) {
      deferredPush.current = false
      if (readyRef.current) pushContentRef.current()
    }
  }, [])

  useEffect(() => {
    const inFlight = pending.current
    const onMessage = (event: MessageEvent): void => {
      // The frame runs in an opaque origin, so its replies carry no usable
      // origin. Identity is established by the source window instead.
      if (event.source !== frameRef.current?.contentWindow) return
      const data: unknown = event.data
      if (typeof data !== 'object' || data === null) return
      const payload = data as Record<string, unknown>

      if (payload['type'] === 'apa-svg:boot') {
        pushContentRef.current()
        return
      }
      if (payload['type'] === 'apa-svg:ready') {
        readyRef.current = true
        setReady(true)
        return
      }

      const id = payload['id']
      if (typeof id !== 'string') return
      const entry = pending.current.get(id)
      if (entry === undefined) return
      pending.current.delete(id)
      window.clearTimeout(entry.timer)

      if (payload['type'] === 'apa-svg:error') {
        entry.reject(new Error(String(payload['message'])))
      } else if (payload['type'] === 'apa-svg:png' && entry.kind === 'png') {
        entry.resolve(String(payload['data']))
      } else if (payload['type'] === 'apa-svg:frames' && entry.kind === 'frames') {
        const frames = payload['frames']
        // `if (result is! List || result.isEmpty)` (`:881-883`).
        if (!Array.isArray(frames) || frames.length === 0) {
          entry.reject(new Error('No frames returned from capture script'))
        } else {
          entry.resolve(frames.filter((f): f is string => typeof f === 'string'))
        }
      } else {
        // A reply of the wrong shape for its id would otherwise strand the
        // promise, since the entry has already left the map.
        entry.reject(new Error('Unexpected capture reply'))
      }

      releaseDeferredPush()
    }

    window.addEventListener('message', onMessage)
    return () => {
      window.removeEventListener('message', onMessage)
      // Rejected, not dropped: the caller's `finally` has to run, or the export
      // spinner never clears.
      for (const entry of inFlight.values()) {
        window.clearTimeout(entry.timer)
        entry.reject(new Error('Preview closed before the capture finished'))
      }
      inFlight.clear()
    }
  }, [releaseDeferredPush])

  // A content change re-renders in place, the way `loadStringContent` does.
  useEffect(() => {
    if (!readyRef.current) return
    if (pending.current.size > 0) {
      deferredPush.current = true
      return
    }
    pushContent()
  }, [pushContent])

  /**
   * Registers one pending capture and posts its request. `build` ties the
   * resolver's type to the `kind`, so the entry that lands in the map can only
   * be settled by the matching reply.
   */
  const request = useCallback(
    <T,>(
      message: Record<string, unknown>,
      timeoutMs: number,
      build: (resolve: (value: T) => void, reject: (error: Error) => void, timer: number) => PendingCapture
    ): Promise<T> => {
      // `if (_animatedController == null) throw Exception('WebView not ready')`
      // (`:870-872`).
      if (!readyRef.current) return Promise.reject(new Error('WebView not ready'))
      return new Promise<T>((resolve, reject) => {
        const id = crypto.randomUUID()
        const timer = window.setTimeout(() => {
          pending.current.delete(id)
          reject(new Error('Capture timed out'))
          releaseDeferredPush()
        }, timeoutMs)
        pending.current.set(id, build(resolve, reject, timer))
        if (!send({ ...message, id })) {
          pending.current.delete(id)
          window.clearTimeout(timer)
          reject(new Error('WebView not ready'))
        }
      })
    },
    [releaseDeferredPush, send]
  )

  useImperativeHandle(
    ref,
    (): SvgPreviewHandle => ({
      capturePng: () =>
        request<string>(
          { type: 'apa-svg:capture-png' },
          PNG_CAPTURE_TIMEOUT_MS,
          (resolve, reject, timer) => ({ kind: 'png', resolve, reject, timer })
        ),
      captureFrames: (frameCount) =>
        request<string[]>(
          { type: 'apa-svg:capture-frames', frameCount },
          FRAME_CAPTURE_TIMEOUT_MS,
          (resolve, reject, timer) => ({ kind: 'frames', resolve, reject, timer })
        )
    }),
    [request]
  )

  return (
    <div className="relative h-full w-full">
      <iframe
        ref={frameRef}
        // `sandbox` without `allow-same-origin` puts the document in an opaque
        // origin: no access to this document, its storage or its cookies.
        sandbox="allow-scripts"
        referrerPolicy="no-referrer"
        src="./svg-frame.html"
        title={mode === 'animated' ? 'Animated SVG preview' : 'SVG preview'}
        data-testid={testId}
        className="h-full w-full border-0"
        style={{ background: resolvedBackground, display: 'block' }}
        onLoad={pushContent}
        onError={onLoadFailed}
      />
      {showLoadingUntilReady && !ready ? (
        <div
          className="absolute inset-0 flex items-center justify-center"
          style={{ background: resolvedBackground }}
          data-testid="svg-preview-loading"
        >
          {/* Animated: `SizedBox(32×32, CircularProgressIndicator(strokeWidth: 2))`
              (`:1538-1541`). Static: `SvgPicture.string`'s `placeholderBuilder`,
              which is 48×48 at the same stroke (`:1098-1105`). */}
          <Spinner size={loadingSize} />
        </div>
      ) : null}
    </div>
  )
})
