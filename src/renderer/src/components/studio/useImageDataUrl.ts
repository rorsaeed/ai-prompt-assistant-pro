import { useEffect, useState } from 'react'

/**
 * Reads an image off disk as a `data:` URL.
 *
 * Flutter renders `Image.file(File(path))` directly. The renderer here has no
 * filesystem access and the CSP blocks `file://`, so previews cross the bridge
 * as bytes — decision W1-5, reused rather than reopened.
 */
export function useImageDataUrl(path: string | null): string | null {
  return useImageDataUrlState(path).url
}

/**
 * The same read, telling a failed one apart from one still pending, so a viewer can say the
 * image is unavailable instead of showing a spinner that never stops.
 */
export function useImageDataUrlState(path: string | null): { url: string | null; failed: boolean } {
  const [state, setState] = useState<{ url: string | null; failed: boolean }>({ url: null, failed: false })

  useEffect(() => {
    if (path === null) {
      setState({ url: null, failed: false })
      return
    }
    setState((current) => (current.failed ? { url: null, failed: false } : current))
    let cancelled = false
    void window.api.files
      .readImageAsDataUrl(path)
      .then((url) => {
        if (!cancelled) setState({ url, failed: false })
      })
      // A deleted or unreadable file must leave the caller's own fallback
      // showing — `Image.file`'s `errorBuilder` — not become an unhandled
      // rejection with a preview stuck on `null` and nothing in the log.
      .catch(() => {
        if (!cancelled) setState({ url: null, failed: true })
      })
    return () => {
      cancelled = true
    }
  }, [path])

  return state
}
