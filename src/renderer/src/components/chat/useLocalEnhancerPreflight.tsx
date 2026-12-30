import { useCallback, useRef, useState, type ReactNode } from 'react'
import { isLocalEnhancerOwnFileId } from '@shared/local-enhancer-own-files'

import {
  LocalEnhancerDownloadDialog,
  LocalEnhancerInstallDialog
} from '../dialogs/LocalEnhancerRuntimeDialogs'

/**
 * `_sendMessage`'s Local Enhancer pre-flight, which
 * Bulk Analysis repeats verbatim.
 *
 *   1. no llama.cpp runtime  → the install dialog; `false` aborts the send
 *   2. no server, or the wrong model loaded → the download dialog, opened with
 *      `skipConfirm` when the weights are already on disk; `false` aborts
 *   3. both ready → nothing is shown at all
 *
 * One of the user's own files has nothing to download, so it never reaches the confirm phase: the dialog
 * starts it at once (`skipConfirm`), and a file gone or changed since it was listed ends there in the app's sentence,
 * before the send, rather than as the server's error after it.
 *
 * Flutter's `showDialog` is an awaitable that returns the dialog's result. React
 * has no equivalent, so `ensureReady` parks a resolver and the rendered dialog
 * settles it — which keeps the call site reading exactly like the Dart.
 */

interface PreflightState {
  kind: 'install' | 'download'
  modelId: string
  skipConfirm: boolean
}

export interface LocalEnhancerPreflight {
  /** Resolves true when the runtime is ready to take a request. */
  ensureReady: (modelId: string) => Promise<boolean>
  /** Render this once, anywhere inside the screen. */
  dialogs: ReactNode
}

export function useLocalEnhancerPreflight(): LocalEnhancerPreflight {
  const [pending, setPending] = useState<PreflightState | null>(null)
  const resolver = useRef<((ready: boolean) => void) | null>(null)

  const ask = useCallback((next: PreflightState): Promise<boolean> => {
    return new Promise<boolean>((resolve) => {
      resolver.current = resolve
      setPending(next)
    })
  }, [])

  const settle = useCallback((ready: boolean) => {
    const resolve = resolver.current
    resolver.current = null
    setPending(null)
    resolve?.(ready)
  }, [])

  const ensureReady = useCallback(
    async (modelId: string): Promise<boolean> => {
      const state = await window.api.localEnhancer.installState()
      const status = await window.api.localEnhancer.status()

      if (!state.llamaCppInstalled) {
        const installed = await ask({ kind: 'install', modelId, skipConfirm: false })
        if (!installed) return false
      }

      const running =
        status.state === 'running' &&
        status.serverBaseUrl !== null &&
        status.loadedModelId === modelId
      if (running) return true

      // `skipConfirm: runtime.isModelDownloaded(modelId)` — nothing to confirm
      // when the weights are already on disk and only the server must start.
      if (isLocalEnhancerOwnFileId(modelId)) return ask({ kind: 'download', modelId, skipConfirm: true })
      const fresh = await window.api.localEnhancer.installState()
      return ask({
        kind: 'download',
        modelId,
        skipConfirm: fresh.downloadedModelIds.includes(modelId)
      })
    },
    [ask]
  )

  const dialogs = (
    <>
      <LocalEnhancerInstallDialog
        open={pending?.kind === 'install'}
        onResult={settle}
      />
      {pending?.kind === 'download' ? (
        <LocalEnhancerDownloadDialog
          open
          modelId={pending.modelId}
          skipConfirm={pending.skipConfirm}
          onResult={settle}
        />
      ) : null}
    </>
  )

  return { ensureReady, dialogs }
}
