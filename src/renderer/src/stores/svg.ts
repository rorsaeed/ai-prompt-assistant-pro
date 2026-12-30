import { create } from 'zustand'
import { showSnackbar } from '../components/ui/Snackbar'

/**
 * Renderer port of `_SvgGenerationScreenState`'s fields
 * and `_generateSvg` / `_cancelSvgGeneration`
 * (`:117-230`).
 *
 * SVG Studio has no provider of its own — it is the one studio whose state lives
 * entirely in the `State` object, which is exactly why the shell reaches it
 * through `SvgGenerationScreenController` (`:20-33`, and the comment at
 * `:27-29`). Holding it in a store here serves the same purpose: the shell's Esc
 * handler and the drop router both need it without the route being mounted.
 *
 * `wantKeepAlive => true` (`:59`) means the screen — and therefore `_results`,
 * the prompt and the reference image — survives a tab switch in the original
 * too. That makes this store's persistence *parity*, not the deliberate
 * behaviour change W3-3 and W4-5 record for the other two studios.
 */

export interface SvgResult {
  id: string
  svgContent: string
  prompt: string
  isAnimated: boolean
}

interface SvgState {
  prompt: string
  isAnimated: boolean
  isGenerating: boolean
  referenceImagePath: string | null
  results: SvgResult[]

  setPrompt: (prompt: string) => void
  setAnimated: (isAnimated: boolean) => void
  setReferenceImagePath: (path: string | null) => void

  cancelGeneration: () => void
  /**
   * Resolves `true` only when a result was appended. The Dart scrolls inside
   * the success path (`:191-200`); a promise that never rejects made the
   * caller's `.then(scrollToBottom)` animate on a failed or cancelled run too.
   */
  generateSvg: (spec: { provider: string; model: string }) => Promise<boolean>
}

/**
 * `_svgGenerationRunId` (`:51`). `_cancelSvgGeneration` increments it *without*
 * starting a run, which permanently invalidates whatever is in flight — the
 * counter is the whole staleness primitive and is reproduced as such.
 */
let generationRunId = 0
let activeIpcRunId: string | null = null

/** `_isImagePath`. */
export function isSvgReferencePath(path: string): boolean {
  const ext = path.split('.').pop()?.toLowerCase() ?? ''
  return ['png', 'jpg', 'jpeg', 'webp'].includes(ext)
}

/**
 * The export filename shape, shared by all five save actions
 * (`:638-639`, `:835-836`, `:900-901`, `:945-946`, `:1022-1023`).
 *
 * Every non-alphanumeric character becomes its own `_` — runs are **not**
 * collapsed — and `toLowerCase` runs after the replace. There is no length
 * cap, so a long prompt yields a name the OS dialog will reject (WIDGET-SPEC
 * D7). Reproduced exactly.
 */
export function svgExportFileName(prompt: string, extension: string, now: number): string {
  return `svg_${prompt.replace(/[^a-zA-Z0-9]/g, '_').toLowerCase()}_${now}.${extension}`
}

export const useSvgStore = create<SvgState>((set, get) => ({
  prompt: '',
  isAnimated: false,
  isGenerating: false,
  referenceImagePath: null,
  results: [],

  setPrompt: (prompt) => set({ prompt }),
  setAnimated: (isAnimated) => set({ isAnimated }),
  setReferenceImagePath: (referenceImagePath) => set({ referenceImagePath }),

  /** `_cancelSvgGeneration` (`:222-230`). */
  cancelGeneration: () => {
    generationRunId += 1
    const runId = activeIpcRunId
    activeIpcRunId = null
    set({ isGenerating: false })
    if (runId !== null) void window.api.svgGeneration.cancel(runId)
  },

  /**
   * `_generateSvg`'s body from `:158` on. The guards at `:119-154` live in the
   * screen, because each one shows its own snackbar and returns before any of
   * this happens.
   */
  generateSvg: async ({ provider, model }) => {
    const state = get()
    const prompt = state.prompt.trim()

    const runId = (generationRunId += 1)
    set({ isGenerating: true })

    const ipcRunId = crypto.randomUUID()
    activeIpcRunId = ipcRunId

    try {
      const { svgContent } = await window.api.svgGeneration.generate({
        runId: ipcRunId,
        provider,
        model,
        // The prompt *sent to the model* and the prompt *stored for display*
        // have different fallbacks (`:171` vs `:181`). Both are preserved.
        prompt: prompt.length > 0 ? prompt : 'Recreate this image as an SVG',
        isAnimated: state.isAnimated,
        referenceImagePath: state.referenceImagePath
      })

      // `if (service.isCancelled || runId != _svgGenerationRunId) return;` (`:176`).
      if (generationRunId !== runId) return false

      set((s) => ({
        results: [
          ...s.results,
          {
            id: crypto.randomUUID(),
            svgContent,
            prompt: prompt.length > 0 ? prompt : 'Image reference',
            // DEFECT (WIDGET-SPEC D4): `_isAnimated` is read at **completion**
            // time (`:182`), not at the dispatch above (`:173`), and the
            // segmented button is never disabled while generating. Flipping the
            // toggle mid-flight therefore tags a static generation as animated
            // and renders it in the preview frame. Reproduced, not fixed.
            isAnimated: s.isAnimated
          }
        ]
      }))

      // Three separate commits for one completion, as at `:178`, `:186-189`.
      // Both frameworks coalesce them into a single frame, so no intermediate
      // paint is observable in either — the structure is kept so a future edit
      // drifts the same way.
      set({ prompt: '' })
      set({ referenceImagePath: null })
      // The scroll is inside the success path in the Dart (`:191-200`).
      return true
    } catch (cause) {
      // A cancelled run is dropped silently, exactly as
      // `GenerationCancellation.isCancel(e)` does at `:202-204`.
      if (generationRunId !== runId) return false
      showSnackbar(
        `Failed to generate SVG: ${cause instanceof Error ? cause.message : String(cause)}`
      )
      return false
    } finally {
      // `if (runId == _svgGenerationRunId)` (`:215-217`) — a superseded run must
      // not clear the flag a newer one set.
      if (generationRunId === runId) {
        activeIpcRunId = null
        set({ isGenerating: false })
      }
    }
  }
}))

/** Test-only reset of the module-level run bookkeeping. */
export function resetSvgStore(): void {
  generationRunId = 0
  activeIpcRunId = null
  useSvgStore.setState({
    prompt: '',
    isAnimated: false,
    isGenerating: false,
    referenceImagePath: null,
    results: []
  })
}
