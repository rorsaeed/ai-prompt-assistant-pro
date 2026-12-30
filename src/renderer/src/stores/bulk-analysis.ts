import { create } from 'zustand'
import { runStreamingRequest } from '../components/chat/send'
import { buildAnalysisMessages } from '../components/bulk-analysis/analyze'
import { showSnackbar } from '../components/ui/Snackbar'

/**
 * Renderer port of `_BulkAnalysisScreenState`.
 *
 * Held above the router — like `image.ts` and the Chat draft/scroll pair in
 * `chat.ts` — because React Router unmounts the route on every tab switch and
 * the original screen keeps `_images`/`_results`/`_errors` in `State` fields
 * that would otherwise vanish. Losing a half-hour batch by clicking another tab
 * is a regression, not parity (results survive a tab switch).
 */

export interface BulkAnalysisResultEntry {
  imagePath: string
  /** The model's answer, or null when this image ended in error. */
  prompt: string | null
  /** Non-null when this image's request failed. */
  error: string | null
}

interface BulkAnalysisState {
  folderPath: string | null
  detectedImages: string[]
  isScanning: boolean
  scannedCount: number
  saveToTextFile: boolean

  isAnalyzing: boolean
  /** 1-based position of the image currently in flight, for `(i+1)/total`. */
  currentIndex: number
  totalInBatch: number
  resultsByPath: Record<string, BulkAnalysisResultEntry>
  /** Processing order, so the grid does not reshuffle on retry. */
  resultOrder: string[]

  pickFolder: () => Promise<void>
  setSaveToTextFile: (value: boolean) => void
  analyzeAll: (spec: AnalyzeSpec) => Promise<void>
  retryFailed: (spec: AnalyzeSpec) => Promise<void>
  cancelAnalysis: () => void
}

export interface AnalyzeSpec {
  provider: string
  model: string
  currentPromptContent: string
  /**
   * The Local Enhancer model Bulk Analysis's own provider chose, which MAIN
   * starts instead of the one selected in the Local Enhancer's settings. Absent otherwise.
   */
  localEnhancerModel?: string
}

/**
 * `_analysisRunId`-equivalent: a batch whose id no longer matches has been
 * superseded by Stop and must neither write a result nor flip `isAnalyzing`
 * back on (the same guard `image.ts`'s `generationRunId` uses).
 */
let analysisRunId = 0
let activeIpcRunId: string | null = null

const INITIAL: Pick<
  BulkAnalysisState,
  | 'folderPath'
  | 'detectedImages'
  | 'isScanning'
  | 'scannedCount'
  | 'saveToTextFile'
  | 'isAnalyzing'
  | 'currentIndex'
  | 'totalInBatch'
  | 'resultsByPath'
  | 'resultOrder'
> = {
  folderPath: null,
  detectedImages: [],
  isScanning: false,
  scannedCount: 0,
  saveToTextFile: false,
  isAnalyzing: false,
  currentIndex: 0,
  totalInBatch: 0,
  resultsByPath: {},
  resultOrder: []
}

export const useBulkAnalysisStore = create<BulkAnalysisState>((set, get) => ({
  ...INITIAL,

  setSaveToTextFile: (value) => set({ saveToTextFile: value }),

  /** `_pickFolder` + `_detectImages` (`:31-40`, `:42-59`). */
  pickFolder: async () => {
    const folderPath = await window.api.bulkAnalysis.pickFolder()
    if (folderPath === null) return

    // A freshly picked folder invalidates any results from the previous one —
    // Dart leaves `_results`/`_errors` untouched here, which mixes two folders'
    // results in the same grid with no way to tell them apart. 
    // a new folder starts clean.
    set({
      ...INITIAL,
      saveToTextFile: get().saveToTextFile,
      folderPath,
      isScanning: true
    })

    const unsubscribe = window.api.bulkAnalysis.onDetectProgress(({ scanned }) => {
      if (get().folderPath !== folderPath) return
      set({ scannedCount: scanned })
    })
    try {
      const { images } = await window.api.bulkAnalysis.detectImages(folderPath)
      if (get().folderPath !== folderPath) return
      set({ detectedImages: images, isScanning: false, scannedCount: images.length })
      showSnackbar(`Found ${images.length} images`)
    } finally {
      unsubscribe()
    }
  },

  analyzeAll: async (spec) => {
    const images = get().detectedImages
    if (images.length === 0) {
      showSnackbar('No images found in folder')
      return
    }
    set({ resultsByPath: {}, resultOrder: [] })
    await runBatch(images, spec, set, get)
  },

  /** Retries only the images whose last attempt ended in error. */
  retryFailed: async (spec) => {
    const { resultsByPath, resultOrder } = get()
    const failed = resultOrder.filter((path) => resultsByPath[path]?.error !== null)
    if (failed.length === 0) return
    await runBatch(failed, spec, set, get)
  },

  /** `_stopAnalysis` (`:186-188`, wired to the Stop button and global Esc). */
  cancelAnalysis: () => {
    if (!get().isAnalyzing) return
    analysisRunId += 1
    const runId = activeIpcRunId
    activeIpcRunId = null
    set({ isAnalyzing: false })
    if (runId !== null) void window.api.providers.cancelChat(runId)
    showSnackbar('Analysis stopped')
  }
}))

/** `_analyzeAll`'s loop (`:191-244`) — strictly sequential, no concurrency. */
async function runBatch(
  images: readonly string[],
  spec: AnalyzeSpec,
  set: (partial: Partial<BulkAnalysisState>) => void,
  get: () => BulkAnalysisState
): Promise<void> {
  if (get().isAnalyzing) return

  analysisRunId += 1
  const runId = analysisRunId
  set({ isAnalyzing: true, currentIndex: 0, totalInBatch: images.length })

  let errorCount = 0
  let cancelled = false

  for (let i = 0; i < images.length; i += 1) {
    if (analysisRunId !== runId) {
      cancelled = true
      break
    }
    const imagePath = images[i]
    if (imagePath === undefined) continue
    set({ currentIndex: i + 1 })

    const messages = buildAnalysisMessages(imagePath, spec.currentPromptContent)
    const ipcRunId = crypto.randomUUID()
    activeIpcRunId = ipcRunId
    let buffer = ''

    const result = await runStreamingRequest({
      runId: ipcRunId,
      provider: spec.provider,
      model: spec.model,
      messages,
      imagePaths: [imagePath],
      videoPaths: null,
      onUpdate: (view) => {
        buffer = view.displayContent
      },
      isCancelled: () => analysisRunId !== runId,
      // `wan2gpGenerationOutputType: 'image'` —
      // hard-coded, unlike Chat which reads the live setting.
      generationOutputType: 'image',
      ...(spec.localEnhancerModel === undefined ? {} : { localEnhancerModel: spec.localEnhancerModel })
    })
    activeIpcRunId = null

    if (analysisRunId !== runId) {
      cancelled = true
      break
    }

    let entry: BulkAnalysisResultEntry
    if (result.ok === 'cancelled') {
      cancelled = true
      break
    } else if (result.ok) {
      try {
        if (get().saveToTextFile) {
          await window.api.bulkAnalysis.saveTextFile(imagePath, buffer)
        }
        entry = { imagePath, prompt: buffer, error: null }
      } catch (cause) {
        errorCount += 1
        entry = {
          imagePath,
          prompt: null,
          error: cause instanceof Error ? cause.message : String(cause)
        }
      }
    } else {
      errorCount += 1
      entry = { imagePath, prompt: null, error: result.error }
    }

    const { resultsByPath, resultOrder } = get()
    set({
      resultsByPath: { ...resultsByPath, [imagePath]: entry },
      resultOrder: resultOrder.includes(imagePath) ? resultOrder : [...resultOrder, imagePath]
    })
  }

  if (analysisRunId === runId) {
    set({ isAnalyzing: false })
    if (cancelled) {
      // `cancelAnalysis` already shows this snackbar when Stop/Esc triggered
      // the cancellation; a batch that finished the last image just as a
      // stale run id caught up needs no message of its own.
    } else if (errorCount === 0) {
      showSnackbar('Analysis complete!')
    } else {
      showSnackbar(`Analysis complete with ${errorCount} error(s)`)
    }
    // MAIN may tell it in a notification while the window is in the background.
    // A kind and an outcome only; a run with no image analysed is a failure, Stop is not told.
    if (!cancelled) {
      const outcome = images.length > 0 && errorCount >= images.length ? 'failure' : 'success'
      void window.api.app.notifyWorkDone({ kind: 'bulk-analysis', outcome }).catch(() => {
        // A notification is never a reason for the run to fail.
      })
    }
  }
}

/** Test-only reset of the module-level run bookkeeping. */
export function resetBulkAnalysisStore(): void {
  analysisRunId = 0
  activeIpcRunId = null
  useBulkAnalysisStore.setState({ ...INITIAL })
}
