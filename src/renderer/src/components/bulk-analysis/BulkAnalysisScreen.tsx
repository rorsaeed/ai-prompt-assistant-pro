import { useCallback } from 'react'

import { localEnhancerModelIdOrDefault } from '@shared/local-enhancer'
import { selectedModels, useConfigStore } from '../../stores/config'

import { localEnhancerCatalogIds, useLocalEnhancerStore } from '../../stores/local-enhancer'

import { usePromptStore } from '../../stores/prompts'
import {
  type AnalyzeSpec,
  type BulkAnalysisResultEntry,
  useBulkAnalysisStore
} from '../../stores/bulk-analysis'
import { firstSelectedModel } from './analyze'

import { useLocalEnhancerPreflight } from '../chat/useLocalEnhancerPreflight'
import { EmptyState } from '../ui/feedback'
import { showSnackbar } from '../ui/Snackbar'
import { Button, Checkbox, ProgressBar, TextField } from '../ui/controls'

import {
  FolderOpenIcon,
  PhotoLibraryIcon,
  PlayArrowIcon,
  RefreshIcon,
  StopIcon
} from '../icons'
import { BulkAnalysisResultCard } from './BulkAnalysisResultCard'

import { LOCAL_ENHANCER_PROVIDER_ID } from '@shared/config'
import { resolveStudioProvider } from '../../stores/studio-provider'
import { StudioHeader } from '../studio/StudioParts'
import { StudioProviderNotice } from '../studio/StudioSettingsLink'

/**
 * Port of `BulkAnalysisScreen`, one version
 * in every design.
 *
 * Owns no service of its own in the original either — folder scanning, the
 * per-image request and the optional `.txt` sibling all reuse infrastructure
 * this port already has: `useLocalEnhancerPreflight` (shared verbatim
 * with Chat's pre-flight, `:117-145`), `runStreamingRequest` (`chat/send.ts`),
 * and the `bulkAnalysis` IPC namespace for the filesystem work the renderer
 * cannot do itself.
 *
 * The header carries Browse and Analyze as small buttons; the folder,
 * the count and the option sit on a bordered card, the batch's progress on another, and the
 * results are a grid of horizontal cards.
 */
export function BulkAnalysisScreen(): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  const currentPromptContent = usePromptStore((s) => s.currentPromptContent)

  const folderPath = useBulkAnalysisStore((s) => s.folderPath)
  const detectedImages = useBulkAnalysisStore((s) => s.detectedImages)
  const isScanning = useBulkAnalysisStore((s) => s.isScanning)
  const scannedCount = useBulkAnalysisStore((s) => s.scannedCount)
  const saveToTextFile = useBulkAnalysisStore((s) => s.saveToTextFile)
  const isAnalyzing = useBulkAnalysisStore((s) => s.isAnalyzing)
  const currentIndex = useBulkAnalysisStore((s) => s.currentIndex)
  const totalInBatch = useBulkAnalysisStore((s) => s.totalInBatch)
  const resultsByPath = useBulkAnalysisStore((s) => s.resultsByPath)
  const resultOrder = useBulkAnalysisStore((s) => s.resultOrder)
  const pickFolder = useBulkAnalysisStore((s) => s.pickFolder)
  const setSaveToTextFile = useBulkAnalysisStore((s) => s.setSaveToTextFile)
  const analyzeAll = useBulkAnalysisStore((s) => s.analyzeAll)
  const retryFailed = useBulkAnalysisStore((s) => s.retryFailed)
  const cancelAnalysis = useBulkAnalysisStore((s) => s.cancelAnalysis)

  const { ensureReady, dialogs } = useLocalEnhancerPreflight()

  // The chat provider, or Bulk Analysis's own from Settings while it is available.
  const choice = resolveStudioProvider(config, config?.bulk_analysis_provider_override, 'Bulk Analysis')
  const provider = choice.provider
  const overrideModel = choice.overridden ? choice.model : null

  const results: BulkAnalysisResultEntry[] = resultOrder
    .map((path) => resultsByPath[path])
    .filter((entry): entry is BulkAnalysisResultEntry => entry !== undefined)
  const failedCount = results.filter((entry) => entry.error !== null).length

  /**
   * `_analyzeAll`'s Wan2GP pre-flight (`:117-145`), shared between the two
   * entry points a batch can start from — the full run and a failed-only
   * retry both need it, and both abort the same way when the user declines.
   */
  const runWithPreflight = useCallback(
    async (run: (spec: AnalyzeSpec) => Promise<void>) => {
      // An override names its own model.
      const model = overrideModel ?? firstSelectedModel(useConfigStore.getState().config, provider)
      if (model === null) {
        showSnackbar('Please select at least one model')
        return
      }
      if (provider === LOCAL_ENHANCER_PROVIDER_ID) {
        // Read against MAIN's catalogue in use, so a model it added is the one loaded, never the default.
        const known = localEnhancerCatalogIds(await useLocalEnhancerStore.getState().ensureCatalog())
        const modelId = localEnhancerModelIdOrDefault(overrideModel === null ? selectedModels(config, provider) : [overrideModel], known)
        const ready = await ensureReady(modelId)
        if (!ready) return
      }
      // The Local Enhancer model the pre-flight loaded is the one the requests must start.
      const ownLocalModel = provider === LOCAL_ENHANCER_PROVIDER_ID && overrideModel !== null
      await run({ provider, model, currentPromptContent, ...(ownLocalModel ? { localEnhancerModel: overrideModel } : {}) })
    },
    [config, currentPromptContent, ensureReady, overrideModel, provider]
  )

  const handleAnalyzeAll = useCallback(() => {
    if (detectedImages.length === 0) {
      showSnackbar('No images found in folder')
      return
    }
    void runWithPreflight(analyzeAll)
  }, [analyzeAll, detectedImages.length, runWithPreflight])

  const handleRetryFailed = useCallback(() => {
    void runWithPreflight(retryFailed)
  }, [retryFailed, runWithPreflight])

  const browse = (
    <Button
      key="browse"
      variant="outlined"
      size="sm"
      onClick={() => void pickFolder()}
      data-testid="bulk-analysis-browse"
    >
      <FolderOpenIcon size={16} />
      Browse
    </Button>
  )

  const analyze = (
    <Button
      key="analyze"
      variant="primary"
      size="sm"
      disabled={isAnalyzing || isScanning || detectedImages.length === 0}
      onClick={handleAnalyzeAll}
      data-testid="bulk-analysis-analyze"
    >
      <PlayArrowIcon size={16} />
      Analyze All Images
    </Button>
  )

  return (
    <div className="flex h-full flex-col overflow-hidden" data-testid="bulk-analysis-screen">
      {dialogs}
      <StudioHeader
        testId="bulk-analysis-header"
        title="Bulk Analysis"
        subtitle="Analyze every image in a folder, one at a time, with the current model and prompt."
      >
        {browse}
        {analyze}
      </StudioHeader>
      <StudioProviderNotice notice={choice.notice} testId="bulk-analysis-provider-notice" />

      <div className="bulk-scroll">
        <div className="bulk-page">
          <section className="bulk-panel" aria-label="Folder">
            <span className="bulk-label" aria-hidden="true">
              Folder
            </span>
            <div className="bulk-folder-row">
              <TextField
                readOnly
                aria-label="Folder"
                className="bulk-folder-field"
                value={folderPath ?? ''}
                placeholder="No folder selected"
                data-testid="bulk-analysis-folder-path"
              />
            </div>
            {folderPath !== null ? (
              <p className="bulk-help" role="status" data-testid="bulk-analysis-count">
                {isScanning
                  ? `Scanning… ${scannedCount} files scanned`
                  : `${detectedImages.length} image${detectedImages.length === 1 ? '' : 's'} found`}
              </p>
            ) : null}

            <Checkbox
              checked={saveToTextFile}
              onChange={setSaveToTextFile}
              label={
                <span className="flex flex-col">
                  <span className="bulk-option-title">Save prompts to text file</span>
                  <span className="bulk-help">Saves alongside each image</span>
                </span>
              }
            />
          </section>

          {isAnalyzing ? (
            <section className="bulk-progress" aria-label="Progress" data-testid="bulk-analysis-progress">
              <div className="bulk-progress-head">
                <span className="bulk-progress-text">
                  Analyzing {currentIndex} of {totalInBatch}
                </span>
                <Button variant="danger" size="sm" onClick={cancelAnalysis} data-testid="bulk-analysis-stop">
                  <StopIcon size={14} />
                  Stop
                </Button>
              </div>
              <ProgressBar
                label="Analysis progress"
                value={totalInBatch > 0 ? currentIndex / totalInBatch : 0}
              />
            </section>
          ) : failedCount > 0 ? (
            <div className="bulk-retry">
              <Button variant="outlined" onClick={handleRetryFailed} data-testid="bulk-analysis-retry-failed">
                <RefreshIcon size={16} />
                Retry {failedCount} failed image{failedCount === 1 ? '' : 's'}
              </Button>
            </div>
          ) : null}

          {results.length > 0 ? (
            <div className="bulk-results" role="list" aria-label="Results" data-testid="bulk-analysis-results">
              {results.map((entry, index) => (
                <BulkAnalysisResultCard key={entry.imagePath} index={index + 1} entry={entry} />
              ))}
            </div>
          ) : (
            <EmptyState
              icon={<PhotoLibraryIcon size={40} />}
              title="No results yet"
              subtitle='Select a folder and click "Analyze All Images" to start'
            />
          )}
        </div>
      </div>
    </div>
  )
}
