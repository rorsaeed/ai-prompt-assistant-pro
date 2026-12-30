import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { AppTabs } from '@shared/app-tabs'
import { DESIGN_STYLES, type DesignStyle } from '@shared/config'
import type { ChatEvent, ChatStartRequest } from '@shared/ipc'
import { App } from '@/App'
import { useSnackbarStore } from '@/components/ui/Snackbar'
import { useConfigStore } from '@/stores/config'
import { resetBulkAnalysisStore, useBulkAnalysisStore } from '@/stores/bulk-analysis'
import { usePromptStore } from '@/stores/prompts'
import { LAYOUT, useShellStore } from '@/stores/shell'
import { installMockBridge, type MockBridgeState } from './mock-bridge'

/**
 * Bulk Analysis: the store's batch loop against a fully controllable fake
 * provider (strict sequential ordering, mid-batch cancellation, a failing
 * image that does not abort the batch, and retry-only-failures), plus a
 * rendered-screen pass proving the tab, the folder pick and the results grid
 * are wired end to end.
 */

let bridge: MockBridgeState

function resetStores(): void {
  useConfigStore.setState({ config: null })
  resetBulkAnalysisStore()
  usePromptStore.setState({
    initialized: false,
    allPrompts: {},
    customPromptNames: new Set(),
    favoritePromptNames: new Set(),
    recentPromptNames: [],
    currentPromptContent: ''
  })
  useSnackbarStore.setState({ entries: [] })
  useShellStore.setState({
    selectedIndex: AppTabs.bulkAnalysis,
    settingsCollapsed: true,
    settingsWidth: LAYOUT.sidebarWidth,
    historyVisible: true,
    historyWidth: LAYOUT.historyPanelWidth,
    layoutSeeded: false,
    narrowHistoryOpen: false,
    narrowSettingsOpen: false
  })
}

beforeEach(() => {
  resetStores()
  bridge = installMockBridge()
  bridge.config.api_provider = 'Free'
  bridge.config.providers['Free']!.selected_models = ['text-model']
})

/**
 * `installMockBridge`'s `providers` mock scripts one fixed response for every
 * `startChat` call, which cannot tell Bulk Analysis's images apart. The store
 * tests below need per-image control — one image succeeds, the next errors,
 * cancellation lands mid-request — so they replace `startChat`/`onChatEvent`/
 * `cancelChat` with a fake that records every request and lets the test decide
 * each one's outcome individually.
 */
function installControllableChat(): {
  calls: ChatStartRequest[]
  cancelledRunIds: string[]
  respond: (runId: string, outcome: { kind: 'success'; text: string } | { kind: 'error'; message: string }) => void
} {
  const listeners = new Set<(event: ChatEvent) => void>()
  const calls: ChatStartRequest[] = []
  const cancelledRunIds: string[] = []

  // The bridge's namespaces are declared `as const` (an intentional readonly
  // allow-list, ), so a direct property assignment does not
  // typecheck. `Object.assign` replaces the same three methods at runtime
  // without fighting that guarantee.
  Object.assign(window.api.providers, {
    startChat: vi.fn(async (request: ChatStartRequest) => {
      calls.push(request)
    }),
    cancelChat: vi.fn(async (runId: string) => {
      cancelledRunIds.push(runId)
      for (const listener of listeners) listener({ kind: 'cancelled', runId })
    }),
    onChatEvent: vi.fn((listener: (event: ChatEvent) => void) => {
      listeners.add(listener)
      return () => listeners.delete(listener)
    })
  })

  return {
    calls,
    cancelledRunIds,
    respond: (runId, outcome) => {
      if (outcome.kind === 'success') {
        for (const listener of listeners) listener({ kind: 'chunk', runId, text: outcome.text })
        for (const listener of listeners) listener({ kind: 'done', runId })
      } else {
        for (const listener of listeners) listener({ kind: 'error', runId, message: outcome.message })
      }
    }
  }
}

describe('telling MAIN a run finished, for a notification', () => {
  const spec = { provider: 'Free', model: 'text-model', currentPromptContent: 'PROMPT-SENTINEL system' }

  it('reports a run with an image analysed as a success: the kind and the outcome, never text', async () => {
    const fake = installControllableChat()
    useBulkAnalysisStore.setState({ detectedImages: ['/SENTINEL/a.png', '/b.png'] })
    const done = useBulkAnalysisStore.getState().analyzeAll(spec)
    await waitFor(() => expect(fake.calls).toHaveLength(1))
    fake.respond(fake.calls[0]!.runId, { kind: 'success', text: 'MODEL-REPLY-SENTINEL a fox' })
    await waitFor(() => expect(fake.calls).toHaveLength(2))
    fake.respond(fake.calls[1]!.runId, { kind: 'error', message: 'MODEL-REPLY-SENTINEL refused' })
    await done
    expect(bridge.workDoneReports).toEqual([{ kind: 'bulk-analysis', outcome: 'success' }])
    expect(JSON.stringify(vi.mocked(window.api.app.notifyWorkDone).mock.calls)).not.toContain('SENTINEL')
  })

  it('reports a run in which every image failed as a failure', async () => {
    const fake = installControllableChat()
    useBulkAnalysisStore.setState({ detectedImages: ['/a.png'] })
    const done = useBulkAnalysisStore.getState().analyzeAll(spec)
    await waitFor(() => expect(fake.calls).toHaveLength(1))
    fake.respond(fake.calls[0]!.runId, { kind: 'error', message: 'boom' })
    await done
    expect(bridge.workDoneReports).toEqual([{ kind: 'bulk-analysis', outcome: 'failure' }])
  })

  it('reports nothing for a run the user stopped', async () => {
    const fake = installControllableChat()
    useBulkAnalysisStore.setState({ detectedImages: ['/a.png', '/b.png'] })
    const done = useBulkAnalysisStore.getState().analyzeAll(spec)
    await waitFor(() => expect(fake.calls).toHaveLength(1))
    useBulkAnalysisStore.getState().cancelAnalysis()
    await done
    expect(bridge.workDoneReports).toEqual([])
  })
})

describe('useBulkAnalysisStore batch loop', () => {
  it('processes images strictly in order, one request in flight at a time', async () => {
    const fake = installControllableChat()
    useBulkAnalysisStore.setState({ detectedImages: ['/a.png', '/b.png', '/c.png'] })

    const done = useBulkAnalysisStore
      .getState()
      .analyzeAll({ provider: 'Free', model: 'text-model', currentPromptContent: 'system prompt' })

    await waitFor(() => expect(fake.calls).toHaveLength(1))
    expect(fake.calls[0]?.imagePaths).toEqual(['/a.png'])
    fake.respond(fake.calls[0]!.runId, { kind: 'success', text: 'prompt for a' })

    await waitFor(() => expect(fake.calls).toHaveLength(2))
    // The second request only started after the first resolved.
    expect(fake.calls[1]?.imagePaths).toEqual(['/b.png'])
    fake.respond(fake.calls[1]!.runId, { kind: 'error', message: 'model refused' })

    await waitFor(() => expect(fake.calls).toHaveLength(3))
    expect(fake.calls[2]?.imagePaths).toEqual(['/c.png'])
    fake.respond(fake.calls[2]!.runId, { kind: 'success', text: 'prompt for c' })

    await done

    const state = useBulkAnalysisStore.getState()
    expect(state.isAnalyzing).toBe(false)
    expect(state.resultOrder).toEqual(['/a.png', '/b.png', '/c.png'])
    expect(state.resultsByPath['/a.png']).toEqual({
      imagePath: '/a.png',
      prompt: 'prompt for a',
      error: null
    })
    // The failing image did not abort the batch — c still ran.
    expect(state.resultsByPath['/b.png']?.error).toBe('model refused')
    expect(state.resultsByPath['/c.png']?.prompt).toBe('prompt for c')
  })

  it('names its own Local Enhancer model on every request, and none without one', async () => {
    const fake = installControllableChat()
    useBulkAnalysisStore.setState({ detectedImages: ['/a.png'] })
    const own = useBulkAnalysisStore.getState().analyzeAll({
      provider: 'local_enhancer',
      model: 'gemma4_e4b',
      currentPromptContent: '',
      localEnhancerModel: 'gemma4_e4b'
    })
    await waitFor(() => expect(fake.calls).toHaveLength(1))
    expect(fake.calls[0]?.localEnhancerModel).toBe('gemma4_e4b')
    fake.respond(fake.calls[0]!.runId, { kind: 'success', text: 'a' })
    await own

    const chat = useBulkAnalysisStore.getState().analyzeAll({ provider: 'Free', model: 'text-model', currentPromptContent: '' })
    await waitFor(() => expect(fake.calls).toHaveLength(2))
    expect(fake.calls[1]).not.toHaveProperty('localEnhancerModel')
    fake.respond(fake.calls[1]!.runId, { kind: 'success', text: 'b' })
    await chat
  })

  it('cancelling mid-batch aborts the in-flight request and stops the loop', async () => {
    const fake = installControllableChat()
    useBulkAnalysisStore.setState({ detectedImages: ['/a.png', '/b.png', '/c.png'] })

    const done = useBulkAnalysisStore
      .getState()
      .analyzeAll({ provider: 'Free', model: 'text-model', currentPromptContent: 'sys' })

    await waitFor(() => expect(fake.calls).toHaveLength(1))
    fake.respond(fake.calls[0]!.runId, { kind: 'success', text: 'prompt for a' })

    await waitFor(() => expect(fake.calls).toHaveLength(2))
    useBulkAnalysisStore.getState().cancelAnalysis()
    await done

    expect(fake.cancelledRunIds).toEqual([fake.calls[1]!.runId])
    // The third image's request never started.
    expect(fake.calls).toHaveLength(2)
    const state = useBulkAnalysisStore.getState()
    expect(state.isAnalyzing).toBe(false)
    // The cancelled image gets neither a success nor an error entry.
    expect(state.resultOrder).toEqual(['/a.png'])
  })

  it('retrying re-runs only the images that ended in error, preserving order', async () => {
    const fake = installControllableChat()
    useBulkAnalysisStore.setState({ detectedImages: ['/a.png', '/b.png'] })

    let done = useBulkAnalysisStore
      .getState()
      .analyzeAll({ provider: 'Free', model: 'text-model', currentPromptContent: 'sys' })
    await waitFor(() => expect(fake.calls).toHaveLength(1))
    fake.respond(fake.calls[0]!.runId, { kind: 'error', message: 'boom' })
    await waitFor(() => expect(fake.calls).toHaveLength(2))
    fake.respond(fake.calls[1]!.runId, { kind: 'success', text: 'prompt for b' })
    await done

    fake.calls.length = 0
    done = useBulkAnalysisStore
      .getState()
      .retryFailed({ provider: 'Free', model: 'text-model', currentPromptContent: 'sys' })
    await waitFor(() => expect(fake.calls).toHaveLength(1))
    // Only the failed image is retried, not the whole folder.
    expect(fake.calls[0]?.imagePaths).toEqual(['/a.png'])
    fake.respond(fake.calls[0]!.runId, { kind: 'success', text: 'prompt for a, retried' })
    await done

    const state = useBulkAnalysisStore.getState()
    expect(fake.calls).toHaveLength(1)
    expect(state.resultOrder).toEqual(['/a.png', '/b.png'])
    expect(state.resultsByPath['/a.png']).toEqual({
      imagePath: '/a.png',
      prompt: 'prompt for a, retried',
      error: null
    })
  })
})

let design: DesignStyle = 'signal'

async function renderBulkAnalysis(): Promise<void> {
  window.location.hash = '#/bulk-analysis'
  bridge.config.design_style = design
  render(<App />)
  await waitFor(() => expect(screen.getByTestId('bulk-analysis-screen')).toBeInTheDocument())
  await waitFor(() => expect(document.documentElement.dataset.design).toBe(design))
}

/** Browse to a folder of `images` and wait for the count line. */
async function pickFolderOf(images: string[]): Promise<void> {
  bridge.bulkAnalysisPickedFolder = 'C:/photos'
  bridge.bulkAnalysisDetectedImages = images
  const user = userEvent.setup()
  await user.click(screen.getByTestId('bulk-analysis-browse'))
  await waitFor(() =>
    expect(screen.getByTestId('bulk-analysis-count')).toHaveTextContent(
      `${images.length} image${images.length === 1 ? '' : 's'} found`
    )
  )
}

describe.each(DESIGN_STYLES)('BulkAnalysisScreen (%s)', (current) => {
  beforeEach(() => {
    design = current
  })

  it('shows the empty state until a folder is analyzed', async () => {
    await renderBulkAnalysis()

    expect(screen.getByText('No results yet')).toBeInTheDocument()
    expect(screen.queryByTestId('bulk-analysis-results')).not.toBeInTheDocument()
    // Nothing to analyze yet.
    expect(screen.getByTestId('bulk-analysis-analyze')).toBeDisabled()
  })

  it('puts Browse and Analyze in the header in every design', async () => {
    await renderBulkAnalysis()
    const header = screen.getByTestId('bulk-analysis-header')
    const inHeader = (id: string): boolean => header.contains(screen.getByTestId(id))
    // The header carries both, and they appear nowhere else.
    expect(inHeader('bulk-analysis-browse')).toBe(true)
    expect(inHeader('bulk-analysis-analyze')).toBe(true)
    expect(screen.getAllByTestId('bulk-analysis-browse')).toHaveLength(1)
    expect(screen.getAllByTestId('bulk-analysis-analyze')).toHaveLength(1)
    expect(screen.getByTestId('bulk-analysis-analyze')).toHaveAccessibleName('Analyze All Images')
    expect(screen.getByRole('checkbox', { name: /Save prompts to text file/ })).not.toBeChecked()
  })

  it('picks a folder, detects images, and shows the found count', async () => {
    await renderBulkAnalysis()
    await pickFolderOf(['C:/photos/a.png', 'C:/photos/b.png'])
    expect(screen.getByTestId('bulk-analysis-folder-path')).toHaveValue('C:/photos')
    expect(screen.getByTestId('bulk-analysis-analyze')).toBeEnabled()
  })

  it('runs a full batch through the UI and renders the results', async () => {
    bridge.scriptedChunks = ['a detailed description']
    await renderBulkAnalysis()
    await pickFolderOf(['C:/photos/a.png'])

    const user = userEvent.setup()
    await user.click(screen.getByTestId('bulk-analysis-analyze'))

    const grid = await screen.findByTestId('bulk-analysis-results')
    const card = within(grid).getByTestId('bulk-analysis-result-card')
    expect(card).toHaveAttribute('data-state', 'success')
    expect(within(card).getByText('a detailed description')).toBeInTheDocument()
    expect(within(card).getByText('a.png')).toBeInTheDocument()
    expect(within(card).getByText('1')).toBeInTheDocument()
    expect(within(grid).getAllByRole('listitem')).toHaveLength(1)
  })

  // the model the pre-flight readies is the stored one, read against MAIN's catalogue in use.
  it('readies the stored Built-in AI · Text model the catalogue added, never the default', async () => {
    bridge.scriptedChunks = ['a description']
    bridge.config.api_provider = 'local_enhancer'
    bridge.config.providers['local_enhancer']!.selected_models = ['gemma4_12b_qat']
    bridge.models = bridge.localEnhancerCatalog.map((model) => ({
      id: model.id,
      name: model.label,
      backends: ['gguf'],
      supportsImage: model.supportsImage,
      supportsVideo: model.supportsVideo,
      supportsAudio: false,
      supportsThinking: model.supportsThinking,
      defaultBackend: 'gguf'
    }))
    bridge.localEnhancerInstallState = {
      ...bridge.localEnhancerInstallState,
      llamaCppInstalled: true,
      downloadedModelIds: ['gemma4_12b_qat']
    }
    // The server already holds that model: the pre-flight has nothing to ask, so long as it reads the same one.
    bridge.localEnhancerStatus = {
      ...bridge.localEnhancerStatus,
      state: 'running',
      serverBaseUrl: 'http://127.0.0.1:1',
      loadedModelId: 'gemma4_12b_qat'
    }
    await renderBulkAnalysis()
    await pickFolderOf(['C:/photos/a.png'])

    const user = userEvent.setup()
    await user.click(screen.getByTestId('bulk-analysis-analyze'))
    const grid = await screen.findByTestId('bulk-analysis-results')
    expect(within(grid).getByTestId('bulk-analysis-result-card')).toHaveAttribute('data-state', 'success')
    expect(screen.queryByTestId('local-enhancer-download')).toBeNull()
    expect(bridge.localEnhancerLoadCalls).toEqual([])
  })

  it('shows progress with Stop during a run, and Stop ends it', async () => {
    const fake = installControllableChat()
    await renderBulkAnalysis()
    await pickFolderOf(['C:/photos/a.png', 'C:/photos/b.png'])

    const user = userEvent.setup()
    await user.click(screen.getByTestId('bulk-analysis-analyze'))
    await waitFor(() => expect(fake.calls).toHaveLength(1))

    const progress = screen.getByTestId('bulk-analysis-progress')
    expect(progress).toHaveTextContent('Analyzing 1 of 2')
    expect(within(progress).getByRole('progressbar', { name: 'Analysis progress' })).toHaveAttribute(
      'aria-valuenow',
      '50'
    )
    expect(screen.getByTestId('bulk-analysis-analyze')).toBeDisabled()

    await user.click(screen.getByTestId('bulk-analysis-stop'))
    await waitFor(() => expect(screen.queryByTestId('bulk-analysis-progress')).not.toBeInTheDocument())
    expect(fake.cancelledRunIds).toHaveLength(1)
  })

  it('shows a failed image with its error row, no Copy, and offers Retry', async () => {
    const fake = installControllableChat()
    await renderBulkAnalysis()
    await pickFolderOf(['C:/photos/a.png', 'C:/photos/b.png'])

    const user = userEvent.setup()
    await user.click(screen.getByTestId('bulk-analysis-analyze'))
    await waitFor(() => expect(fake.calls).toHaveLength(1))
    fake.respond(fake.calls[0]!.runId, { kind: 'success', text: 'prompt for a' })
    await waitFor(() => expect(fake.calls).toHaveLength(2))
    fake.respond(fake.calls[1]!.runId, { kind: 'error', message: 'model refused' })

    const retry = await screen.findByTestId('bulk-analysis-retry-failed')
    expect(retry).toHaveTextContent('Retry 1 failed image')

    const cards = screen.getAllByTestId('bulk-analysis-result-card')
    expect(cards.map((card) => card.getAttribute('data-state'))).toEqual(['success', 'error'])
    const failed = cards[1]!
    expect(within(failed).getByTestId('bulk-analysis-error')).toHaveTextContent('model refused')
    expect(within(failed).queryByTestId('bulk-analysis-copy')).not.toBeInTheDocument()
    expect(within(failed).getByText('Failed')).toBeInTheDocument()

    // Copy on the good one reports through the snackbar.
    const writeText = vi.fn(async () => undefined)
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } })
    await user.click(within(cards[0]!).getByTestId('bulk-analysis-copy'))
    expect(writeText).toHaveBeenCalledWith('prompt for a')
    await waitFor(() =>
      expect(screen.getAllByTestId('snackbar').some((bar) => bar.textContent?.includes('Copied!'))).toBe(true)
    )

    // Retry re-runs only the failure.
    await user.click(retry)
    await waitFor(() => expect(fake.calls).toHaveLength(3))
    expect(fake.calls[2]?.imagePaths).toEqual(['C:/photos/b.png'])
    fake.respond(fake.calls[2]!.runId, { kind: 'success', text: 'prompt for b' })
    await waitFor(() =>
      expect(
        screen.getAllByTestId('bulk-analysis-result-card').map((card) => card.getAttribute('data-state'))
      ).toEqual(['success', 'success'])
    )
    expect(screen.queryByTestId('bulk-analysis-retry-failed')).not.toBeInTheDocument()
  })

  it('reports the scan while it runs', async () => {
    await renderBulkAnalysis()
    act(() => {
      useBulkAnalysisStore.setState({ folderPath: 'C:/big', isScanning: true, scannedCount: 120 })
    })
    expect(screen.getByTestId('bulk-analysis-count')).toHaveTextContent('Scanning… 120 files scanned')
    expect(screen.getByTestId('bulk-analysis-analyze')).toBeDisabled()
  })
})
