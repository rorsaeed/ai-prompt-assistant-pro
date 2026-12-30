import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it } from 'vitest'
import { DESIGN_STYLES, type DesignStyle } from '@shared/config'
import { DEFAULT_LLAMA_CPP_BUILD, LOCAL_ENHANCER_MODEL_IDS, localEnhancerSettings } from '@shared/local-enhancer'
import { LocalEnhancerConfigDialog } from '@/components/dialogs/LocalEnhancerConfigDialog'
import { LocalEnhancerInstallDialog } from '@/components/dialogs/LocalEnhancerRuntimeDialogs'
import { useConfigStore } from '@/stores/config'
import { useLocalEnhancerStore } from '@/stores/local-enhancer'
import { useShellStore } from '@/stores/shell'
import { installMockBridge, type MockBridgeState } from './mock-bridge'
import { chooseValue, expectSelectValue, optionRows } from './select-helpers'

/**
 * Built-in AI · Text's llama.cpp backend — the choice in its settings dialog (the kit's Select:
 * *Automatic (<detected>)*, CUDA, Vulkan, CPU, each with what it needs) and the install dialog naming the build and
 * the backend it installs. One dialog in every design: each test expects the same.
 */

let bridge: MockBridgeState

async function setUp(design: DesignStyle): Promise<void> {
  document.documentElement.dataset['design'] = design
  bridge.config.design_style = design
  await useConfigStore.getState().load()
  await useLocalEnhancerStore.getState().refresh()
}

function settings(): ReturnType<typeof localEnhancerSettings> {
  return localEnhancerSettings(bridge.config.providers['local_enhancer'], LOCAL_ENHANCER_MODEL_IDS)
}

async function renderConfigDialog(): Promise<void> {
  render(<LocalEnhancerConfigDialog open onClose={() => undefined} />)
  await screen.findByTestId('local-enhancer-config')
}

beforeEach(() => {
  bridge = installMockBridge()
  useShellStore.setState({ modalDepth: 0 })
  useConfigStore.setState({ config: null })
  useLocalEnhancerStore.setState({ installState: null, log: [] })
})

describe.each(DESIGN_STYLES)('the llama.cpp backend (%s)', (design) => {
  beforeEach(() => setUp(design))

  it('offers Automatic with the detected backend, then CUDA, Vulkan and CPU, each saying what it needs', async () => {
    bridge.localEnhancerInstallState = { ...bridge.localEnhancerInstallState, detectedBackend: 'vulkan' }
    await renderConfigDialog()
    const trigger = screen.getByTestId('le-backend')
    expectSelectValue(trigger, 'auto')
    await waitFor(() => expect(trigger).toHaveTextContent('Automatic (Vulkan)'))
    const rows = await optionRows(trigger)
    expect(rows.map((row) => row.value)).toEqual(['auto', 'cuda', 'vulkan', 'cpu'])
    expect(rows.map((row) => row.label)).toEqual([
      expect.stringContaining('Automatic (Vulkan)'),
      expect.stringContaining('CUDA'),
      expect.stringContaining('Vulkan'),
      expect.stringContaining('CPU')
    ])
    expect(rows.every((row) => !row.disabled)).toBe(true)
    expect(screen.getByTestId('local-enhancer-config')).toHaveTextContent('This computer gets the Vulkan build.')
  })

  it('stores a chosen backend on Save, and Automatic stores null again', async () => {
    const user = userEvent.setup()
    await renderConfigDialog()
    await chooseValue(screen.getByTestId('le-backend'), 'cpu', user)
    expect(screen.getByTestId('local-enhancer-config')).toHaveTextContent('No graphics card. Slow')
    await user.click(screen.getByTestId('le-save'))
    await waitFor(() => expect(bridge.config.providers['local_enhancer']!.llama_cpp_backend).toBe('cpu'))
    expect(settings().llamaCppBackend).toBe('cpu')
    // MAIN is asked to read it again, as for the build tag.
    expect(bridge.localEnhancerApplyCalls).toBeGreaterThan(0)
  })

  it('opens on the stored backend, and Automatic clears it', async () => {
    bridge.config.providers['local_enhancer']!.llama_cpp_backend = 'vulkan'
    await useConfigStore.getState().load()
    const user = userEvent.setup()
    await renderConfigDialog()
    expectSelectValue(screen.getByTestId('le-backend'), 'vulkan')
    await chooseValue(screen.getByTestId('le-backend'), 'auto', user)
    await user.click(screen.getByTestId('le-save'))
    await waitFor(() => expect(bridge.config.providers['local_enhancer']!.llama_cpp_backend ?? null).toBeNull())
    expect(settings().llamaCppBackend).toBeNull()
  })

  it('reads a stored value that is no backend as Automatic', async () => {
    bridge.config.providers['local_enhancer']!.llama_cpp_backend = 'rocm'
    await useConfigStore.getState().load()
    await renderConfigDialog()
    expectSelectValue(screen.getByTestId('le-backend'), 'auto')
    expect(settings().llamaCppBackend).toBeNull()
  })

  it('the install dialog names the build, the backend and its download size', async () => {
    bridge.localEnhancerInstallState = {
      ...bridge.localEnhancerInstallState,
      llamaBuild: DEFAULT_LLAMA_CPP_BUILD,
      llamaBackend: 'vulkan'
    }
    render(<LocalEnhancerInstallDialog open onResult={() => undefined} />)
    // b13677's Vulkan archive, as its release lists it (31,161,336 bytes).
    await waitFor(() =>
      expect(screen.getByTestId('install-what')).toHaveTextContent(
        `llama.cpp ${DEFAULT_LLAMA_CPP_BUILD} for Vulkan (30 MB) will be downloaded`
      )
    )
  })

  it('the install dialog names a pinned build it knows no size for without one', async () => {
    bridge.localEnhancerInstallState = { ...bridge.localEnhancerInstallState, llamaBuild: 'b9100', llamaBackend: 'cuda' }
    render(<LocalEnhancerInstallDialog open onResult={() => undefined} />)
    await waitFor(() =>
      expect(screen.getByTestId('install-what')).toHaveTextContent(
        'llama.cpp b9100 for CUDA will be downloaded and extracted to the folder below.'
      )
    )
  })
})
