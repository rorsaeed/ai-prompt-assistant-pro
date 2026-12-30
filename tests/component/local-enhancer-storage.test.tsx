import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { DESIGN_STYLES, type DesignStyle } from '@shared/config'
import { LOCAL_ENHANCER_MODELS, LOCAL_ENHANCER_MODEL_IDS, localEnhancerSettings } from '@shared/local-enhancer'
import { LocalEnhancerStorageControl } from '@/components/local-enhancer/LocalEnhancerStorageControl'
import {
  LocalEnhancerDownloadDialog,
  LocalEnhancerInstallDialog
} from '@/components/dialogs/LocalEnhancerRuntimeDialogs'
import { useConfigStore } from '@/stores/config'
import { useLocalEnhancerStore } from '@/stores/local-enhancer'
import { useShellStore } from '@/stores/shell'
import { installMockBridge, type MockBridgeState } from './mock-bridge'

/**
 * the Local Enhancer's storage location, moved out of the advanced dialog into one
 * control drawn on the API Settings card, the Settings page and the two download dialogs. It
 * applies as it is chosen (no Save), chooses a folder only through MAIN's dialog, and is
 * disabled while a download runs. One control in every design: each test expects the same.
 */

let bridge: MockBridgeState
let unsubscribeConfig: () => void = () => undefined

async function setUp(design: DesignStyle): Promise<void> {
  document.documentElement.dataset['design'] = design
  bridge.config.design_style = design
  await useConfigStore.getState().load()
  await useLocalEnhancerStore.getState().refresh()
  // App's own subscription: MAIN broadcasts the config Choose folder… wrote.
  unsubscribeConfig = window.api.config.onChanged(useConfigStore.getState().replace)
}

function settings(): ReturnType<typeof localEnhancerSettings> {
  return localEnhancerSettings(bridge.config.providers['local_enhancer'], LOCAL_ENHANCER_MODEL_IDS)
}

beforeEach(() => {
  bridge = installMockBridge()
  useShellStore.setState({ modalDepth: 0 })
  useConfigStore.setState({ config: null })
  useLocalEnhancerStore.setState({ installState: null, log: [] })
})

afterEach(() => unsubscribeConfig())

describe.each(DESIGN_STYLES)('the storage location control (%s)', (design) => {
  beforeEach(() => setUp(design))

  it('draws one group of kit radios with every hint, and the root MAIN resolved', async () => {
    render(<LocalEnhancerStorageControl />)
    const group = screen.getByRole('radiogroup', { name: 'Model storage location' })
    const radios = within(group).getAllByRole('radio')
    expect(radios).toHaveLength(3)
    for (const radio of radios) expect(radio).toHaveClass('kit-radio')
    expect(new Set(radios.map((radio) => radio.getAttribute('name'))).size).toBe(1)
    expect(group).toHaveTextContent('The per-user local app data folder.')
    expect(group).toHaveTextContent('Beside the application executable.')
    expect(screen.getByTestId('le-storage-appdata')).toBeChecked()
    expect(screen.getByTestId('le-storage-current')).toHaveTextContent('Current: C:/le')
  })

  it('writes a choice at once and asks MAIN to re-read it', async () => {
    const user = userEvent.setup()
    render(<LocalEnhancerStorageControl />)
    await user.click(screen.getByTestId('le-storage-app_dir'))
    await waitFor(() => expect(settings().storageMode).toBe('app_dir'))
    expect(bridge.localEnhancerApplyCalls).toBe(1)
    expect(screen.getByTestId('le-storage-app_dir')).toBeChecked()
  })

  it('shows the custom path only in custom mode, and commits it on Enter and on leaving the field', async () => {
    const user = userEvent.setup()
    render(<LocalEnhancerStorageControl />)
    expect(screen.queryByTestId('le-custom-path')).toBeNull()
    await user.click(screen.getByTestId('le-storage-custom'))
    await waitFor(() => expect(settings().storageMode).toBe('custom'))

    const field = await screen.findByTestId('le-custom-path')
    await user.type(field, 'E:/weights{Enter}')
    await waitFor(() => expect(settings().customPath).toBe('E:/weights'))
    expect(field).toHaveFocus()

    await user.type(field, '/more')
    await user.tab()
    await waitFor(() => expect(settings().customPath).toBe('E:/weights/more'))
  })

  it('takes a folder only from MAIN’s dialog, and changes nothing when it is cancelled', async () => {
    const user = userEvent.setup()
    render(<LocalEnhancerStorageControl />)
    await user.click(screen.getByTestId('le-storage-choose'))
    await waitFor(() => expect(window.api.localEnhancer.chooseStorageFolder).toHaveBeenCalledWith())
    expect(settings().storageMode).toBe('appdata')

    bridge.localEnhancerNextStorageFolder = 'D:\\LocalModels'
    await user.click(screen.getByTestId('le-storage-choose'))
    await waitFor(() => expect(screen.getByTestId('le-storage-custom')).toBeChecked())
    expect(settings().customPath).toBe('D:\\LocalModels')
    expect(screen.getByTestId('le-custom-path')).toHaveValue('D:\\LocalModels')
    expect(screen.getByTestId('le-storage-current')).toHaveTextContent('D:\\LocalModels')
  })

  it('opens the folder through MAIN', async () => {
    const user = userEvent.setup()
    render(<LocalEnhancerStorageControl />)
    await user.click(screen.getByTestId('le-storage-open'))
    await waitFor(() => expect(bridge.localEnhancerOpenStorageCalls).toBe(1))
  })

  it('is disabled while a download runs, and says why', () => {
    useLocalEnhancerStore.setState({
      status: { ...useLocalEnhancerStore.getState().status, state: 'preparing', statusText: 'Downloading…' }
    })
    render(<LocalEnhancerStorageControl />)
    for (const id of ['le-storage-appdata', 'le-storage-app_dir', 'le-storage-custom', 'le-storage-choose']) {
      expect(screen.getByTestId(id)).toBeDisabled()
    }
    expect(screen.getByTestId('le-storage')).toHaveTextContent('Finish or cancel it to change the folder.')
  })
})

describe.each(DESIGN_STYLES)('the download dialogs name the folder (%s)', (design) => {
  beforeEach(() => setUp(design))

  it('names the real root before the runtime download, and changes it in place', async () => {
    const user = userEvent.setup()
    render(<LocalEnhancerInstallDialog open onResult={() => undefined} />)
    const dialog = await screen.findByTestId('local-enhancer-install')
    expect(dialog).not.toHaveTextContent('local app data folder')
    expect(within(dialog).getByTestId('le-where-path')).toHaveTextContent('C:/le')

    await user.click(within(dialog).getByTestId('le-where-change'))
    await user.click(within(dialog).getByTestId('le-storage-app_dir'))
    await waitFor(() => expect(settings().storageMode).toBe('app_dir'))
    expect(within(dialog).getByTestId('install-start')).toBeEnabled()
  })

  it('names the real root before a model download', async () => {
    const model = LOCAL_ENHANCER_MODELS[0]!
    render(
      <LocalEnhancerDownloadDialog open modelId={model.id} onResult={() => undefined} />
    )
    const dialog = await screen.findByTestId('local-enhancer-download')
    expect(dialog).not.toHaveTextContent('local app data folder')
    expect(within(dialog).getByTestId('le-where-path')).toHaveTextContent('C:/le')
    expect(within(dialog).getByTestId('le-where-change')).toBeInTheDocument()
  })
})
