import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, useLocation } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { defaultConfig, redactConfig } from '@shared/config'
import type { UniversalPromptData } from '@shared/models'
import { PromptsLibraryPage } from '@/components/prompts/PromptsLibraryPage'
import { useSnackbarStore } from '@/components/ui/Snackbar'
import { useChatStore } from '@/stores/chat'
import { useConfigStore } from '@/stores/config'
import { usePromptLibraryStore } from '@/stores/prompt-library'

const PROMPTS: UniversalPromptData = {
  title: 'Universal Prompts Collection',
  description: '',
  totalPrompts: 1,
  groups: {
    General: [
      {
        title: 'Paper boats',
        description: null,
        prompt: 'Paper boats on a rainy street',
        images: [],
        originalCategory: null,
        author: 'Ada Artist',
        sourceUrl: 'https://example.invalid/boats'
      }
    ]
  }
}

const openExternal = vi.fn(async () => null)

function Location(): React.JSX.Element {
  return <output data-testid="location">{useLocation().pathname}</output>
}

async function openDetail(): Promise<HTMLElement> {
  render(
    <MemoryRouter initialEntries={['/prompts']}>
      <PromptsLibraryPage />
      <Location />
    </MemoryRouter>
  )
  await userEvent.click(await screen.findByRole('button', { name: 'Open Paper boats' }))
  return screen.findByTestId('prompt-library-detail')
}

describe('PromptsLibraryPage', () => {
  beforeEach(() => {
    sessionStorage.clear()
    openExternal.mockClear()
    usePromptLibraryStore.setState(usePromptLibraryStore.getInitialState(), true)
    useConfigStore.getState().replace(redactConfig(defaultConfig()))
    useSnackbarStore.setState({ entries: [] })
    ;(window as unknown as { api: unknown }).api = {
      promptLibrary: { loadFavorites: vi.fn(async () => []), saveFavorites: vi.fn(async () => undefined) },
      shell: { openExternal },
      universalPrompts: { load: vi.fn(async () => PROMPTS) }
    }
  })

  it('puts a prompt in the message box, unsent, and opens Chat', async () => {
    const dialog = await openDetail()
    await userEvent.click(within(dialog).getByRole('button', { name: 'Use in Chat' }))

    expect(useChatStore.getState().draft).toBe('Paper boats on a rainy street')
    expect(useChatStore.getState().messages).toEqual([])
    expect(screen.getByTestId('location')).toHaveTextContent('/chat')
  })

  it("names the prompt's author and opens its page", async () => {
    const dialog = await openDetail()
    expect(within(dialog).getByText('By Ada Artist')).toBeInTheDocument()
    await userEvent.click(within(dialog).getByRole('button', { name: 'Open Source' }))
    expect(openExternal).toHaveBeenCalledWith('https://example.invalid/boats')
  })
})
