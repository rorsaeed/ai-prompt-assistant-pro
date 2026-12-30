import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import {
  PromptLibraryDetail,
  type PromptLibraryDetailItem,
  type PromptLibraryDetailProps
} from '@/components/prompts/PromptLibraryDetail'
import { PromptMedia } from '@/components/prompts/PromptMedia'
import { PROMPTS_LAYOUT } from '@/theme/layout'

function detailItem(overrides: Partial<PromptLibraryDetailItem> = {}): PromptLibraryDetailItem {
  return {
    title: 'Cinematic fox portrait',
    description: 'A detailed source description.',
    prompt: 'Portrait of a fox in dramatic light',
    category: 'Photography & Aesthetics',
    author: 'Ada Artist',
    isFavorite: false,
    images: ['https://cdn.example/fox.jpg'],
    ...overrides
  }
}

function detailProps(overrides: Partial<PromptLibraryDetailProps> = {}): PromptLibraryDetailProps {
  return {
    open: true,
    item: detailItem(),
    onClose: vi.fn(),
    onToggleFavorite: vi.fn(),
    onCopy: vi.fn(),
    onOpenSource: vi.fn(),
    onOpenImage: vi.fn(),
    onDownloadMedia: vi.fn(),
    onUse: vi.fn(),
    ...overrides
  }
}

describe('PromptLibraryDetail', () => {
  it('renders the fixed dialog structure, metadata and every conditional section', () => {
    render(<PromptLibraryDetail {...detailProps()} />)

    // The size comes from the layout table, through the kit Dialog, which never lets it
    // outgrow the window.
    const { maxWidth, maxHeightVh } = PROMPTS_LAYOUT.detailDialog
    const dialog = screen.getByTestId('prompt-library-detail')
    expect(dialog).toHaveClass('kit-dialog')
    expect(dialog.style.maxWidth).toBe(`min(${maxWidth}px, calc(100vw - 48px))`)
    expect(dialog.style.maxHeight).toBe(`min(${maxHeightVh}vh, calc(100vh - 40px))`)
    expect(screen.getByRole('heading', { name: 'Cinematic fox portrait' })).toBeInTheDocument()
    expect(screen.getByText('Photography & Aesthetics')).toBeInTheDocument()
    expect(screen.getByText('By Ada Artist')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Description' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Prompt' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Images' })).toBeInTheDocument()
    expect(screen.getByText('Use in Chat')).toBeInTheDocument()
  })

  it('wires favorite, source, copy, use and close actions', async () => {
    const props = detailProps()
    const user = userEvent.setup()
    render(<PromptLibraryDetail {...props} />)

    await user.click(screen.getByRole('button', { name: 'Add to favorites' }))
    await user.click(screen.getByRole('button', { name: 'Open Source' }))
    await user.click(screen.getByRole('button', { name: 'Copy Prompt' }))
    await user.click(screen.getByRole('button', { name: 'Use in Chat' }))
    await user.click(screen.getByRole('button', { name: 'Close' }))

    expect(props.onToggleFavorite).toHaveBeenCalledOnce()
    expect(props.onOpenSource).toHaveBeenCalledOnce()
    expect(props.onCopy).toHaveBeenCalledOnce()
    expect(props.onUse).toHaveBeenCalledOnce()
    expect(props.onClose).toHaveBeenCalledOnce()
  })

  it('uses the controlled favorite state and leaves out what a prompt does not have', () => {
    render(
      <PromptLibraryDetail
        {...detailProps({
          item: detailItem({ description: null, author: null, isFavorite: true, images: [] }),
          onOpenSource: undefined
        })}
      />
    )

    expect(screen.getByRole('button', { name: 'Remove from favorites' })).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'Images' })).not.toBeInTheDocument()
    expect(screen.queryByText(/^By /)).not.toBeInTheDocument()
    expect(screen.getByText('Use in Chat')).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'Description' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Open Source' })).not.toBeInTheDocument()
  })

  it('closes on Escape and keeps focus inside while open', async () => {
    const onClose = vi.fn()
    const user = userEvent.setup()
    render(
      <div dir="rtl">
        <button type="button">Outside</button>
        <PromptLibraryDetail {...detailProps({ onClose })} />
      </div>
    )

    await waitFor(() => {
      expect(screen.getByTestId('prompt-library-detail')).toContainElement(document.activeElement as HTMLElement)
    })
    await user.tab({ shift: true })
    // Base UI renders its focus sentinels as siblings of the popup, so a
    // shift-tab off the first focusable element lands on a guard and the trap
    // then bounces focus back inside. Assert the settled state, exactly as the
    // initial-focus assertion above does; if focus genuinely escaped the dialog
    // this still fails.
    await waitFor(() => {
      expect(screen.getByTestId('prompt-library-detail')).toContainElement(document.activeElement as HTMLElement)
    })
    await user.keyboard('{Escape}')
    expect(onClose).toHaveBeenCalledOnce()
  })
})

describe('PromptMedia', () => {
  it('shows image loading, failure and hover actions and opens the fullscreen preview', async () => {
    const onOpenImage = vi.fn()
    const onDownload = vi.fn()
    const user = userEvent.setup()
    render(
      <PromptMedia
        images={['https://cdn.example/broken.jpg']}
        onOpenImage={onOpenImage}
        onDownload={onDownload}
      />
    )

    expect(screen.getByTestId('library-image-loading')).toBeInTheDocument()
    fireEvent.error(screen.getByAltText('Prompt preview'))
    expect(screen.getByTestId('library-image-error')).toBeInTheDocument()

    // The actions are hidden until the tile is hovered or holds keyboard focus: detail.css
    // keys that on data-reveal. Hidden only by opacity, they stay in the tab order, so a
    // keyboard user reaches them and focus inside the tile reveals them.
    const actions = screen.getByTestId('library-image-actions')
    expect(actions).toHaveAttribute('data-reveal', 'hover-focus')
    await user.tab()
    expect(within(actions).getByRole('button', { name: 'Open' })).toHaveFocus()
    await user.tab()
    expect(within(actions).getByRole('button', { name: 'Download' })).toHaveFocus()
    expect(actions).toContainElement(document.activeElement as HTMLElement)
    await user.click(within(actions).getByRole('button', { name: 'Download' }))
    await user.click(within(actions).getByRole('button', { name: 'Open' }))

    expect(onDownload).toHaveBeenCalledWith('https://cdn.example/broken.jpg')
    expect(onOpenImage).toHaveBeenCalledWith('https://cdn.example/broken.jpg')
    expect(screen.getByTestId('library-image-lightbox')).toBeInTheDocument()

    fireEvent.error(screen.getByAltText('Full-size prompt preview'))
    expect(screen.getByTestId('library-lightbox-image-error')).toHaveTextContent('Could not load image')
    await user.click(screen.getByRole('button', { name: 'Close image preview' }))
    await waitFor(() => expect(screen.queryByTestId('library-image-lightbox')).not.toBeInTheDocument())
  })
})
