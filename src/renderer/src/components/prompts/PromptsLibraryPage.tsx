import { useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { APP_TAB_ROUTES, AppTabs } from '@shared/app-tabs'
import { putInComposer } from '../../stores/chat-mode'
import { usePromptLibraryStore } from '../../stores/prompt-library'
import { Spinner } from '../ui/controls'
import { showSnackbar } from '../ui/Snackbar'
import { LibrariesScreen, type PromptItem } from './LibrariesScreen'
import { PromptLibraryDetail } from './PromptLibraryDetail'

export function PromptsLibraryPage(): React.JSX.Element {
  const navigate = useNavigate()
  const [selected, setSelected] = useState<PromptItem | null>(null)
  const [busyMessage, setBusyMessage] = useState<string | null>(null)
  const favoritePromptIds = usePromptLibraryStore((state) => state.favoritePromptIds)
  const togglePromptFavorite = usePromptLibraryStore((state) => state.togglePromptFavorite)

  const detailItem = useMemo(() => selected === null ? null : ({
    ...selected,
    isFavorite: favoritePromptIds.has(selected.favoriteId)
  }), [favoritePromptIds, selected])

  const copyPrompt = async (prompt: string): Promise<void> => {
    try {
      await navigator.clipboard.writeText(prompt)
      showSnackbar('Prompt copied to clipboard.', 2000)
    } catch {
      showSnackbar('Could not copy the prompt.')
    }
  }

  /** Use: the prompt goes in the writer's message box, unsent, to be edited or improved there. */
  const takeItem = (item: PromptItem): void => {
    putInComposer(item.prompt)
    setSelected(null)
    void navigate(APP_TAB_ROUTES[AppTabs.chat]!)
  }

  return (
    <>
      <LibrariesScreen onSelectItem={setSelected} onUseItem={takeItem} />
      {selected !== null && detailItem !== null && (
        <PromptLibraryDetail
          open
          item={detailItem}
          onClose={() => setSelected(null)}
          onToggleFavorite={() => {
            void togglePromptFavorite(selected.favoriteId).catch((cause: unknown) => {
              showSnackbar(cause instanceof Error ? cause.message : String(cause))
            })
          }}
          onCopy={() => void copyPrompt(selected.prompt)}
          {...(selected.sourceUrl === null
            ? {}
            : { onOpenSource: () => void window.api.shell.openExternal(selected.sourceUrl!) })}
          onDownloadMedia={(url) => {
            setBusyMessage('Saving media…')
            void window.api.promptLibrary.saveMedia(url)
              .then((path) => { if (path !== null) showSnackbar('Saved.') })
              .catch((cause: unknown) => {
                showSnackbar(`Download failed: ${cause instanceof Error ? cause.message : String(cause)}`)
              })
              .finally(() => setBusyMessage(null))
          }}
          onUse={() => takeItem(selected)}
        />
      )}
      {busyMessage !== null && (
        <div className="prompts-busy motion-scrim-in" role="status" aria-live="polite" aria-label={busyMessage}>
          <div className="prompts-busy-card">
            <Spinner size={20} />
            <span className="prompts-busy-text">{busyMessage}</span>
          </div>
        </div>
      )}
    </>
  )
}
