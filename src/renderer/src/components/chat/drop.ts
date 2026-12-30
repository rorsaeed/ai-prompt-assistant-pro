import { showSnackbar } from '../ui/Snackbar'

import { useChatStore } from '../../stores/chat'
import { useChatModeStore } from '../../stores/chat-mode'
import { currentProvider, useConfigStore } from '../../stores/config'

import { LOCAL_ENHANCER_PROVIDER_ID, LOCAL_ENHANCER_LABEL } from '@shared/config'

/**
 * `ChatScreenController.handleDroppedFiles`, lifted out of the screen so the
 * shell can route to it.
 *
 * `main_screen.dart:722-800` puts the `DropTarget` around the *whole page body*
 * and dispatches on the active tab (`_routeDroppedFiles`), so the
 * handler has to be reachable without the Chat route being mounted. Reading the
 * stores through `getState` rather than hooks is what makes that possible.
 */

const IMAGE_EXTENSIONS = ['png', 'jpg', 'jpeg', 'webp']
const VIDEO_EXTENSIONS = ['mp4', 'avi', 'mov', 'mkv', 'webm', 'flv', 'wmv', 'm4v']

export interface DroppedFile {
  path: string
  name: string
}

export async function handleChatDroppedFiles(files: DroppedFile[]): Promise<void> {
  // The agent's page takes no files here: it only says where the feature is.
  if (useChatModeStore.getState().mode === 'agent') {
    showSnackbar('Switch to the prompt writer to add files.')
    return
  }
  const chat = useChatStore.getState()
  // `_handleDroppedFiles`: Google and the Local
  // Enhancer take video; every other provider gets the snackbar.
  const provider = currentProvider(useConfigStore.getState().config)
  const supportsVideoAttachments = provider === 'Google' || provider === LOCAL_ENHANCER_PROVIDER_ID

  for (const file of files) {
    const ext = file.name.split('.').pop()?.toLowerCase() ?? ''
    if (IMAGE_EXTENSIONS.includes(ext)) {
      await chat.addUploadedFile(file.path, file.name)
    } else if (VIDEO_EXTENSIONS.includes(ext)) {
      if (supportsVideoAttachments) {
        await chat.addUploadedVideo(file.path, file.name)
      } else {
        showSnackbar(`Video upload only supported for Google and ${LOCAL_ENHANCER_LABEL}`)
      }
    }
  }
}

/** The `DataTransfer` → `{path, name}` mapping both drop sites share. */
export function resolveDroppedFiles(transfer: DataTransfer): DroppedFile[] {
  return [...transfer.files]
    .map((file) => ({ path: window.api.files.pathForDroppedFile(file), name: file.name }))
    .filter((file) => file.path.length > 0)
}
