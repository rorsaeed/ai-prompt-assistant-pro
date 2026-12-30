import { LOCAL_ENHANCER_LABEL } from '@shared/config'
import type { LocalEnhancerOwnFileState, LocalEnhancerOwnFolderStateView, LocalEnhancerOwnFilesState } from '@shared/ipc'
import type { LocalEnhancerOwnFolderKind } from '@shared/local-enhancer-own-files'
import { formatStorageBytes } from '@shared/storage-bytes'
import type { BadgeTone } from '../ui/feedback'

/**
 * The model list's *Your files* group, as pure rules: the words for each of the user's own GGUF files
 * and each folder they are read from. A file's name and file name are the header's and the disk's, plain text; no
 * line names where a file is. What a file can do is read from its header first, then from the running server once it
 * was loaded (`confirmed`).
 */

/** The group's heading, after the catalogue's groups. */
export const LOCAL_ENHANCER_OWN_GROUP_LABEL = 'Your files'

/** The models the user chose on Hugging Face: where a model is from in the window, and a group of a Select. */
export const LOCAL_ENHANCER_HUB_GROUP_LABEL = 'From Hugging Face'

/** A folder's name in the list, by its kind (an added folder is also shown by where it is). */
export const LOCAL_ENHANCER_OWN_FOLDER_LABELS: Readonly<Record<LocalEnhancerOwnFolderKind, string>> = {
  app: `${LOCAL_ENHANCER_LABEL}’s folder for your files`,
  added: 'A folder you added',
  lmstudio: 'LM Studio’s models',
  // Never in the list of folders; what is in it is listed with the models the app downloaded.
  downloaded: 'Models from Hugging Face'
}

/** Where a file was found, in a few words: its folder's kind. */
export function localEnhancerOwnFileWhere(file: LocalEnhancerOwnFileState): string {
  if (file.folderKind === 'app') return `In ${LOCAL_ENHANCER_LABEL}’s folder for your files`
  if (file.folderKind === 'lmstudio') return 'In LM Studio’s models'
  return 'In a folder you added'
}

/** What a file can do: pictures by its paired projector (until the server said otherwise), and the measured thinking switch. */
export function localEnhancerOwnCapabilityLabels(file: LocalEnhancerOwnFileState): string[] {
  const labels: string[] = []
  const pictures = file.confirmed === null ? file.projector : file.confirmed.vision
  if (pictures) labels.push('Images')
  if (file.confirmed?.audio === true) labels.push('Hears audio')
  if (file.thinkingSwitch) labels.push('Thinking allowed')
  return labels
}

/** The facts the row lists: its size (and parts), its quantisation, the context it runs with. */
export function localEnhancerOwnFacts(file: LocalEnhancerOwnFileState): string[] {
  const facts = [file.parts > 1 ? `${formatStorageBytes(file.bytes)} in ${file.parts} parts` : formatStorageBytes(file.bytes)]
  if (file.quantisation !== null) facts.push(file.quantisation)
  const window = file.confirmed?.contextLength ?? file.contextLength
  facts.push(`${window.toLocaleString('en-US')}-token context`)
  return facts
}

/** One line under the file on what the app knows of its pictures and its window, or null when there is nothing to say. */
export function localEnhancerOwnFileLine(file: LocalEnhancerOwnFileState): string | null {
  if (file.confirmed !== null) {
    if (file.confirmed.picturesOff) {
      return 'Pictures off: the server did not take its projector, so it runs text-only.'
    }
    return file.confirmed.contextLength === null
      ? 'Loaded and answering.'
      : `Loaded with a ${file.confirmed.contextLength.toLocaleString('en-US')}-token context.`
  }
  if (file.pairing === 'ambiguous') {
    return 'Several projectors beside it could be its own, so none is used: it runs text-only.'
  }
  if (file.projector) return 'The projector beside it gives it pictures; the server confirms it once it is loaded.'
  if (file.trainedContext > file.contextLength) {
    return `Trained for ${file.trainedContext.toLocaleString('en-US')} tokens; started with ${file.contextLength.toLocaleString('en-US')}, to keep its memory use in check.`
  }
  return null
}

/** The state badge of a file: in use, or none (the *Not checked* badge is always there). */
export function localEnhancerOwnFileBadge(file: LocalEnhancerOwnFileState): { readonly label: string; readonly tone: BadgeTone } | null {
  if (file.inUse) return { label: 'In use', tone: 'success' }
  if (file.confirmed?.picturesOff === true) return { label: 'Pictures off', tone: 'warning' }
  return null
}

/** A folder's state in one line. */
export function localEnhancerOwnFolderLine(folder: LocalEnhancerOwnFolderStateView): string {
  switch (folder.state) {
    case 'notMade':
      return 'Empty: put GGUF files in it, then Refresh.'
    case 'gone':
      return 'This folder is no longer there. Put it back and Refresh, or remove it from the list.'
    case 'unreadable':
      return 'This folder could not be read.'
    case 'notFound':
      return 'LM Studio was not found on this computer.'
    case 'off':
      return 'Not read. Switch it on to use the models LM Studio downloaded.'
    case 'ready': {
      const models = folder.models === 0 ? 'No model here yet' : folder.models === 1 ? '1 model' : `${folder.models} models`
      const others =
        folder.skipped === 0 ? '' : folder.skipped === 1 ? ' · 1 other GGUF file (a projector or the like)' : ` · ${folder.skipped} other GGUF files (projectors and the like)`
      return `${models}${others}.`
    }
  }
}

/** What the folder's walk could not finish, or null. */
export function localEnhancerOwnFolderTruncated(folder: LocalEnhancerOwnFolderStateView): string | null {
  return folder.truncated ? 'It holds more than the app looks through; only part of it was read.' : null
}

/** The group's empty line, by what is switched on. */
export function localEnhancerOwnEmptyLine(own: LocalEnhancerOwnFilesState): string {
  return own.lmStudio
    ? 'No GGUF file of yours was found yet. Put .gguf files in the folder below, or add a folder that holds them.'
    : 'No GGUF file of yours was found yet. Put .gguf files in the folder below, add a folder, or switch on LM Studio’s models.'
}

/** When the folders were last read, for the list's hint. */
export function localEnhancerOwnReadLine(own: LocalEnhancerOwnFilesState): string {
  if (own.walking && own.walkedAt === null) return 'Looking for GGUF files in your folders…'
  if (own.walking) return 'Reading the folders again…'
  return 'Your files are used where they are: never copied, changed or deleted.'
}
