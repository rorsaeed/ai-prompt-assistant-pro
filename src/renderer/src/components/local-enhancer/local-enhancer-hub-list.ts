import type { HubCardFit, HubSort } from '@shared/hugging-face-models'
import type { LocalEnhancerHubChoice, LocalEnhancerHubDownload, LocalEnhancerHubListing, LocalEnhancerHubRepository, LocalEnhancerModelList } from '@shared/ipc'
import type { LocalEnhancerCatalogModel } from '@shared/local-enhancer-models'
import { formatStorageBytes } from '@shared/storage-bytes'
import type { BadgeTone } from '../ui/feedback'
import type { SelectOption } from '../ui/select-model'
import { localEnhancerEntryStatus, type LocalEnhancerEntryStatus } from './local-enhancer-model-list'

/**
 * The words of the search of Hugging Face and of the models chosen there, as pure rules. A repository's and a
 * file's name is third-party text, shown as plain text. A guess at the graphics card is always called an estimate, and
 * never says that a model cannot run: llama.cpp keeps what does not fit in the computer's own memory.
 */

/** The badge of a model the app downloaded and checked, and nobody ran. */
export const LOCAL_ENHANCER_HUB_CHECKED_BADGE = 'File checked · model not tested'
export const LOCAL_ENHANCER_HUB_CHECKED_HINT =
  'The file arrived as Hugging Face named it when you chose it. Nobody tested this model with the app.'

export const HUB_SORT_OPTIONS: readonly (SelectOption & { readonly value: HubSort })[] = [
  { value: 'downloads', label: 'Most downloaded' },
  { value: 'trending', label: 'Trending' },
  { value: 'updated', label: 'Newest' }
]

const COMPACT = new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 1 })

/** What a result says of itself: its downloads (Hugging Face counts the last month's), its last change, its licence. */
export function hubListingFacts(listing: LocalEnhancerHubListing): string[] {
  const facts = [listing.downloads === 1 ? '1 download last month' : `${COMPACT.format(listing.downloads)} downloads last month`]
  const changed = listing.updatedAt === null ? Number.NaN : Date.parse(listing.updatedAt)
  if (Number.isFinite(changed)) {
    facts.push(`Updated ${new Date(changed).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' })}`)
  }
  facts.push(listing.licence === null ? 'Licence not stated' : `Licence: ${listing.licence}`)
  return facts
}

/** How many results there are, for the line over them and for a screen reader. */
export function hubResultsLine(shown: number, leftOut: number, more: boolean): string {
  const found = shown === 0 ? 'No model to chat with was found' : `${shown} ${shown === 1 ? 'repository' : 'repositories'}${more ? ' so far' : ''}`
  if (leftOut === 0) return `${found}.`
  return `${found}. ${leftOut} more left out: ${leftOut === 1 ? 'it holds' : 'they hold'} no model to chat with, or ${leftOut === 1 ? 'asks' : 'ask'} for a Hugging Face account.`
}

export interface HubFitWords {
  readonly label: string
  readonly tone: BadgeTone
  readonly line: string | null
}

const FIT_WORDS: Readonly<Record<HubCardFit, HubFitWords>> = {
  fits: { label: 'Should fit your graphics card', tone: 'success', line: null },
  tight: { label: 'May just fit', tone: 'warning', line: 'Close other programs that use the graphics card.' },
  larger: {
    label: 'Larger than your card',
    tone: 'warning',
    line: 'Part of it runs from the computer’s memory, so its answers are slower.'
  },
  processor: { label: 'Runs on the processor', tone: 'neutral', line: null },
  unknown: { label: 'Card memory not known', tone: 'neutral', line: null }
}

export function hubFitWords(fit: HubCardFit): HubFitWords {
  return FIT_WORDS[fit]
}

/** The line over a repository's files on where the guess comes from. */
export function hubFitLine(view: LocalEnhancerHubRepository): string {
  if (view.choices.some((choice) => choice.cardFit === 'processor')) {
    return 'llama.cpp runs on the processor here: slow, and best kept for small models.'
  }
  if (view.cardBytes === null) return 'This computer’s graphics memory could not be read, so the list cannot say what fits.'
  return `What fits is an estimate, from the file’s size and your card’s ${formatStorageBytes(view.cardBytes)}. Other programs that use the card leave less.`
}

/** What a choice is: its size (and parts), and the projector that comes with it when its header fits. */
export function hubChoiceFacts(choice: LocalEnhancerHubChoice, projectorBytes: number | null): string[] {
  const size = formatStorageBytes(choice.bytes)
  const facts = [choice.parts > 1 ? `${size} in ${choice.parts} parts` : size]
  if (projectorBytes !== null) facts.push(`and about ${formatStorageBytes(projectorBytes)} to read pictures`)
  return facts
}

/** What a repository left out of its list, or null. */
export function hubLeftOutLine(view: LocalEnhancerHubRepository): string | null {
  const parts: string[] = []
  if (view.leftOut > 0) {
    parts.push(
      `${view.leftOut === 1 ? '1 file is' : `${view.leftOut} files are`} left out: the app could not check ${view.leftOut === 1 ? 'it' : 'them'}, or a part is missing.`
    )
  }
  if (view.unsafe > 0) {
    parts.push(`${view.unsafe === 1 ? '1 model is' : `${view.unsafe} models are`} left out: Hugging Face’s own scan marks ${view.unsafe === 1 ? 'it' : 'them'} unsafe.`)
  }
  return parts.length === 0 ? null : parts.join(' ')
}

/** A model chosen there as the model list's rules for a state and a Delete read one. */
export function hubDownloadAsModel(download: LocalEnhancerHubDownload): Pick<LocalEnhancerCatalogModel, 'label' | 'totalBytes' | 'downloadable'> {
  return { label: download.name, totalBytes: download.totalBytes, downloadable: true }
}

/** Its state in words: a catalogue model's, but for the check and for a file that arrived and is no model to run. */
export function hubDownloadStatus(download: LocalEnhancerHubDownload, view: LocalEnhancerModelList): LocalEnhancerEntryStatus {
  if (download.problem !== null && !download.inUse && view.deleting !== download.id) {
    return { label: 'Cannot be used', tone: 'danger', line: download.problem }
  }
  const status = localEnhancerEntryStatus(hubDownloadAsModel(download), { ...download, needsBuild: null }, view)
  return download.state === 'downloading' && download.checking
    ? { ...status, line: 'Checking the file against the one Hugging Face named…' }
    : status
}
