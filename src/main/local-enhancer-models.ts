import { LOCAL_ENHANCER_LABEL } from '@shared/config'
import {
  localEnhancerModelIdOrDefault,
  localEnhancerSettings,
  type LocalEnhancerProviderFields,
  type LocalEnhancerSettings
} from '@shared/local-enhancer'
import type { LocalEnhancerCatalog } from '@shared/local-enhancer-catalog'
import {
  localEnhancerModelBook,
  localEnhancerOwnFileModel,
  sevenLocalEnhancerModelBook,
  type LocalEnhancerCatalogModel,
  type LocalEnhancerModelBook
} from '@shared/local-enhancer-models'
import { LOCAL_ENHANCER_OWN_FILE_SENTENCES, isLocalEnhancerOwnFileId } from '@shared/local-enhancer-own-files'
import type { LocalEnhancerCatalogReader } from './local-enhancer-catalog'
import type { LocalEnhancerOwnFileFacts, LocalEnhancerOwnFileSource, LocalEnhancerOwnFileView } from './local-enhancer-own-files'

/**
 * Built-in AI · Text's models in MAIN: the one accessor every MAIN reader asks about a model id — the
 * runtime (its files, its downloads, its launch), the prompt writer's requests and model list, the agent's
 * capabilities, window and sampling, the providers list — instead of the seven's static tables.
 *
 * It answers synchronously from the catalogue in use (its reader), with no network:
 * - from the moment the Local Enhancer's domain registers, the bundled copy (read synchronously), and then the
 *   catalogue in use once the reader has looked at the cache (`primeLocalEnhancerModels`);
 * - every handler that takes an id (`catalog`, `load`, `installState`) reads the catalogue in use again first
 *   (`localEnhancerModelsInUse`), so a published copy the cache holds is never missed;
 * - before any of that (and in a unit test that sets nothing), the seven, from their static tables: what their
 *   catalogue entries say, without their pins, so nothing is downloaded from it.
 *
 * It never reads the published copy itself: only the model list does (`refreshIfDue`).
 */

let inUse: LocalEnhancerModelBook | null = null
/** Raised by every set, so a read that finishes after a newer set never puts an older catalogue back. */
let generation = 0

/** The book of the catalogue in use (the seven's before MAIN read one). */
export function localEnhancerModels(): LocalEnhancerModelBook {
  return inUse ?? sevenLocalEnhancerModelBook()
}

/** Sets the catalogue in use; null goes back to the seven's book. Also how a test sets a catalogue of its own. */
export function setLocalEnhancerCatalogInUse(catalog: LocalEnhancerCatalog | null): void {
  generation += 1
  inUse = catalog === null ? null : localEnhancerModelBook(catalog)
}

/**
 * Reads the catalogue in use again (the bundled copy, or a published copy kept in the cache) and answers its book.
 * When something set the catalogue while it read (a newer read, a test), that newer one stands.
 */
export async function localEnhancerModelsInUse(
  reader: Pick<LocalEnhancerCatalogReader, 'current' | 'bundled'>
): Promise<LocalEnhancerModelBook> {
  const started = generation
  let catalog: LocalEnhancerCatalog | null
  try {
    catalog = (await reader.current())?.catalog ?? null
  } catch {
    // A cache that cannot be read leaves the bundled copy, as the reader itself does.
    catalog = reader.bundled()
  }
  if (generation === started) setLocalEnhancerCatalogInUse(catalog)
  return localEnhancerModels()
}

/** When the domain registers: the bundled copy at once, then the catalogue in use (never the network). */
export function primeLocalEnhancerModels(reader: Pick<LocalEnhancerCatalogReader, 'current' | 'bundled'>): void {
  setLocalEnhancerCatalogInUse(reader.bundled())
  void localEnhancerModelsInUse(reader)
}

/** The Local Enhancer's settings, its model read against the catalogue in use (an id it does not list is the default). */
export function localEnhancerSettingsInUse(provider: LocalEnhancerProviderFields | null | undefined): LocalEnhancerSettings {
  return localEnhancerSettings(provider, localEnhancerModels().ids)
}

/** A stored or asked-for model id read against the catalogue in use: a legacy `wan2gp-N` mapped, an unknown one the default. */
export function localEnhancerModelIdInUse(selectedModels: readonly string[] | null | undefined): string {
  return localEnhancerModelIdOrDefault(selectedModels, localEnhancerModels().ids)
}

/** The app's sentence for a model id the catalogue in use does not list. */
export const LOCAL_ENHANCER_UNLISTED_MODEL = `That model is not in ${LOCAL_ENHANCER_LABEL}’s model list. Choose one there.`

/**
 * The user's own files MAIN lists (`LocalEnhancerOwnFiles`), set when the Local Enhancer's domain
 * registers; null before (and in a unit test that sets none), when no own id is listed.
 */
type OwnFilesInUse = Pick<LocalEnhancerOwnFileSource, 'listed'> &
  Partial<Pick<LocalEnhancerOwnFileSource, 'prepare'>> &
  Partial<LocalEnhancerOwnFileFacts>

let ownFiles: OwnFilesInUse | null = null

/**
 * Sets the own files' list every id check reads (null: none). Also how a test sets one of its own; one that gives only
 * `listed` answers ids and nothing more (the readers then know no own model).
 */
export function setLocalEnhancerOwnFilesInUse(source: OwnFilesInUse | null): void {
  ownFiles = source
}

/**
 * A listed own file as every reader of a model reads it (`localEnhancerOwnFileModel`: pictures only once
 * the server confirmed them, a thinking switch only by the measured rule); null when MAIN does not list `id` (or it is no own id).
 */
export function localEnhancerOwnModel(id: string): LocalEnhancerCatalogModel | null {
  if (!isLocalEnhancerOwnFileId(id)) return null
  const file = ownFiles?.model?.(id) ?? null
  return file === null ? null : localEnhancerOwnFileModel(file)
}

/**
 * What the app knows of a Built-in AI · Text model id, catalogue or own: the catalogue in use's entry, or
 * a listed own file; null for an id neither lists. Every MAIN reader of a model's capabilities, sampling and window asks
 * this, so the seven (and every catalogue entry) answer exactly what the book answered before.
 */
export function localEnhancerModelFacts(id: string): LocalEnhancerCatalogModel | null {
  return isLocalEnhancerOwnFileId(id) ? localEnhancerOwnModel(id) : localEnhancerModels().model(id)
}

/**
 * Whether it is not known yet if `id` takes pictures: a listed own file with a projector that no server
 * has loaded this session. A request can meet one, because a server already up is used whatever model it holds
 * (`ensureServerReady`); nothing may then be said of the file's pictures.
 */
export function localEnhancerPicturesUnknown(id: string): boolean {
  if (!isLocalEnhancerOwnFileId(id)) return false
  const file = ownFiles?.model?.(id) ?? null
  return file !== null && file.projector && file.confirmed === null
}

/**
 * Why a request to `id` cannot start, in the app's words, when it is an own file that is no longer listed
 * or whose files vanished or changed since they were listed (`prepare` looks at them again); null for every catalogue
 * id and for an own file that can start. Asked only once the runtime answered no server, so the user reads why rather
 * than "not running".
 */
export async function localEnhancerRequestProblem(id: string): Promise<string | null> {
  if (!isLocalEnhancerOwnFileId(id)) return null
  const source = ownFiles
  if (source === null) return LOCAL_ENHANCER_OWN_FILE_SENTENCES.gone
  if (source.prepare === undefined) return source.listed(id) === null ? LOCAL_ENHANCER_OWN_FILE_SENTENCES.gone : null
  const prepared = await source.prepare(id).catch(() => null)
  return prepared === null || prepared.ok ? null : prepared.problem
}

/** The longest a list waits for the user's folders: a drive that does not answer can take minutes. */
export const LOCAL_ENHANCER_OWN_FILES_WAIT_MS = 5_000

/**
 * Waits for the own files' list (one walk, if none ran yet), but no longer than
 * `LOCAL_ENHANCER_OWN_FILES_WAIT_MS`. Whether it is known: false while a walk has still to end, when a file missing
 * from the list may be there all the same.
 */
export async function localEnhancerOwnFilesRead(): Promise<boolean> {
  const reading = ownFiles?.current?.()
  if (reading === undefined) return true
  let timer: ReturnType<typeof setTimeout> | undefined
  const late = new Promise<boolean>((resolve) => {
    timer = setTimeout(() => resolve(false), LOCAL_ENHANCER_OWN_FILES_WAIT_MS)
  })
  try {
    return await Promise.race([
      reading.then(
        () => true,
        () => true
      ),
      late
    ])
  } finally {
    clearTimeout(timer)
  }
}

/**
 * The listed own files, once the list has been walked at least once (a walk that fails lists what the last one did, and
 * so does one that takes too long: nobody waits for a drive that does not answer). Reads only the user's folders, never
 * the network.
 */
export async function localEnhancerOwnFilesListed(): Promise<readonly LocalEnhancerOwnFileView[]> {
  const source = ownFiles
  if (source?.models === undefined) return []
  await localEnhancerOwnFilesRead()
  return source.models()
}

/** The same as models, for the pickers' list. */
export async function localEnhancerOwnModelsListed(): Promise<LocalEnhancerCatalogModel[]> {
  return (await localEnhancerOwnFilesListed()).map((file) => localEnhancerOwnFileModel(file))
}

/**
 * Why `id` cannot be loaded or chosen, or null when the catalogue in use lists it. The one check of an id that came
 * over the bridge, made before anything is downloaded, started or stored. An own file's id
 * (`own:<16 hex>`) passes only while MAIN lists it, and is otherwise said to be gone; it is never read against the
 * catalogue.
 */
export function localEnhancerModelProblem(
  id: string,
  book: LocalEnhancerModelBook = localEnhancerModels(),
  own: Pick<LocalEnhancerOwnFileSource, 'listed'> | null = ownFiles
): string | null {
  if (isLocalEnhancerOwnFileId(id)) return (own?.listed(id) ?? null) !== null ? null : LOCAL_ENHANCER_OWN_FILE_SENTENCES.gone
  return book.launch(id) === null ? LOCAL_ENHANCER_UNLISTED_MODEL : null
}
