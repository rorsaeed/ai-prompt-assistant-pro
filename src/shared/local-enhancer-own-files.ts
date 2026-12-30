import { LOCAL_ENHANCER_LABEL } from './config'

/**
 * Built-in AI · Text's own-file models: GGUF files of the user's, read in place from three kinds of
 * folder (the app's own folder for them, folders the user added, LM Studio's model folder), never copied, moved,
 * written, renamed or deleted. This module is the shared vocabulary: the id's shape, the folder kinds, the walk's
 * bounds and the app's sentences. MAIN alone maps an id to a path (`src/main/local-enhancer-own-files.ts`); the
 * renderer holds the opaque id and a display name.
 */

/** An own file's id: `own:` and 16 lowercase hex (a hash of where it is, so stable across launches, never the path). */
export const LOCAL_ENHANCER_OWN_FILE_ID = /^own:[0-9a-f]{16}$/
export const LOCAL_ENHANCER_OWN_FILE_PREFIX = 'own:'

/** A folder's id in the own files' list: 16 lowercase hex, a hash of where it is. */
export const LOCAL_ENHANCER_OWN_FOLDER_ID = /^[0-9a-f]{16}$/

/** Whether `id` has an own file's shape. Catalogue ids are snake_case and never hold a colon, so the two never meet. */
export function isLocalEnhancerOwnFileId(id: string): boolean {
  return LOCAL_ENHANCER_OWN_FILE_ID.test(id)
}

/**
 * The kinds of folder, in the order they are read: the app's own folder for the user's files (a subfolder of
 * the storage root's `models\`), the folders the user added through MAIN's dialog, and LM Studio's model folder. Then,
 * `downloaded`: what the user chose on Hugging Face (`LOCAL_ENHANCER_HUB_FOLDER`). It is no folder of the
 * user's: the app wrote its files and may delete them, by their records, and it is not in the list of folders.
 */
export const LOCAL_ENHANCER_OWN_FOLDER_KINDS = ['app', 'added', 'lmstudio', 'downloaded'] as const
export type LocalEnhancerOwnFolderKind = (typeof LOCAL_ENHANCER_OWN_FOLDER_KINDS)[number]

/** The app's own folder for the user's files, under the storage root's `models\` (kept through an update with it). */
export const LOCAL_ENHANCER_OWN_FILES_FOLDER = 'your_gguf_files'

/**
 * The folder under the storage root's `models\` that holds what the user chose on Hugging Face, one subfolder
 * per choice. It is the app's: a choice's record there, and nothing else, lets the app write, resume and delete its files.
 */
export const LOCAL_ENHANCER_HUB_FOLDER = 'hugging_face'

/** How deep a folder is walked below itself: LM Studio's `<publisher>\<repository>\<file>` is 2. */
export const LOCAL_ENHANCER_OWN_FILES_MAX_DEPTH = 4
/** The most folder entries one folder's walk looks at. */
export const LOCAL_ENHANCER_OWN_FILES_MAX_ENTRIES = 20_000
/** The most `.gguf` files one folder's walk reads the header of. */
export const LOCAL_ENHANCER_OWN_FILES_MAX_GGUF = 500
/** The most folders a user may add. */
export const LOCAL_ENHANCER_OWN_FOLDERS_MAX = 20
/** The most problems a folder's line names one by one (the rest are counted). */
export const LOCAL_ENHANCER_OWN_FOLDER_PROBLEMS_MAX = 12

/** A folder's state, as the list shows it. */
export const LOCAL_ENHANCER_OWN_FOLDER_STATES = [
  /** Read; it may hold no model. */
  'ready',
  /** The app's own folder, not made yet (made on first use, by *Open folder*). */
  'notMade',
  /** A folder the user added that is no longer there: shown, never dropped. */
  'gone',
  /** There, but it could not be read. */
  'unreadable',
  /** LM Studio's switch is on and LM Studio was not found on this computer (or is not looked for here). */
  'notFound',
  /** LM Studio's switch is off. */
  'off'
] as const
export type LocalEnhancerOwnFolderState = (typeof LOCAL_ENHANCER_OWN_FOLDER_STATES)[number]

/** Every sentence of the own files, in the app's words (a file's or a server's own words never reach the user). */
export const LOCAL_ENHANCER_OWN_FILE_SENTENCES = {
  /** A stored or asked-for own id MAIN does not list (now). */
  gone: `That model is no longer where ${LOCAL_ENHANCER_LABEL} found it. Choose a model in ${LOCAL_ENHANCER_LABEL} models.`,
  /** A listed file that changed (or a part that vanished) since it was listed. */
  changed: (name: string): string =>
    `${name} changed since ${LOCAL_ENHANCER_LABEL} listed it. Refresh the list in ${LOCAL_ENHANCER_LABEL} models, then try again.`,
  /** A listed file that is no longer on the disk. */
  vanished: (name: string): string =>
    `${name} is no longer where ${LOCAL_ENHANCER_LABEL} found it. Refresh the list in ${LOCAL_ENHANCER_LABEL} models.`,
  /** Download, cancel or delete asked of an own file. */
  notTheApps: `${LOCAL_ENHANCER_LABEL} never downloads, changes or deletes a file of your own.`,
  // The folder refusals (adding one).
  dataRoot: 'That is the app’s own data folder. Choose a folder that holds your GGUF files.',
  storageRoot: `That is where ${LOCAL_ENHANCER_LABEL} keeps its own models. Put your files in its folder for them instead (Open folder).`,
  alreadyListed: 'That folder is already in the list.',
  insideListed: 'That folder is inside one already in the list, which is read with everything in it.',
  tooMany: `At most ${LOCAL_ENHANCER_OWN_FOLDERS_MAX} folders can be added. Remove one first.`,
  notAFolder: 'That is not a folder that can be read. Choose another.',
  // The storage root's own move, refused where it would meet a folder the app only reads.
  rootMeetsOwn: `${LOCAL_ENHANCER_LABEL} only reads the folders you added, and never keeps its own models with yours. Choose another folder, or remove yours from ${LOCAL_ENHANCER_LABEL} models first.`,
  rootMeetsLmStudio: `That is where LM Studio keeps its models, which ${LOCAL_ENHANCER_LABEL} only reads. Choose another folder.`,
  testEnvironment: 'In this test environment, only folders inside the test’s own folder are read.',
  unknownFolder: 'That folder is not in the list any more.',
  cannotRemove: 'Only a folder you added can be removed from the list.'
} as const

/** The one-line hint beside every own file's *Not checked* badge. */
export const LOCAL_ENHANCER_NOT_CHECKED_HINT =
  'Your own file: the app read its header but did not check the file itself, as it checks the models it downloads.'
