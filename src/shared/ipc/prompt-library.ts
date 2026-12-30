import { z } from 'zod'

/** The Prompts tab: its favourites, and saving a prompt's picture. */
export const PROMPT_LIBRARY_CHANNELS = {
  promptLibraryLoadFavorites: 'promptLibrary:loadFavorites',
  promptLibrarySaveFavorites: 'promptLibrary:saveFavorites',
  promptLibrarySaveMedia: 'promptLibrary:saveMedia'
} as const

export const promptLibraryFavoritesSchema = z.array(z.string())

export const promptLibraryMediaRequestSchema = z.object({ url: z.string().url() })
