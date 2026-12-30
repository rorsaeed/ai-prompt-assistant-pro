import { create } from 'zustand'
import type { SystemPromptRecord } from '@shared/models'
import {
  extraOptionsKeys,
  captionLengthMap,
  captionTypeMap,
  extraOptionsMap
} from '../constants'
import { useConfigStore } from './config'

/**
 * Renderer mirror of SystemPromptProvider.
 * All disk access happens in MAIN; this store owns the derived indexes the
 * browser and the sidebar both read.
 */

const MAX_RECENT_SYSTEM_PROMPTS = 30

interface PromptState {
  allPrompts: Record<string, string>
  promptCategories: Record<string, string>
  promptTypes: Record<string, string[]>
  promptExamples: Record<string, string[]>
  customPromptNames: Set<string>
  currentPromptName: string
  currentPromptContent: string
  favoritePromptNames: Set<string>
  recentPromptNames: string[]
  searchHaystacks: Record<string, string>
  initialized: boolean

  // Prompt builder state
  captionType: string
  captionLength: string
  extraOptions: Record<string, boolean>
  nameForPrompt: string

  initialize: () => Promise<void>
  selectPrompt: (name: string, recordUsage?: boolean) => Promise<void>
  toggleFavoritePrompt: (name: string) => Promise<void>
  saveCustomPrompt: (
    name: string,
    content: string,
    options?: { category?: string; types?: string[]; examples?: string[] }
  ) => Promise<void>
  deletePrompt: (name: string) => Promise<void>
  updatePromptContent: (content: string) => void
  setCaptionType: (type: string) => void
  setCaptionLength: (length: string) => void
  setExtraOption: (key: string, value: boolean) => void
  setNameForPrompt: (name: string) => void
  buildPromptFromOptions: () => string
  resetPromptBuilder: () => void
}

function buildHaystack(
  name: string,
  allPrompts: Record<string, string>,
  categories: Record<string, string>,
  types: Record<string, string[]>,
  examples: Record<string, string[]>
): string {
  const content = allPrompts[name] ?? ''
  const parts = [
    name,
    categories[name] ?? '',
    ...(types[name] ?? []),
    ...(examples[name] ?? []),
    content.length > 4000 ? content.slice(0, 4000) : content
  ]
  return parts.join(' ').toLowerCase()
}

async function persistUsage(state: PromptState): Promise<void> {
  await window.api.prompts.saveUsage({
    favorites: [...state.favoritePromptNames],
    recent: state.recentPromptNames
  })
}

export const usePromptStore = create<PromptState>((set, get) => ({
  allPrompts: {},
  promptCategories: {},
  promptTypes: {},
  promptExamples: {},
  customPromptNames: new Set<string>(),
  currentPromptName: 'Default Image-to-Prompt',
  currentPromptContent: '',
  favoritePromptNames: new Set<string>(),
  recentPromptNames: [],
  searchHaystacks: {},
  initialized: false,

  captionType: 'Descriptive',
  captionLength: 'Any',
  extraOptions: Object.fromEntries(extraOptionsKeys.map((k) => [k, false])),
  nameForPrompt: '',

  initialize: async () => {
    const { predefined, custom, usage } = await window.api.prompts.load()

    const allPrompts: Record<string, string> = {}
    const promptCategories: Record<string, string> = {}
    const promptTypes: Record<string, string[]> = {}
    const promptExamples: Record<string, string[]> = {}

    for (const [category, prompts] of Object.entries(predefined)) {
      for (const [name, record] of Object.entries(prompts)) {
        allPrompts[name] = record.content
        promptCategories[name] = category
        if (record.types.length > 0) promptTypes[name] = record.types
        if (record.examples.length > 0) promptExamples[name] = record.examples
      }
    }

    const customPromptNames = new Set<string>()
    for (const [name, record] of Object.entries(custom)) {
      customPromptNames.add(name)
      allPrompts[name] = record.content
      promptCategories[name] = record.category
      if (record.types.length > 0) promptTypes[name] = record.types
      else delete promptTypes[name]
      if (record.examples.length > 0) promptExamples[name] = record.examples
      else delete promptExamples[name]
    }

    // Drop names that no longer exist.
    const favoritePromptNames = new Set(
      usage.favorites.filter((n) => Object.hasOwn(allPrompts, n))
    )
    const recentPromptNames = usage.recent.filter((n) => Object.hasOwn(allPrompts, n))

    const searchHaystacks: Record<string, string> = {}
    for (const name of Object.keys(allPrompts)) {
      searchHaystacks[name] = buildHaystack(
        name,
        allPrompts,
        promptCategories,
        promptTypes,
        promptExamples
      )
    }

    set({
      allPrompts,
      promptCategories,
      promptTypes,
      promptExamples,
      customPromptNames,
      favoritePromptNames,
      recentPromptNames,
      searchHaystacks,
      initialized: true
    })

    // Restore the last used prompt, or fall back to the
    // default image-to-prompt entry. `recordUsage: false` keeps the bootstrap
    // out of the recently used list.
    const config = useConfigStore.getState().config
    const last = config?.last_system_prompt_name
    if (last != null) {
      await get().selectPrompt(last, false)
    } else if (Object.hasOwn(allPrompts, 'Default Image-to-Prompt')) {
      await get().selectPrompt('Default Image-to-Prompt', false)
    }
  },

  selectPrompt: async (name, recordUsage = true) => {
    set((state) => {
      const next: Partial<PromptState> = {
        currentPromptName: name,
        currentPromptContent: state.allPrompts[name] ?? ''
      }
      if (recordUsage && Object.hasOwn(state.allPrompts, name)) {
        const recent = [name, ...state.recentPromptNames.filter((n) => n !== name)]
        next.recentPromptNames = recent.slice(0, MAX_RECENT_SYSTEM_PROMPTS)
      }
      return next
    })
    if (recordUsage && Object.hasOwn(get().allPrompts, name)) {
      void persistUsage(get())
    }
  },

  toggleFavoritePrompt: async (name) => {
    set((state) => {
      const favorites = new Set(state.favoritePromptNames)
      if (!favorites.delete(name)) favorites.add(name)
      return { favoritePromptNames: favorites }
    })
    await persistUsage(get())
  },

  saveCustomPrompt: async (name, content, options) => {
    const record: SystemPromptRecord = {
      content,
      category: options?.category ?? 'Custom',
      types: options?.types ?? [],
      examples: options?.examples ?? []
    }
    await window.api.prompts.saveCustom(name, record)
    set((state) => {
      const allPrompts = { ...state.allPrompts, [name]: content }
      const promptCategories = { ...state.promptCategories, [name]: record.category }
      const promptTypes = { ...state.promptTypes }
      const promptExamples = { ...state.promptExamples }
      if (record.types.length > 0) promptTypes[name] = record.types
      else delete promptTypes[name]
      if (record.examples.length > 0) promptExamples[name] = record.examples
      else delete promptExamples[name]
      const customPromptNames = new Set(state.customPromptNames).add(name)
      return {
        allPrompts,
        promptCategories,
        promptTypes,
        promptExamples,
        customPromptNames,
        currentPromptName: name,
        currentPromptContent: content,
        searchHaystacks: {
          ...state.searchHaystacks,
          [name]: buildHaystack(
            name,
            allPrompts,
            promptCategories,
            promptTypes,
            promptExamples
          )
        }
      }
    })
  },

  deletePrompt: async (name) => {
    await window.api.prompts.deleteCustom(name)
    let usageChanged = false
    set((state) => {
      const allPrompts = { ...state.allPrompts }
      delete allPrompts[name]
      const promptCategories = { ...state.promptCategories }
      delete promptCategories[name]
      const promptTypes = { ...state.promptTypes }
      delete promptTypes[name]
      const promptExamples = { ...state.promptExamples }
      delete promptExamples[name]
      const searchHaystacks = { ...state.searchHaystacks }
      delete searchHaystacks[name]
      const customPromptNames = new Set(state.customPromptNames)
      customPromptNames.delete(name)
      const favoritePromptNames = new Set(state.favoritePromptNames)
      const wasFavorite = favoritePromptNames.delete(name)
      const recentPromptNames = state.recentPromptNames.filter((n) => n !== name)
      usageChanged = wasFavorite || recentPromptNames.length !== state.recentPromptNames.length

      const isCurrent = state.currentPromptName === name
      return {
        allPrompts,
        promptCategories,
        promptTypes,
        promptExamples,
        searchHaystacks,
        customPromptNames,
        favoritePromptNames,
        recentPromptNames,
        currentPromptName: isCurrent ? 'Default Image-to-Prompt' : state.currentPromptName,
        currentPromptContent: isCurrent
          ? (allPrompts['Default Image-to-Prompt'] ?? '')
          : state.currentPromptContent
      }
    })
    if (usageChanged) await persistUsage(get())
  },

  updatePromptContent: (content) => set({ currentPromptContent: content }),
  setCaptionType: (type) => set({ captionType: type }),
  setCaptionLength: (length) => set({ captionLength: length }),
  setExtraOption: (key, value) =>
    set((state) => ({ extraOptions: { ...state.extraOptions, [key]: value } })),
  setNameForPrompt: (name) => set({ nameForPrompt: name }),

  /** `SystemPromptProvider.buildPromptFromOptions`. */
  buildPromptFromOptions: () => {
    const state = get()
    const parts: string[] = []
    const captionTypeText = captionTypeMap[state.captionType]
    if (captionTypeText !== undefined) parts.push(captionTypeText)
    const lengthText = captionLengthMap[state.captionLength]
    if (lengthText !== undefined && lengthText.length > 0) parts.push(lengthText)

    for (const key of extraOptionsKeys) {
      if (state.extraOptions[key] !== true) continue
      let optionText = extraOptionsMap[key] ?? ''
      if (key === 'NAME_OPTION' && state.nameForPrompt.length > 0) {
        optionText = optionText.replaceAll('{name}', state.nameForPrompt)
      }
      if (optionText.length > 0) parts.push(optionText)
    }

    const result = parts.join(' ')
    set({ currentPromptContent: result })
    return result
  },

  resetPromptBuilder: () =>
    set({
      captionType: 'Descriptive',
      captionLength: 'Any',
      nameForPrompt: '',
      extraOptions: Object.fromEntries(extraOptionsKeys.map((k) => [k, false]))
    })
}))

// ─── Derived selectors ───

export interface PromptsByCategory {
  [category: string]: Record<string, string>
}

/** `SystemPromptProvider.promptsByCategory`. */
export function promptsByCategory(state: PromptState): PromptsByCategory {
  const result: PromptsByCategory = {}
  for (const [name, content] of Object.entries(state.allPrompts)) {
    const category = state.promptCategories[name] ?? 'Uncategorized'
    result[category] ??= {}
    result[category][name] = content
  }
  return result
}

/** `SystemPromptProvider.categories` — 'Custom' is pushed to the end. */
export function promptCategories(state: PromptState): string[] {
  const cats = Object.keys(promptsByCategory(state))
  const index = cats.indexOf('Custom')
  if (index >= 0) {
    cats.splice(index, 1)
    cats.push('Custom')
  }
  return cats
}

export function typesForPrompt(state: PromptState, name: string): string[] {
  return state.promptTypes[name] ?? []
}

export function examplesForPrompt(state: PromptState, name: string): string[] {
  return state.promptExamples[name] ?? []
}

export function categoryForPrompt(state: PromptState, name: string): string {
  return state.promptCategories[name] ?? 'Uncategorized'
}
