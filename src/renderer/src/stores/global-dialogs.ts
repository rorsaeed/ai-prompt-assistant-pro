import { create } from 'zustand'

/**
 * The surfaces that anything may open: the two of the nav footer — About and Recommended
 * Models — and Built-in AI · Text's models, which the
 * Workspace panel and the command palette open.
 *
 * They live in a store rather than in `AppShell` state because the pane footer,
 * the command palette's global actions and (for Recommended Models) the local
 * provider cards all reach them, and threading a callback through three
 * unrelated subtrees to open a dialog is worse than one small store.
 */

interface GlobalDialogState {
  aboutOpen: boolean
  recommendedModelsOpen: boolean
  textModelsOpen: boolean
  openAbout: () => void
  closeAbout: () => void
  openRecommendedModels: () => void
  closeRecommendedModels: () => void
  openTextModels: () => void
  closeTextModels: () => void
}

export const useGlobalDialogStore = create<GlobalDialogState>((set) => ({
  aboutOpen: false,
  recommendedModelsOpen: false,
  textModelsOpen: false,
  openAbout: () => set({ aboutOpen: true }),
  closeAbout: () => set({ aboutOpen: false }),
  openRecommendedModels: () => set({ recommendedModelsOpen: true }),
  closeRecommendedModels: () => set({ recommendedModelsOpen: false }),
  openTextModels: () => set({ textModelsOpen: true }),
  closeTextModels: () => set({ textModelsOpen: false })
}))
