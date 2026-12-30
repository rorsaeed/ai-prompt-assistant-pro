import { LOCAL_ENHANCER_LABEL } from '@shared/config'
import { useConfigStore } from '../../stores/config'
import { showSnackbar } from '../ui/Snackbar'

/** What a choice adds to its toast; nothing, most of the time. */
export type ModelChoiceAnswer = string | undefined

/** Whose choice the model list's *Use this model* makes. */
export interface ModelListChoice {
  /** Told after *Use this model* stored the app's own choice (the settings dialog follows it in its own form). */
  readonly onUse?: (id: string) => void
  /**
   * Makes the choice in place of the app's own. A picker that chooses for one part of the app (a studio's
   * override, the summaries' model) gives its own, so the list it opens never changes Chat's model. `null`: the opener
   * chooses nothing, and *Use this model* is not drawn.
   *
   * It may answer a promise, which is waited for before the choice is said to be made; and a sentence, when the
   * model chosen is not what the user would take it for (Chat is on another provider).
   */
  readonly onChoose?: ((id: string) => ModelChoiceAnswer | Promise<ModelChoiceAnswer>) | null
}

/** *Use this model*: the opener's own choice where it makes one, else the app's (Chat's). */
export async function chooseThisModel(id: string, name: string, { onUse, onChoose }: ModelListChoice): Promise<void> {
  if (onChoose === null) return
  try {
    if (onChoose !== undefined) {
      const more = await onChoose(id)
      showSnackbar(more === undefined ? `${name} is chosen.` : `${name} is now the model of ${LOCAL_ENHANCER_LABEL}. ${more}`)
      return
    }
    await useConfigStore.getState().patch({ localEnhancer: { modelId: id } })
    onUse?.(id)
    showSnackbar(`${name} is now the model of ${LOCAL_ENHANCER_LABEL}.`)
  } catch (cause) {
    showSnackbar(`${name} could not be chosen: ${cause instanceof Error ? cause.message : String(cause)}`)
  }
}
