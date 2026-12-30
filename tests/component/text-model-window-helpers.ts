import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

/**
 * Built-in AI · Text's model window: one list of rows, and beside it the page of the model marked, which holds
 * that model's card. A test that reads or presses something of a card opens its page first, as a user does.
 */
type User = ReturnType<typeof userEvent.setup>

export const textModelRow = (id: string): Promise<HTMLElement> => screen.findByTestId(`local-enhancer-models-option-${id}`)

/** Opens a model's page and answers it. */
export async function showTextModel(id: string, user: User = userEvent.setup()): Promise<HTMLElement> {
  await user.click(await textModelRow(id))
  return screen.getByTestId('local-enhancer-models-page')
}

/** Goes to one of the window's three tabs. */
export async function showTextModelsTab(tab: 'models' | 'computer' | 'search', user: User = userEvent.setup()): Promise<void> {
  await user.click(await screen.findByTestId(`local-enhancer-models-view-${tab}`))
}

/** The ids of the models listed, of one group or of all, in the order on screen. */
export function textModelIds(group?: 'here' | 'unfinished' | 'away' | 'older' | 'all'): string[] {
  const root = screen.queryByTestId(group === undefined ? 'local-enhancer-models-list' : `local-enhancer-models-group-${group}`)
  if (root === null) return []
  return within(root)
    .queryAllByRole('option')
    .map((row) => (row.getAttribute('data-testid') ?? '').replace('local-enhancer-models-option-', ''))
}
