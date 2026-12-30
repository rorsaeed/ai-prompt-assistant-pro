import { describe, expect, it } from 'vitest'
import { BUILT_IN_AI_NAME, LEGACY_LOCAL_ENHANCER_LABEL, LOCAL_ENHANCER_LABEL, LOCAL_ENHANCER_PROVIDER_ID, providerLabel } from '@shared/config'
import { customProviderNameProblem } from '@shared/custom-providers'

/** The app's own engine is shown as Built-in AI · Text; its old name stays reserved. */
describe('the Built-in AI name', () => {
  it('derives its name from the family name', () => {
    expect(LOCAL_ENHANCER_LABEL).toBe(`${BUILT_IN_AI_NAME} · Text`)
    expect(providerLabel(LOCAL_ENHANCER_PROVIDER_ID)).toBe('Built-in AI · Text')
  })

  it('keeps the Local Enhancer’s old name its own: no custom provider takes it', () => {
    const others = [{ id: LOCAL_ENHANCER_PROVIDER_ID, label: LOCAL_ENHANCER_LABEL }]
    expect(customProviderNameProblem(LEGACY_LOCAL_ENHANCER_LABEL, 'My Server', others)).toBe('A provider with this name already exists')
    expect(customProviderNameProblem('built-in ai · text', 'My Server', others)).toBe('A provider with this name already exists')
    expect(customProviderNameProblem('Studio Box', 'My Server', others)).toBeNull()
  })
})
