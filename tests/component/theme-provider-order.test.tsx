import { act, render } from '@testing-library/react'
import { useLayoutEffect } from 'react'
import { beforeEach, describe, expect, it } from 'vitest'
import { defaultConfig, redactConfig, type DesignStyle } from '@shared/config'
import { useConfigStore } from '@/stores/config'
import { ThemeProvider } from '@/theme/ThemeProvider'
import { layoutFor, useDesignLayout } from '@/theme/layout'

/**
 * the design is on `<html>` before any component measures itself.
 *
 * Components that size themselves from the DOM (the composers' auto-grow, every
 * `TextArea`) measure in a layout effect, keyed on the active design's row of the
 * layout table. React runs a child's layout effects before its parent's, so if
 * `ThemeProvider` applied `data-design` in a layout effect of its own, a child would
 * measure the new design's text with the old design's static type (font size,
 * padding), and keep that height until its content changed. In the real app that
 * left a Chat composer switched from Workbench to Signal taller than a fresh one.
 */

function configFor(design: DesignStyle): ReturnType<typeof redactConfig> {
  return redactConfig({ ...defaultConfig(), design_style: design, theme_mode: 'light' })
}

/** Records, each time its layout row changes, which row it got and what `<html>` said. */
function MeasuringChild({ seen }: { seen: string[] }): null {
  const layout = useDesignLayout()
  useLayoutEffect(() => {
    const row = layout === layoutFor('signal') ? 'signal' : 'workbench'
    seen.push(`${row} row, html ${document.documentElement.dataset['design'] ?? 'unset'}`)
  }, [layout, seen])
  return null
}

beforeEach(() => {
  delete document.documentElement.dataset['design']
  useConfigStore.setState({ config: null })
})

describe('ThemeProvider applies the design before children measure', () => {
  it('has data-design in place for the first layout effect below it', () => {
    useConfigStore.setState({ config: configFor('workbench') })
    const seen: string[] = []
    render(
      <ThemeProvider>
        <MeasuringChild seen={seen} />
      </ThemeProvider>
    )
    expect(seen).toEqual(['workbench row, html workbench'])
  })

  it('has the new data-design in place when a switch re-runs a child layout effect, both ways', () => {
    useConfigStore.setState({ config: configFor('workbench') })
    const seen: string[] = []
    render(
      <ThemeProvider>
        <MeasuringChild seen={seen} />
      </ThemeProvider>
    )
    act(() => useConfigStore.setState({ config: configFor('signal') }))
    act(() => useConfigStore.setState({ config: configFor('workbench') }))
    expect(seen).toEqual([
      'workbench row, html workbench',
      'signal row, html signal',
      'workbench row, html workbench'
    ])
  })
})
