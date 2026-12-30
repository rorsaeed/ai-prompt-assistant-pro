import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { parseArgs } from 'node:util'
import {
  APP_ICON_OUTPUT,
  APP_ICON_SIZES,
  APP_ICON_SMALL_SOURCE,
  APP_ICON_SOURCE,
  renderAppIco,
  renderAppIconPng,
  type AppIconDrawings
} from './build'

/**
 * Regenerates the app icon from its two drawings, from the repository root:
 *
 *   node .app-icon/build.cjs [--preview <folder>]
 *
 * It writes `resources/app-icon.ico`. `--preview` also writes one PNG per size into a
 * folder, to look at the small sizes before committing the result.
 */
function main(): void {
  const { values } = parseArgs({ options: { preview: { type: 'string' } } })
  const drawings: AppIconDrawings = {
    full: readFileSync(resolve(APP_ICON_SOURCE), 'utf8'),
    small: readFileSync(resolve(APP_ICON_SMALL_SOURCE), 'utf8')
  }

  const output = resolve(APP_ICON_OUTPUT)
  const ico = renderAppIco(drawings)
  writeFileSync(output, ico)
  console.log(`Wrote ${output} (${ico.length} bytes, sizes ${APP_ICON_SIZES.join(', ')}).`)

  if (values.preview !== undefined) {
    const folder = resolve(values.preview)
    mkdirSync(folder, { recursive: true })
    for (const size of APP_ICON_SIZES) {
      writeFileSync(join(folder, `app-icon-${size}.png`), renderAppIconPng(drawings, size))
    }
    console.log(`Wrote ${APP_ICON_SIZES.length} previews to ${folder}.`)
  }
}

try {
  main()
} catch (error: unknown) {
  console.error(error instanceof Error ? error.message : String(error))
  process.exitCode = 1
}
