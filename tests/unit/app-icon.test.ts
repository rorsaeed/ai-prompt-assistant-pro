import { existsSync, readFileSync, readdirSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
  APP_ICON_OUTPUT,
  APP_ICON_SIZES,
  APP_ICON_SMALL_MAX_SIZE,
  APP_ICON_SMALL_SOURCE,
  APP_ICON_SOURCE,
  renderAppIco
} from '../../tools/app-icon/build'
import { bitmapFromRgba, encodeIco, readIcoDirectory } from '../../tools/app-icon/ico'

/**
 * the app has one icon. Its two drawings are in the renderer's assets, and
 * `resources/app-icon.ico` is generated from them (`npm run icon:build`) for the
 * executable, the installer and every window. This holds the generated file to the
 * drawings, and the places that must carry the icon to carrying it.
 */

const drawings = {
  full: readFileSync(APP_ICON_SOURCE, 'utf8'),
  small: readFileSync(APP_ICON_SMALL_SOURCE, 'utf8')
}
const committed = readFileSync(APP_ICON_OUTPUT)

describe('the .ico container', () => {
  it('round-trips a directory of bitmaps and a PNG', () => {
    const png = Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), Buffer.alloc(24)])
    const file = encodeIco([
      { size: 16, payload: bitmapFromRgba(16, new Uint8Array(16 * 16 * 4)) },
      { size: 256, payload: png }
    ])
    const entries = readIcoDirectory(file)
    expect(entries.map((entry) => [entry.width, entry.height, entry.png])).toEqual([
      [16, 16, false],
      [256, 256, true]
    ])
    expect((entries[0]?.offset ?? 0) + (entries[0]?.byteLength ?? 0)).toBe(entries[1]?.offset)
    expect((entries[1]?.offset ?? 0) + (entries[1]?.byteLength ?? 0)).toBe(file.length)
  })

  it('stores a bitmap bottom-up in BGRA with a mask bit for each clear pixel', () => {
    // Two pixels by two: the top row is opaque red then clear, the bottom row opaque blue twice.
    const rgba = Uint8Array.from([255, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 255, 0, 0, 255, 255])
    const bitmap = bitmapFromRgba(2, rgba)
    expect(bitmap.readUInt32LE(0)).toBe(40)
    expect(bitmap.readInt32LE(4)).toBe(2)
    expect(bitmap.readInt32LE(8)).toBe(4)
    expect(bitmap.readUInt16LE(14)).toBe(32)
    // The first stored row is the image's bottom row.
    expect([...bitmap.subarray(40, 48)]).toEqual([255, 0, 0, 255, 255, 0, 0, 255])
    expect([...bitmap.subarray(48, 56)]).toEqual([0, 0, 255, 255, 0, 0, 0, 0])
    // One 4-byte mask row per image row: nothing clear at the bottom, the second pixel at the top.
    expect([...bitmap.subarray(56, 64)]).toEqual([0, 0, 0, 0, 0b0100_0000, 0, 0, 0])
  })

  it('refuses bytes that are not an icon', () => {
    expect(() => readIcoDirectory(Buffer.from('not an icon'))).toThrow('Not an .ico file.')
    expect(() => bitmapFromRgba(4, new Uint8Array(3))).toThrow()
    expect(() => encodeIco([])).toThrow()
  })
})

describe('resources/app-icon.ico', () => {
  it('carries every size, as 32-bit images, with 256 as a PNG', () => {
    const entries = readIcoDirectory(committed)
    expect(entries.map((entry) => entry.width)).toEqual([...APP_ICON_SIZES])
    for (const entry of entries) {
      expect(entry.height, `${entry.width}px`).toBe(entry.width)
      expect(entry.bitCount, `${entry.width}px`).toBe(32)
      expect(entry.png, `${entry.width}px`).toBe(entry.width === 256)
    }
  })

  it('is what the two drawings render to, so a changed drawing needs `npm run icon:build`', () => {
    expect(renderAppIco(drawings).equals(committed)).toBe(true)
  })

  it('draws the small sizes from the small drawing', () => {
    // Swapping the drawings changes the file: each one is really used for its own sizes.
    expect(renderAppIco({ full: drawings.small, small: drawings.full }).equals(committed)).toBe(false)
    expect(APP_ICON_SIZES.some((size) => size <= APP_ICON_SMALL_MAX_SIZE)).toBe(true)
    expect(APP_ICON_SIZES.some((size) => size > APP_ICON_SMALL_MAX_SIZE)).toBe(true)
  })
})

describe('where the icon is worn', () => {
  it('is the executable and installer icon in electron-builder.yml, and ships in resources/', () => {
    const config = readFileSync('electron-builder.yml', 'utf8').replace(/\r\n/g, '\n')
    const win = /^win:\n((?: {2}.*\n|\n)+)/m.exec(config)?.[1] ?? ''
    expect(win).toMatch(new RegExp(`^ {2}icon: ${APP_ICON_OUTPUT}$`, 'm'))
    expect(existsSync(APP_ICON_OUTPUT)).toBe(true)
    // `resources/` is shipped beside the asar, which is where MAIN reads the icon from.
    expect(config).toMatch(/^extraResources:\n {2}- from: resources\n {4}to: resources$/m)
    expect(APP_ICON_OUTPUT.startsWith('resources/')).toBe(true)
  })

  it('is given to every window MAIN opens', () => {
    const mainDir = join('src', 'main')
    const opened: string[] = []
    for (const name of readdirSync(mainDir, { recursive: true, encoding: 'utf8' })) {
      if (!name.endsWith('.ts')) continue
      const source = readFileSync(join(mainDir, name), 'utf8')
      const windows = source.match(/new BrowserWindow\(/g)?.length ?? 0
      if (windows === 0) continue
      opened.push(name)
      expect(source.match(/\.\.\.windowIconOptions\(\)/g)?.length ?? 0, name).toBe(windows)
    }
    expect(opened.length).toBeGreaterThan(0)
  })

  it('switches drawing at the same size in the renderer as in the generator', () => {
    const component = readFileSync(join('src', 'renderer', 'src', 'components', 'ui', 'AppIcon.tsx'), 'utf8')
    expect(component).toMatch(new RegExp(`^export const APP_ICON_SMALL_MAX = ${APP_ICON_SMALL_MAX_SIZE}\\r?$`, 'm'))
  })
})
