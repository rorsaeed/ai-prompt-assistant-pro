/**
 * The Windows `.ico` container: a directory of images, one per size.
 *
 * Sizes below 256 are stored as 32-bit device-independent bitmaps, the form every
 * reader of the format accepts (the resource compiler, NSIS, the shell); 256 is stored
 * as a PNG, which is how the format has carried that size since Windows Vista.
 */

const ICON_DIR_BYTES = 6
const ICON_DIR_ENTRY_BYTES = 16
const BITMAP_INFO_HEADER_BYTES = 40
const PNG_SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])

/** One image of an icon: its edge in pixels and its stored bytes (a bitmap or a PNG). */
export interface IcoImage {
  size: number
  payload: Buffer
}

/** One row of an icon's directory, as `readIcoDirectory` reports it. */
export interface IcoDirectoryEntry {
  width: number
  height: number
  bitCount: number
  byteLength: number
  offset: number
  png: boolean
}

/**
 * A square image as an icon bitmap: a `BITMAPINFOHEADER`, the pixels bottom-up in BGRA,
 * then the 1-bit transparency mask. `rgba` is straight (not premultiplied) alpha, row by
 * row from the top.
 */
export function bitmapFromRgba(size: number, rgba: Uint8Array): Buffer {
  if (rgba.length !== size * size * 4) {
    throw new Error(`A ${size}px image needs ${size * size * 4} bytes of RGBA, not ${rgba.length}.`)
  }
  const pixelBytes = size * size * 4
  const maskRowBytes = Math.ceil(size / 32) * 4
  const out = Buffer.alloc(BITMAP_INFO_HEADER_BYTES + pixelBytes + maskRowBytes * size)

  out.writeUInt32LE(BITMAP_INFO_HEADER_BYTES, 0)
  out.writeInt32LE(size, 4)
  // The height counts the colour rows and the mask rows together.
  out.writeInt32LE(size * 2, 8)
  out.writeUInt16LE(1, 12)
  out.writeUInt16LE(32, 14)
  out.writeUInt32LE(pixelBytes, 20)

  for (let y = 0; y < size; y += 1) {
    const sourceRow = (size - 1 - y) * size * 4
    const targetRow = BITMAP_INFO_HEADER_BYTES + y * size * 4
    const maskRow = BITMAP_INFO_HEADER_BYTES + pixelBytes + y * maskRowBytes
    for (let x = 0; x < size; x += 1) {
      const source = sourceRow + x * 4
      const target = targetRow + x * 4
      const alpha = rgba[source + 3] ?? 0
      out[target] = rgba[source + 2] ?? 0
      out[target + 1] = rgba[source + 1] ?? 0
      out[target + 2] = rgba[source] ?? 0
      out[target + 3] = alpha
      if (alpha === 0) {
        const maskByte = maskRow + (x >> 3)
        out[maskByte] = (out[maskByte] ?? 0) | (0x80 >> (x & 7))
      }
    }
  }
  return out
}

/** The images as one `.ico` file, in the order given. */
export function encodeIco(images: readonly IcoImage[]): Buffer {
  if (images.length === 0) throw new Error('An icon needs at least one image.')
  const header = Buffer.alloc(ICON_DIR_BYTES + ICON_DIR_ENTRY_BYTES * images.length)
  header.writeUInt16LE(0, 0)
  header.writeUInt16LE(1, 2)
  header.writeUInt16LE(images.length, 4)

  let offset = header.length
  images.forEach((image, index) => {
    if (!Number.isInteger(image.size) || image.size < 1 || image.size > 256) {
      throw new Error(`An icon image is 1 to 256 pixels wide, not ${image.size}.`)
    }
    const entry = ICON_DIR_BYTES + ICON_DIR_ENTRY_BYTES * index
    // One byte each, so 256 is written as 0.
    header.writeUInt8(image.size === 256 ? 0 : image.size, entry)
    header.writeUInt8(image.size === 256 ? 0 : image.size, entry + 1)
    header.writeUInt16LE(1, entry + 4)
    header.writeUInt16LE(32, entry + 6)
    header.writeUInt32LE(image.payload.length, entry + 8)
    header.writeUInt32LE(offset, entry + 12)
    offset += image.payload.length
  })
  return Buffer.concat([header, ...images.map((image) => image.payload)])
}

/** The directory of an `.ico` file. Throws when the bytes are not one. */
export function readIcoDirectory(file: Buffer): IcoDirectoryEntry[] {
  if (file.length < ICON_DIR_BYTES || file.readUInt16LE(0) !== 0 || file.readUInt16LE(2) !== 1) {
    throw new Error('Not an .ico file.')
  }
  const count = file.readUInt16LE(4)
  if (file.length < ICON_DIR_BYTES + ICON_DIR_ENTRY_BYTES * count) {
    throw new Error('The .ico directory is cut short.')
  }
  const entries: IcoDirectoryEntry[] = []
  for (let index = 0; index < count; index += 1) {
    const entry = ICON_DIR_BYTES + ICON_DIR_ENTRY_BYTES * index
    const byteLength = file.readUInt32LE(entry + 8)
    const offset = file.readUInt32LE(entry + 12)
    if (offset + byteLength > file.length) throw new Error('An .ico image runs past the end of the file.')
    entries.push({
      width: file.readUInt8(entry) || 256,
      height: file.readUInt8(entry + 1) || 256,
      bitCount: file.readUInt16LE(entry + 6),
      byteLength,
      offset,
      png: file.subarray(offset, offset + PNG_SIGNATURE.length).equals(PNG_SIGNATURE)
    })
  }
  return entries
}
