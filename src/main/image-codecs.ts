import { deflateSync, inflateSync } from 'node:zlib'

/**
 * The image codecs the SVG exports need, written against `node:zlib` rather
 * than pulled in as a dependency.
 *
 * The Flutter original reaches for `package:image` — `img.decodePng`,
 * `img.encodeGif`, `img.encodePng` — run
 * inside a `compute` isolate so the UI does not freeze. There is no
 * equivalent in the approved Electron stack, and the two operations actually
 * used are narrow: decode the PNGs the preview frame captured, then re-emit them
 * as an animated GIF or an animated PNG. Both are implemented here, in MAIN, so
 * the renderer never does the work either.
 *
 * Scope is deliberately the smallest that covers the input: Chromium's
 * `canvas.toDataURL('image/png')` always emits 8-bit, non-interlaced PNG, so the
 * decoder handles bit depth 8 and colour types 0/2/3/4/6 and refuses anything
 * else rather than guessing.
 */

export interface RasterImage {
  width: number
  height: number
  /** Row-major RGBA, 4 bytes per pixel. */
  rgba: Uint8Array
}

const PNG_SIGNATURE = Uint8Array.from([137, 80, 78, 71, 13, 10, 26, 10])

// ── CRC-32, as PNG defines it ──

const CRC_TABLE = ((): Uint32Array => {
  const table = new Uint32Array(256)
  for (let n = 0; n < 256; n += 1) {
    let c = n
    for (let k = 0; k < 8; k += 1) c = (c & 1) === 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1
    table[n] = c >>> 0
  }
  return table
})()

function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff
  for (let i = 0; i < bytes.length; i += 1) {
    c = (CRC_TABLE[(c ^ (bytes[i] as number)) & 0xff] as number) ^ (c >>> 8)
  }
  return (c ^ 0xffffffff) >>> 0
}

function u32(value: number): Uint8Array {
  return Uint8Array.from([
    (value >>> 24) & 0xff,
    (value >>> 16) & 0xff,
    (value >>> 8) & 0xff,
    value & 0xff
  ])
}

function u16be(value: number): Uint8Array {
  return Uint8Array.from([(value >>> 8) & 0xff, value & 0xff])
}

function concat(parts: readonly Uint8Array[]): Uint8Array {
  let total = 0
  for (const part of parts) total += part.length
  const out = new Uint8Array(total)
  let offset = 0
  for (const part of parts) {
    out.set(part, offset)
    offset += part.length
  }
  return out
}

function chunk(type: string, data: Uint8Array): Uint8Array {
  const typeBytes = Uint8Array.from(type, (ch) => ch.charCodeAt(0))
  const body = concat([typeBytes, data])
  return concat([u32(data.length), body, u32(crc32(body))])
}

// ══════════════════════════════════════════════════════════
// PNG decode
// ══════════════════════════════════════════════════════════

const CHANNELS_BY_COLOR_TYPE: Record<number, number> = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 }

/** `img.decodePng` for the subset Chromium emits. */
export function decodePng(bytes: Uint8Array): RasterImage {
  for (let i = 0; i < PNG_SIGNATURE.length; i += 1) {
    if (bytes[i] !== PNG_SIGNATURE[i]) throw new Error('Not a PNG file')
  }

  let offset = PNG_SIGNATURE.length
  let width = 0
  let height = 0
  let bitDepth = 0
  let colorType = 0
  let interlace = 0
  let palette: Uint8Array | null = null
  let paletteAlpha: Uint8Array | null = null
  const idat: Uint8Array[] = []
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)

  while (offset + 8 <= bytes.length) {
    const length = view.getUint32(offset)
    const type = String.fromCharCode(
      bytes[offset + 4] as number,
      bytes[offset + 5] as number,
      bytes[offset + 6] as number,
      bytes[offset + 7] as number
    )
    const dataStart = offset + 8
    const data = bytes.subarray(dataStart, dataStart + length)

    if (type === 'IHDR') {
      width = view.getUint32(dataStart)
      height = view.getUint32(dataStart + 4)
      bitDepth = data[8] as number
      colorType = data[9] as number
      interlace = data[12] as number
    } else if (type === 'PLTE') {
      palette = data.slice()
    } else if (type === 'tRNS') {
      paletteAlpha = data.slice()
    } else if (type === 'IDAT') {
      idat.push(data.slice())
    } else if (type === 'IEND') {
      break
    }

    offset = dataStart + length + 4
  }

  if (bitDepth !== 8) throw new Error(`Unsupported PNG bit depth ${bitDepth}`)
  if (interlace !== 0) throw new Error('Interlaced PNG is not supported')
  const channels = CHANNELS_BY_COLOR_TYPE[colorType]
  if (channels === undefined) throw new Error(`Unsupported PNG colour type ${colorType}`)

  const raw = new Uint8Array(inflateSync(Buffer.from(concat(idat))))
  const bytesPerPixel = channels
  const stride = width * bytesPerPixel
  const pixels = new Uint8Array(stride * height)

  // Undo the per-scanline filters (PNG spec §9.2).
  let source = 0
  for (let y = 0; y < height; y += 1) {
    const filter = raw[source] as number
    source += 1
    const rowStart = y * stride
    const priorStart = rowStart - stride
    for (let x = 0; x < stride; x += 1) {
      const value = raw[source + x] as number
      const left = x >= bytesPerPixel ? (pixels[rowStart + x - bytesPerPixel] as number) : 0
      const up = y > 0 ? (pixels[priorStart + x] as number) : 0
      const upLeft =
        y > 0 && x >= bytesPerPixel ? (pixels[priorStart + x - bytesPerPixel] as number) : 0
      let out: number
      switch (filter) {
        case 0:
          out = value
          break
        case 1:
          out = value + left
          break
        case 2:
          out = value + up
          break
        case 3:
          out = value + ((left + up) >> 1)
          break
        case 4:
          out = value + paeth(left, up, upLeft)
          break
        default:
          throw new Error(`Unknown PNG filter ${filter}`)
      }
      pixels[rowStart + x] = out & 0xff
    }
    source += stride
  }

  const rgba = new Uint8Array(width * height * 4)
  for (let i = 0, p = 0; i < width * height; i += 1, p += 4) {
    const base = i * bytesPerPixel
    switch (colorType) {
      case 0: {
        const g = pixels[base] as number
        rgba[p] = g
        rgba[p + 1] = g
        rgba[p + 2] = g
        rgba[p + 3] = 255
        break
      }
      case 2:
        rgba[p] = pixels[base] as number
        rgba[p + 1] = pixels[base + 1] as number
        rgba[p + 2] = pixels[base + 2] as number
        rgba[p + 3] = 255
        break
      case 3: {
        const index = pixels[base] as number
        if (palette === null) throw new Error('Indexed PNG without a palette')
        rgba[p] = palette[index * 3] as number
        rgba[p + 1] = palette[index * 3 + 1] as number
        rgba[p + 2] = palette[index * 3 + 2] as number
        rgba[p + 3] = paletteAlpha === null ? 255 : (paletteAlpha[index] ?? 255)
        break
      }
      case 4: {
        const g = pixels[base] as number
        rgba[p] = g
        rgba[p + 1] = g
        rgba[p + 2] = g
        rgba[p + 3] = pixels[base + 1] as number
        break
      }
      default:
        rgba[p] = pixels[base] as number
        rgba[p + 1] = pixels[base + 1] as number
        rgba[p + 2] = pixels[base + 2] as number
        rgba[p + 3] = pixels[base + 3] as number
        break
    }
  }

  return { width, height, rgba }
}

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c
  const pa = Math.abs(p - a)
  const pb = Math.abs(p - b)
  const pc = Math.abs(p - c)
  if (pa <= pb && pa <= pc) return a
  if (pb <= pc) return b
  return c
}

// ══════════════════════════════════════════════════════════
// PNG encode
// ══════════════════════════════════════════════════════════

/** Filter-0 scanlines, deflated — what both `encodePng` and the APNG path emit. */
function deflateRgba(image: RasterImage): Uint8Array {
  const stride = image.width * 4
  const raw = new Uint8Array((stride + 1) * image.height)
  for (let y = 0; y < image.height; y += 1) {
    raw[y * (stride + 1)] = 0
    raw.set(image.rgba.subarray(y * stride, y * stride + stride), y * (stride + 1) + 1)
  }
  return new Uint8Array(deflateSync(Buffer.from(raw), { level: 9 }))
}

function ihdr(width: number, height: number): Uint8Array {
  return chunk(
    'IHDR',
    concat([u32(width), u32(height), Uint8Array.from([8, 6, 0, 0, 0])])
  )
}

export function encodePng(image: RasterImage): Uint8Array {
  return concat([
    PNG_SIGNATURE,
    ihdr(image.width, image.height),
    chunk('IDAT', deflateRgba(image)),
    chunk('IEND', new Uint8Array(0))
  ])
}

// ══════════════════════════════════════════════════════════
// APNG encode — `img.encodePng` on a multi-frame image
// ══════════════════════════════════════════════════════════

/**
 * `frame.frameDuration = 100` — 100 ms
 * per frame, i.e. 10 fps playback regardless of how long the source animation
 * ran. Reproduced exactly; calls out that a 3-second
 * animation therefore exports as a 2.4-second GIF.
 */
export const FRAME_DURATION_MS = 100

/**
 * Assembles an animated PNG. Every frame is full-size with `dispose_op = NONE`
 * and `blend_op = SOURCE`, so each one replaces the last outright — which is
 * what a re-rasterised SVG frame is.
 */
export function encodeApng(frames: readonly RasterImage[]): Uint8Array {
  if (frames.length === 0) throw new Error('Failed to decode frames')
  const first = frames[0] as RasterImage
  const parts: Uint8Array[] = [PNG_SIGNATURE, ihdr(first.width, first.height)]

  parts.push(chunk('acTL', concat([u32(frames.length), u32(0)])))

  let sequence = 0
  frames.forEach((frame, index) => {
    parts.push(
      chunk(
        'fcTL',
        concat([
          u32(sequence),
          u32(frame.width),
          u32(frame.height),
          u32(0),
          u32(0),
          u16be(FRAME_DURATION_MS),
          u16be(1000),
          Uint8Array.from([0, 0])
        ])
      )
    )
    sequence += 1

    const data = deflateRgba(frame)
    if (index === 0) {
      parts.push(chunk('IDAT', data))
    } else {
      parts.push(chunk('fdAT', concat([u32(sequence), data])))
      sequence += 1
    }
  })

  parts.push(chunk('IEND', new Uint8Array(0)))
  return concat(parts)
}

// ══════════════════════════════════════════════════════════
// GIF encode — `img.encodeGif` on a multi-frame image
// ══════════════════════════════════════════════════════════

/**
 * Palette index 0 is reserved for fully-transparent pixels, so an SVG drawn on a
 * transparent canvas keeps its background instead of turning black. That leaves
 * 255 entries for colour.
 */
const TRANSPARENT_INDEX = 0
const MAX_COLORS = 256

interface Bucket {
  colors: number[]
  counts: number[]
}

/**
 * Median-cut quantisation over a 15-bit (5 bits per channel) histogram of every
 * frame, producing one palette shared by the whole animation.
 *
 * `package:image` uses NeuQuant with Floyd–Steinberg dithering by default, so
 * the two will not agree pixel-for-pixel. That divergence is unavoidable and
 * unobservable in any golden the port keeps — it is an exported artefact, not a
 * rendered surface — and it is recorded in the ledger rather than papered over.
 */
export function buildGifPalette(frames: readonly RasterImage[]): Uint8Array {
  const histogram = new Uint32Array(1 << 15)
  for (const frame of frames) {
    const { rgba } = frame
    for (let p = 0; p < rgba.length; p += 4) {
      if ((rgba[p + 3] as number) < 128) continue
      const bin = binOf(rgba[p] as number, rgba[p + 1] as number, rgba[p + 2] as number)
      histogram[bin] = (histogram[bin] as number) + 1
    }
  }

  const colors: number[] = []
  const counts: number[] = []
  for (let bin = 0; bin < histogram.length; bin += 1) {
    const count = histogram[bin] as number
    if (count === 0) continue
    colors.push(bin)
    counts.push(count)
  }

  const palette = new Uint8Array(MAX_COLORS * 3)
  if (colors.length === 0) return palette

  let buckets: Bucket[] = [{ colors, counts }]
  while (buckets.length < MAX_COLORS - 1) {
    let widestIndex = -1
    let widestRange = 0
    let widestChannel = 0
    buckets.forEach((bucket, index) => {
      if (bucket.colors.length < 2) return
      for (let channel = 0; channel < 3; channel += 1) {
        let min = 32
        let max = -1
        for (const bin of bucket.colors) {
          const value = channelOf(bin, channel)
          if (value < min) min = value
          if (value > max) max = value
        }
        const range = max - min
        if (range > widestRange) {
          widestRange = range
          widestIndex = index
          widestChannel = channel
        }
      }
    })
    if (widestIndex < 0) break

    const target = buckets[widestIndex] as Bucket
    const order = target.colors
      .map((bin, i) => ({ bin, count: target.counts[i] as number }))
      .sort((a, b) => channelOf(a.bin, widestChannel) - channelOf(b.bin, widestChannel))
    const half = Math.max(1, Math.floor(order.length / 2))
    const left = order.slice(0, half)
    const right = order.slice(half)
    if (right.length === 0) break
    buckets = [
      ...buckets.slice(0, widestIndex),
      { colors: left.map((e) => e.bin), counts: left.map((e) => e.count) },
      { colors: right.map((e) => e.bin), counts: right.map((e) => e.count) },
      ...buckets.slice(widestIndex + 1)
    ]
  }

  buckets.forEach((bucket, index) => {
    let r = 0
    let g = 0
    let b = 0
    let total = 0
    bucket.colors.forEach((bin, i) => {
      const weight = bucket.counts[i] as number
      r += channelOf(bin, 0) * weight
      g += channelOf(bin, 1) * weight
      b += channelOf(bin, 2) * weight
      total += weight
    })
    if (total === 0) return
    const slot = (index + 1) * 3
    // The histogram bins 5 bits per channel, so an averaged bin value is 0–31
    // and has to be scaled back to 0–255.
    palette[slot] = expandBin(r / total)
    palette[slot + 1] = expandBin(g / total)
    palette[slot + 2] = expandBin(b / total)
  })

  return palette
}

function expandBin(value: number): number {
  return Math.min(255, Math.max(0, Math.round((value * 255) / 31)))
}

function binOf(r: number, g: number, b: number): number {
  return ((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3)
}

function channelOf(bin: number, channel: number): number {
  if (channel === 0) return (bin >> 10) & 31
  if (channel === 1) return (bin >> 5) & 31
  return bin & 31
}

/** Nearest palette entry per 15-bit bin, memoised so the search runs ≤32768 times. */
function nearestIndexTable(palette: Uint8Array): Uint8Array {
  const table = new Uint8Array(1 << 15)
  for (let bin = 0; bin < table.length; bin += 1) {
    const r = expandBin((bin >> 10) & 31)
    const g = expandBin((bin >> 5) & 31)
    const b = expandBin(bin & 31)
    let best = 1
    let bestDistance = Number.POSITIVE_INFINITY
    for (let index = 1; index < MAX_COLORS; index += 1) {
      const dr = r - (palette[index * 3] as number)
      const dg = g - (palette[index * 3 + 1] as number)
      const db = b - (palette[index * 3 + 2] as number)
      const distance = dr * dr + dg * dg + db * db
      if (distance < bestDistance) {
        bestDistance = distance
        best = index
      }
    }
    table[bin] = best
  }
  return table
}

/** GIF's variable-width LZW, packed into 255-byte sub-blocks. */
export function lzwEncode(indices: Uint8Array, minCodeSize: number): Uint8Array {
  const clearCode = 1 << minCodeSize
  const endCode = clearCode + 1
  let codeSize = minCodeSize + 1
  let nextCode = endCode + 1
  let dictionary = new Map<number, number>()

  const bytes: number[] = []
  let bitBuffer = 0
  let bitCount = 0

  const emit = (code: number): void => {
    bitBuffer |= code << bitCount
    bitCount += codeSize
    while (bitCount >= 8) {
      bytes.push(bitBuffer & 0xff)
      bitBuffer >>= 8
      bitCount -= 8
    }
  }

  emit(clearCode)
  let prefix = indices.length === 0 ? -1 : (indices[0] as number)
  for (let i = 1; i < indices.length; i += 1) {
    const next = indices[i] as number
    const key = (prefix << 8) | next
    const existing = dictionary.get(key)
    if (existing !== undefined) {
      prefix = existing
      continue
    }
    emit(prefix)
    if (nextCode < 4096) {
      dictionary.set(key, nextCode)
      nextCode += 1
      if (nextCode > 1 << codeSize && codeSize < 12) codeSize += 1
    } else {
      emit(clearCode)
      dictionary = new Map<number, number>()
      codeSize = minCodeSize + 1
      nextCode = endCode + 1
    }
    prefix = next
  }
  if (prefix >= 0) emit(prefix)
  emit(endCode)
  if (bitCount > 0) bytes.push(bitBuffer & 0xff)

  // Sub-block framing: a length byte then up to 255 data bytes, terminated by 0.
  const out: number[] = []
  for (let i = 0; i < bytes.length; i += 255) {
    const slice = bytes.slice(i, i + 255)
    out.push(slice.length, ...slice)
  }
  out.push(0)
  return Uint8Array.from(out)
}

function u16le(value: number): number[] {
  return [value & 0xff, (value >>> 8) & 0xff]
}

/** `img.encodeGif` — one shared palette, infinite loop, 100 ms per frame. */
export function encodeGif(frames: readonly RasterImage[]): Uint8Array {
  if (frames.length === 0) throw new Error('Failed to decode frames')
  const first = frames[0] as RasterImage
  const palette = buildGifPalette(frames)
  const nearest = nearestIndexTable(palette)

  const bytes: number[] = []
  for (const ch of 'GIF89a') bytes.push(ch.charCodeAt(0))

  // Logical screen descriptor: global colour table, 8 bits per channel, 256 entries.
  bytes.push(...u16le(first.width), ...u16le(first.height), 0xf7, TRANSPARENT_INDEX, 0)
  bytes.push(...palette)

  // NETSCAPE2.0 looping extension — `repeat: 0`, i.e. forever.
  bytes.push(0x21, 0xff, 0x0b)
  for (const ch of 'NETSCAPE2.0') bytes.push(ch.charCodeAt(0))
  bytes.push(0x03, 0x01, 0x00, 0x00, 0x00)

  const delayCentiseconds = Math.round(FRAME_DURATION_MS / 10)
  for (const frame of frames) {
    // Graphic control extension: disposal 2 (restore to background) so a frame
    // with transparency does not composite over its predecessor.
    bytes.push(0x21, 0xf9, 0x04, 0x09, ...u16le(delayCentiseconds), TRANSPARENT_INDEX, 0x00)
    bytes.push(0x2c, ...u16le(0), ...u16le(0), ...u16le(frame.width), ...u16le(frame.height), 0x00)

    const indices = new Uint8Array(frame.width * frame.height)
    const { rgba } = frame
    for (let i = 0, p = 0; i < indices.length; i += 1, p += 4) {
      if ((rgba[p + 3] as number) < 128) {
        indices[i] = TRANSPARENT_INDEX
        continue
      }
      indices[i] = nearest[
        binOf(rgba[p] as number, rgba[p + 1] as number, rgba[p + 2] as number)
      ] as number
    }

    bytes.push(8)
    bytes.push(...lzwEncode(indices, 8))
  }

  bytes.push(0x3b)
  return Uint8Array.from(bytes)
}

/**
 * `_encodeGifIsolate` / `_encodeApngIsolate`,
 * including the `if (frame == null) continue` that silently drops a frame the
 * decoder rejects and the `Failed to decode frames` throw when none survive.
 */
export function decodeFrames(frames: readonly Uint8Array[]): RasterImage[] {
  const decoded: RasterImage[] = []
  for (const bytes of frames) {
    try {
      decoded.push(decodePng(bytes))
    } catch {
      // `img.decodePng` returns null for anything it cannot read and the Dart
      // loop skips it without reporting.
      continue
    }
  }
  return decoded
}
