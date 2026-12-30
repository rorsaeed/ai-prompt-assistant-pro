import { createReadStream, createWriteStream } from 'node:fs'
import { mkdir, open, writeFile } from 'node:fs/promises'
import { dirname, isAbsolute, join, resolve } from 'node:path'
import { Transform, type TransformCallback } from 'node:stream'
import { pipeline } from 'node:stream/promises'
import { createInflateRaw } from 'node:zlib'
import { isInside } from './path-inside'

/**
 * A ZIP reader, in Node.
 *
 * The Flutter runtime unpacks the downloaded llama.cpp archives by shelling out
 * to `powershell -Command Expand-Archive`.
 * That is three separate problems:
 *
 * 1. It spawns a **shell interpreter** to unpack a file fetched over the
 *    network. Nothing about extracting a zip needs a command language.
 * 2. `Expand-Archive` writes wherever the entry names point. A crafted archive
 *    with a `..\..\` entry escapes the target directory, and the only thing
 *    standing between that and the user's profile is the goodwill of whoever
 *    served the release.
 * 3. It is Windows-only and reports failures as a PowerShell exit code.
 *
 * This reader parses the central directory, refuses any entry that would land
 * outside the target directory, refuses encrypted entries, and streams each
 * entry through `zlib.inflateRaw` — bounded memory regardless of archive size.
 *
 *
 * Supported: stored (0) and deflate (8), the only two methods GitHub release
 * archives use, plus the ZIP64 extra field for sizes and offsets.
 */

/** `PK\x05\x06` — end of central directory. */
const EOCD_SIGNATURE = 0x06054b50
/** `PK\x06\x06` — ZIP64 end of central directory. */
const EOCD64_SIGNATURE = 0x06064b50
/** `PK\x06\x07` — ZIP64 end of central directory locator. */
const EOCD64_LOCATOR_SIGNATURE = 0x07064b50
/** `PK\x01\x02` — central directory file header. */
const CENTRAL_SIGNATURE = 0x02014b50
/** `PK\x03\x04` — local file header. */
const LOCAL_SIGNATURE = 0x04034b50

const EOCD_MIN_SIZE = 22
/** The comment field is a 16-bit length, so the EOCD starts within this window. */
const EOCD_SEARCH_WINDOW = EOCD_MIN_SIZE + 0xffff

const METHOD_STORE = 0
const METHOD_DEFLATE = 8

export interface ZipEntry {
  /** The name as recorded in the archive, forward slashes and all. */
  name: string
  compressedSize: number
  uncompressedSize: number
  compressionMethod: number
  localHeaderOffset: number
  isDirectory: boolean
  /** Bit 0 of the general-purpose flags: the entry is encrypted. */
  encrypted: boolean
  /**
   * A symbolic link: made on a Unix host (the high byte of "version made by" is 3) with the
   * file type `S_IFLNK` in the high 16 bits of the external attributes. Its data is the link's
   * target, which an extraction would write as an ordinary file.
   */
  isLink: boolean
}

/** The host byte of "version made by" for Unix, whose external attributes carry a mode. */
const HOST_UNIX = 3
const S_IFMT = 0o170000
const S_IFLNK = 0o120000

export class ZipError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'ZipError'
  }
}

/**
 * The path-traversal guard, exported so it can be tested on its own.
 *
 * Refuses an absolute name, a Windows drive-qualified name, a UNC name, a
 * backslash-separated name (`Expand-Archive` treats `a\b` as a separator on
 * Windows, so `..\..` is a real escape vector), and any `..` segment. What
 * survives is then resolved and checked against the target root, so a name that
 * is individually innocent but escapes in aggregate is caught too.
 *
 * Returns the absolute destination path.
 */
export function safeEntryPath(targetDir: string, entryName: string): string {
  if (entryName.length === 0) {
    throw new ZipError('Refusing a zip entry with an empty name.')
  }
  if (entryName.includes('\0')) {
    throw new ZipError(`Refusing a zip entry with a NUL in its name: ${entryName}`)
  }
  const normalized = entryName.replace(/\\/g, '/')
  if (normalized.startsWith('/') || isAbsolute(normalized) || /^[A-Za-z]:/.test(normalized)) {
    throw new ZipError(`Refusing an absolute zip entry path: ${entryName}`)
  }
  const segments = normalized.split('/').filter((s) => s.length > 0 && s !== '.')
  if (segments.some((s) => s === '..')) {
    throw new ZipError(`Refusing a zip entry that escapes the target directory: ${entryName}`)
  }
  if (segments.length === 0) {
    throw new ZipError(`Refusing a zip entry with no usable name: ${entryName}`)
  }
  const root = resolve(targetDir)
  const destination = resolve(join(root, ...segments))
  if (!isInside(root, destination)) {
    throw new ZipError(`Refusing a zip entry that escapes the target directory: ${entryName}`)
  }
  return destination
}

/** Reads `length` bytes at `position`, failing rather than returning short. */
async function readAt(
  handle: Awaited<ReturnType<typeof open>>,
  position: number,
  length: number
): Promise<Buffer> {
  const buffer = Buffer.alloc(length)
  const { bytesRead } = await handle.read(buffer, 0, length, position)
  if (bytesRead !== length) {
    throw new ZipError('Truncated archive: the central directory runs past the end of the file.')
  }
  return buffer
}

interface CentralDirectoryLocation {
  offset: number
  size: number
  entryCount: number
}

async function findCentralDirectory(
  handle: Awaited<ReturnType<typeof open>>,
  fileSize: number
): Promise<CentralDirectoryLocation> {
  const windowSize = Math.min(fileSize, EOCD_SEARCH_WINDOW)
  const windowStart = fileSize - windowSize
  const window = await readAt(handle, windowStart, windowSize)

  let eocd = -1
  for (let i = window.length - EOCD_MIN_SIZE; i >= 0; i--) {
    if (window.readUInt32LE(i) === EOCD_SIGNATURE) {
      eocd = i
      break
    }
  }
  if (eocd < 0) {
    throw new ZipError('Not a zip archive: no end-of-central-directory record found.')
  }

  let entryCount = window.readUInt16LE(eocd + 10)
  let size = window.readUInt32LE(eocd + 12)
  let offset = window.readUInt32LE(eocd + 16)

  // ZIP64: any of the three saturated means the real values live in the ZIP64
  // record the locator points at.
  if (entryCount === 0xffff || size === 0xffffffff || offset === 0xffffffff) {
    let locator = -1
    for (let i = eocd - 20; i >= 0; i--) {
      if (window.readUInt32LE(i) === EOCD64_LOCATOR_SIGNATURE) {
        locator = i
        break
      }
    }
    if (locator < 0) {
      throw new ZipError('Zip64 archive without an end-of-central-directory locator.')
    }
    const eocd64Offset = readUInt64LE(window, locator + 8)
    const eocd64 = await readAt(handle, eocd64Offset, 56)
    if (eocd64.readUInt32LE(0) !== EOCD64_SIGNATURE) {
      throw new ZipError('Zip64 end-of-central-directory record is missing or corrupt.')
    }
    entryCount = readUInt64LE(eocd64, 32)
    size = readUInt64LE(eocd64, 40)
    offset = readUInt64LE(eocd64, 48)
  }

  return { offset, size, entryCount }
}

function readUInt64LE(buffer: Buffer, offset: number): number {
  const value = buffer.readBigUInt64LE(offset)
  if (value > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new ZipError('Zip entry is larger than this reader supports.')
  }
  return Number(value)
}

/** Parses the central directory into one record per entry. */
export async function readZipEntries(zipPath: string): Promise<ZipEntry[]> {
  const handle = await open(zipPath, 'r')
  try {
    const { size: fileSize } = await handle.stat()
    if (fileSize < EOCD_MIN_SIZE) {
      throw new ZipError('Not a zip archive: the file is too small to hold a directory.')
    }
    const location = await findCentralDirectory(handle, fileSize)
    const directory = await readAt(handle, location.offset, location.size)

    const entries: ZipEntry[] = []
    let cursor = 0
    for (let i = 0; i < location.entryCount; i++) {
      if (cursor + 46 > directory.length) {
        throw new ZipError('Truncated central directory.')
      }
      if (directory.readUInt32LE(cursor) !== CENTRAL_SIGNATURE) {
        throw new ZipError('Corrupt central directory: bad file-header signature.')
      }
      const versionMadeBy = directory.readUInt16LE(cursor + 4)
      const flags = directory.readUInt16LE(cursor + 8)
      const compressionMethod = directory.readUInt16LE(cursor + 10)
      let compressedSize = directory.readUInt32LE(cursor + 20)
      let uncompressedSize = directory.readUInt32LE(cursor + 24)
      const nameLength = directory.readUInt16LE(cursor + 28)
      const extraLength = directory.readUInt16LE(cursor + 30)
      const commentLength = directory.readUInt16LE(cursor + 32)
      const externalAttributes = directory.readUInt32LE(cursor + 38)
      let localHeaderOffset = directory.readUInt32LE(cursor + 42)
      const nameStart = cursor + 46
      const name = directory.subarray(nameStart, nameStart + nameLength).toString('utf8')

      // ZIP64 extra field (0x0001): only the saturated members are present, in
      // uncompressed / compressed / offset / disk order.
      if (
        uncompressedSize === 0xffffffff ||
        compressedSize === 0xffffffff ||
        localHeaderOffset === 0xffffffff
      ) {
        const extraStart = nameStart + nameLength
        let extraCursor = extraStart
        const extraEnd = extraStart + extraLength
        while (extraCursor + 4 <= extraEnd) {
          const headerId = directory.readUInt16LE(extraCursor)
          const dataSize = directory.readUInt16LE(extraCursor + 2)
          if (headerId === 0x0001) {
            let field = extraCursor + 4
            if (uncompressedSize === 0xffffffff) {
              uncompressedSize = readUInt64LE(directory, field)
              field += 8
            }
            if (compressedSize === 0xffffffff) {
              compressedSize = readUInt64LE(directory, field)
              field += 8
            }
            if (localHeaderOffset === 0xffffffff) {
              localHeaderOffset = readUInt64LE(directory, field)
            }
            break
          }
          extraCursor += 4 + dataSize
        }
      }

      entries.push({
        name,
        compressedSize,
        uncompressedSize,
        compressionMethod,
        localHeaderOffset,
        isDirectory: name.endsWith('/') || name.endsWith('\\'),
        encrypted: (flags & 0x0001) !== 0,
        isLink: versionMadeBy >>> 8 === HOST_UNIX && ((externalAttributes >>> 16) & S_IFMT) === S_IFLNK
      })
      cursor = nameStart + nameLength + extraLength + commentLength
    }
    return entries
  } finally {
    await handle.close()
  }
}

export interface ExtractZipOptions {
  /** Aborts between entries and mid-entry. */
  signal?: AbortSignal
  /**
   * The most bytes the extraction may write. Refused before anything is written when the
   * declared sizes add up to more, and stopped with a `ZipError` as soon as the bytes actually
   * written pass it (a declared size is the archive's word, not a fact). What was written by
   * then stays: the caller extracts into a folder of its own and removes it.
   */
  maxTotalBytes?: number
  /** Refuse the whole archive, before anything is written, when any entry is a symbolic link. */
  refuseLinks?: boolean
  /** Bytes written so far, against the declared total, after every chunk. */
  onProgress?: (writtenBytes: number, totalDeclaredBytes: number) => void
}

/** Hands the size of every chunk that passes to `onBytes`, and fails with the error it returns. */
class ByteCounter extends Transform {
  constructor(private readonly onBytes: (bytes: number) => ZipError | null) {
    super()
  }

  override _transform(chunk: Buffer, _encoding: BufferEncoding, callback: TransformCallback): void {
    const refusal = this.onBytes(chunk.length)
    if (refusal !== null) {
      callback(refusal)
      return
    }
    callback(null, chunk)
  }
}

/**
 * Extracts `zipPath` into `targetDir`, refusing any entry that would write
 * outside it. Returns the absolute paths of the files written.
 */
export async function extractZip(
  zipPath: string,
  targetDir: string,
  options: ExtractZipOptions = {}
): Promise<string[]> {
  const entries = await readZipEntries(zipPath)
  const root = resolve(targetDir)
  const { maxTotalBytes, onProgress } = options
  const totalDeclaredBytes = entries.reduce((sum, entry) => (entry.isDirectory ? sum : sum + entry.uncompressedSize), 0)
  if (options.refuseLinks === true) {
    const link = entries.find((entry) => entry.isLink)
    if (link !== undefined) throw new ZipError(`Refusing a zip entry that is a symbolic link: ${link.name}`)
  }
  if (maxTotalBytes !== undefined && totalDeclaredBytes > maxTotalBytes) {
    throw new ZipError('Refusing an archive that expands to more than the allowed size.')
  }
  await mkdir(root, { recursive: true })

  // Validate every entry *before* writing anything, so a hostile archive
  // cannot half-extract before it is refused.
  const planned: { entry: ZipEntry; destination: string }[] = entries.map((entry) => {
    if (entry.encrypted) {
      throw new ZipError(`Refusing an encrypted zip entry: ${entry.name}`)
    }
    if (
      entry.compressionMethod !== METHOD_STORE &&
      entry.compressionMethod !== METHOD_DEFLATE
    ) {
      throw new ZipError(
        `Unsupported zip compression method ${entry.compressionMethod} for ${entry.name}`
      )
    }
    return { entry, destination: safeEntryPath(root, entry.name) }
  })

  const handle = await open(zipPath, 'r')
  const written: string[] = []
  let writtenBytes = 0
  const counting = maxTotalBytes !== undefined || onProgress !== undefined
  const count = (bytes: number): ZipError | null => {
    writtenBytes += bytes
    if (maxTotalBytes !== undefined && writtenBytes > maxTotalBytes) {
      return new ZipError('Stopped an archive that expanded to more than the allowed size.')
    }
    onProgress?.(writtenBytes, totalDeclaredBytes)
    return null
  }
  try {
    for (const { entry, destination } of planned) {
      options.signal?.throwIfAborted()
      if (entry.isDirectory) {
        await mkdir(destination, { recursive: true })
        continue
      }
      await mkdir(dirname(destination), { recursive: true })

      // A zero-length entry has no data section to stream at all.
      if (entry.compressedSize === 0) {
        await writeFile(destination, '')
        written.push(destination)
        continue
      }

      // The local header repeats the name and carries its own extra field,
      // whose length routinely differs from the central directory's.
      const local = await readAt(handle, entry.localHeaderOffset, 30)
      if (local.readUInt32LE(0) !== LOCAL_SIGNATURE) {
        throw new ZipError(`Corrupt local header for ${entry.name}`)
      }
      const dataStart =
        entry.localHeaderOffset + 30 + local.readUInt16LE(26) + local.readUInt16LE(28)

      const source = createReadStream(zipPath, {
        start: dataStart,
        end: dataStart + entry.compressedSize - 1
      })
      const sink = createWriteStream(destination)
      const pipelineOptions = options.signal === undefined ? {} : { signal: options.signal }
      if (counting) {
        if (entry.compressionMethod === METHOD_STORE) {
          await pipeline(source, new ByteCounter(count), sink, pipelineOptions)
        } else {
          await pipeline(source, createInflateRaw(), new ByteCounter(count), sink, pipelineOptions)
        }
      } else if (entry.compressionMethod === METHOD_STORE) {
        await pipeline(source, sink, pipelineOptions)
      } else {
        await pipeline(source, createInflateRaw(), sink, pipelineOptions)
      }
      written.push(destination)
    }
  } finally {
    await handle.close()
  }
  return written
}
