import { join } from 'node:path'
import { buildChildEnvironment } from './process/child-env'
import { runAndCapture } from './process/capture'

/**
 * How much memory this computer's graphics card has, so the search can guess whether a model sits on it.
 *
 * Windows keeps it in the display class's registry key, one subkey per adapter: `HardwareInformation.qwMemorySize`,
 * written by the driver of a card with memory of its own. It is read with the system's own `reg.exe`, once per launch
 * of the app, and nothing else of the key is. (`Win32_VideoController.AdapterRAM` is a 32-bit number and stops at
 * 4 GB.) An adapter that shares the computer's memory writes no such value or a small one, and a remote desktop's
 * writes none. Several cards: the largest, since llama.cpp fills one before it needs another.
 *
 * Checked on one NVIDIA card (an RTX 3090 reads 0x600000000, 24 GiB); on AMD and Intel it was not, and null, "not
 * known", is a real answer everywhere it is used.
 */

const DISPLAY_CLASS_KEY =
  'HKLM\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}'
const MEMORY_VALUE = 'HardwareInformation.qwMemorySize'
const READ_TIMEOUT_MS = 5_000

/** The most memory of one adapter in `reg query`'s answer, in bytes; null when it names none. */
export function parseGraphicsMemory(output: string): number | null {
  let most = 0
  for (const match of output.matchAll(/HardwareInformation\.qwMemorySize[ \t]+REG_QWORD[ \t]+0x([0-9a-f]{1,16})/giu)) {
    const bytes = Number.parseInt(match[1] ?? '', 16)
    if (Number.isSafeInteger(bytes) && bytes > most) most = bytes
  }
  return most > 0 ? most : null
}

export async function readGraphicsMemory(env: NodeJS.ProcessEnv = process.env): Promise<number | null> {
  if (process.platform !== 'win32') return null
  const root = env['SystemRoot'] ?? env['SYSTEMROOT'] ?? 'C:\\Windows'
  try {
    const result = await runAndCapture(
      { path: join(root, 'System32', 'reg.exe'), kind: 'exe' },
      ['query', DISPLAY_CLASS_KEY, '/s', '/v', MEMORY_VALUE],
      { cwd: root, env: buildChildEnvironment({ base: env }), timeoutMs: READ_TIMEOUT_MS, maxOutputBytes: 256 * 1024 }
    )
    // `reg.exe` ends with 1 when a subkey could not be opened, and has still printed those it read.
    return parseGraphicsMemory(result.stdout)
  } catch {
    return null
  }
}

/**
 * The card's memory as the app knows it: read once, when something first asks for it, and never again. `bytes` answers
 * at once with what is known, so nothing has to wait for the read (the model list, is pushed again after it).
 */
export class GraphicsMemory {
  private reading: Promise<number | null> | null = null
  private known: number | null | undefined = undefined

  /** `read` is `readGraphicsMemory` in the app, and answers null in a test, which never depends on its machine. */
  constructor(private readonly read: () => Promise<number | null> = readGraphicsMemory) {}

  /** Undefined until it was read; null when it could not be. */
  get bytes(): number | null | undefined {
    return this.known
  }

  /** Reads it the first time; `onRead` is told once, by the call that began the reading. */
  load(onRead?: () => void): Promise<number | null> {
    this.reading ??= this.read()
      .catch(() => null)
      .then((bytes) => {
        this.known = bytes
        onRead?.()
        return bytes
      })
    return this.reading
  }
}
