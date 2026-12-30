import type { ChildProcess } from 'node:child_process'
import { GenerationCancelledError } from '../providers/errors'
import type { ChildEnvironment } from './child-env'
import type { ExecutableRef } from './executable'
import { launchProcess, type SpawnFunction } from './launch'
import { killProcessTree } from './tree-kill'

/**
 * Run a program to completion and collect what it printed: version probes and status commands.
 *
 * Output is bounded (the first `maxOutputBytes` of each stream are kept, the rest counted and
 * dropped), a timeout kills the tree and is reported as `timedOut`, and an abort kills the tree
 * and rejects with `GenerationCancelledError`, the app's "the user stopped it" signal. A non-zero
 * exit is a result, not a rejection; only a failure to start at all (a missing file) rejects.
 */

export const DEFAULT_CAPTURE_TIMEOUT_MS = 10_000
export const DEFAULT_MAX_CAPTURE_BYTES = 1024 * 1024
/**
 * After the child exits, how long to wait for its pipes to close. A grandchild that inherited
 * them could otherwise hold the result back for as long as it lives.
 */
const CLOSE_GRACE_MS = 2_000

export interface CaptureResult {
  /** The exit code, or null when the process was killed (timeout) or ended by a signal. */
  exitCode: number | null
  stdout: string
  stderr: string
  timedOut: boolean
  /** True when a stream printed more than `maxOutputBytes` and was cut. */
  stdoutTruncated: boolean
  stderrTruncated: boolean
}

export interface CaptureOptions {
  cwd: string
  env: ChildEnvironment
  timeoutMs?: number
  signal?: AbortSignal
  /** Per stream. */
  maxOutputBytes?: number
  /** Written to stdin, which is then closed. Without it stdin is closed at once. */
  stdin?: string
  spawnImpl?: SpawnFunction
  killTreeImpl?: (child: ChildProcess) => Promise<void>
}

class BoundedBuffer {
  private readonly chunks: Buffer[] = []
  private kept = 0
  truncated = false

  constructor(private readonly limit: number) {}

  add(chunk: Buffer): void {
    const room = this.limit - this.kept
    if (room <= 0) {
      if (chunk.length > 0) this.truncated = true
      return
    }
    if (chunk.length > room) {
      this.chunks.push(Buffer.from(chunk.subarray(0, room)))
      this.kept += room
      this.truncated = true
      return
    }
    this.chunks.push(Buffer.from(chunk))
    this.kept += chunk.length
  }

  text(): string {
    return Buffer.concat(this.chunks).toString('utf8')
  }
}

function toBuffer(chunk: Buffer | string): Buffer {
  return typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : chunk
}

export function runAndCapture(
  executable: ExecutableRef,
  args: readonly string[],
  options: CaptureOptions
): Promise<CaptureResult> {
  const signal = options.signal
  if (signal?.aborted === true) return Promise.reject(new GenerationCancelledError())

  const limit = options.maxOutputBytes ?? DEFAULT_MAX_CAPTURE_BYTES
  const timeoutMs = options.timeoutMs ?? DEFAULT_CAPTURE_TIMEOUT_MS
  const killTree = options.killTreeImpl ?? ((child: ChildProcess) => killProcessTree(child))

  return new Promise<CaptureResult>((resolve, reject) => {
    let child: ChildProcess
    try {
      child = launchProcess(executable, args, {
        cwd: options.cwd,
        env: options.env,
        stdio: ['pipe', 'pipe', 'pipe'],
        ...(options.spawnImpl === undefined ? {} : { spawnImpl: options.spawnImpl })
      })
    } catch (error) {
      reject(error instanceof Error ? error : new Error('The program could not be started.'))
      return
    }

    const stdout = new BoundedBuffer(limit)
    const stderr = new BoundedBuffer(limit)
    let settled = false
    let timedOut = false
    let aborted = false
    let exitCode: number | null = null
    let closeGrace: NodeJS.Timeout | undefined

    const cleanup = (): void => {
      clearTimeout(timer)
      if (closeGrace !== undefined) clearTimeout(closeGrace)
      signal?.removeEventListener('abort', onAbort)
    }

    const finish = (): void => {
      if (settled) return
      settled = true
      cleanup()
      if (aborted) {
        reject(new GenerationCancelledError())
        return
      }
      resolve({
        exitCode: timedOut ? null : exitCode,
        stdout: stdout.text(),
        stderr: stderr.text(),
        timedOut,
        stdoutTruncated: stdout.truncated,
        stderrTruncated: stderr.truncated
      })
    }

    const stop = (): void => {
      void killTree(child).then(() => {
        // The pipes may stay open if a grandchild escaped the kill; do not wait on them.
        child.stdout?.destroy()
        child.stderr?.destroy()
        finish()
      })
    }

    const timer = setTimeout(() => {
      if (settled) return
      timedOut = true
      stop()
    }, timeoutMs)
    timer.unref()

    function onAbort(): void {
      if (settled) return
      aborted = true
      stop()
    }
    signal?.addEventListener('abort', onAbort, { once: true })

    child.stdout?.on('data', (chunk: Buffer | string) => stdout.add(toBuffer(chunk)))
    child.stderr?.on('data', (chunk: Buffer | string) => stderr.add(toBuffer(chunk)))
    // A child that exits before reading its input makes the write fail with EPIPE.
    child.stdin?.on('error', () => undefined)

    child.once('error', (error) => {
      if (settled) return
      settled = true
      cleanup()
      reject(error)
    })
    child.once('exit', (code) => {
      exitCode = code
      closeGrace = setTimeout(() => {
        child.stdout?.destroy()
        child.stderr?.destroy()
        finish()
      }, CLOSE_GRACE_MS)
      closeGrace.unref()
    })
    child.once('close', () => {
      if (timedOut || aborted) return
      finish()
    })

    if (options.stdin !== undefined) child.stdin?.end(options.stdin, 'utf8')
    else child.stdin?.end()
  })
}
