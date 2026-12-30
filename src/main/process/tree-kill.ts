import { execFile, type ChildProcess } from 'node:child_process'
import { join } from 'node:path'

/**
 * Stopping a child and everything it started.
 *
 * On Windows `child.kill` ends only the process Node started, so a CLI's helpers, or the real
 * program behind a `cmd.exe` shim, would survive it holding pipes, ports or a GPU. Only
 * `taskkill /T` walks the tree.
 */

/** `taskkill /pid <pid> /T /F` — the whole tree, not just the parent. */
export function killTreeArgs(pid: number): string[] {
  return ['/pid', String(pid), '/T', '/F']
}

/**
 * Fire-and-forget tree kill. Moved here unchanged from `local-enhancer.ts`, whose llama-server
 * spawns CUDA helper children; `child.kill` leaves them holding the GPU and the port.
 */
export function defaultKillTree(child: ChildProcess): void {
  const pid = child.pid
  if (pid === undefined) {
    child.kill()
    return
  }
  if (process.platform === 'win32') {
    execFile('taskkill', killTreeArgs(pid), () => {
      // An already-dead tree is not an error; there is nothing to report to.
    })
    return
  }
  try {
    child.kill('SIGKILL')
  } catch {
    // Already gone.
  }
}

/** How long {@link killProcessTree} waits for the child's exit before giving up waiting. */
export const KILL_EXIT_WAIT_MS = 5_000

/** Runs `taskkill` with the given arguments and reports its exit code (null if it never ran). */
export type TaskkillRunner = (args: readonly string[]) => Promise<number | null>

export interface KillTreeOptions {
  platform?: NodeJS.Platform
  /** The environment `SystemRoot` is read from, to find the absolute `taskkill.exe`. */
  env?: Readonly<Record<string, string | undefined>>
  taskkillImpl?: TaskkillRunner
  exitWaitMs?: number
}

function hasExited(child: ChildProcess): boolean {
  return child.exitCode !== null || child.signalCode !== null
}

function systemTaskkill(env: Readonly<Record<string, string | undefined>>): TaskkillRunner {
  const root = env['SystemRoot'] ?? env['SYSTEMROOT'] ?? env['windir'] ?? 'C:\\Windows'
  const file = join(root, 'System32', 'taskkill.exe')
  return (args) =>
    new Promise((resolve) => {
      execFile(file, [...args], { windowsHide: true, timeout: 10_000 }, (error) => {
        if (error === null) {
          resolve(0)
          return
        }
        resolve(typeof error.code === 'number' ? error.code : null)
      })
    })
}

function waitForExit(child: ChildProcess, waitMs: number): Promise<void> {
  if (hasExited(child)) return Promise.resolve()
  return new Promise((resolve) => {
    const done = (): void => {
      clearTimeout(timer)
      child.off('exit', done)
      resolve()
    }
    const timer = setTimeout(done, waitMs)
    timer.unref()
    child.once('exit', done)
  })
}

/** Kills a process this one did not start, with its tree. Never rejects. */
export async function killProcessTreeById(pid: number): Promise<void> {
  if (process.platform === 'win32') {
    await systemTaskkill(process.env)(killTreeArgs(pid))
    return
  }
  try {
    process.kill(pid, 'SIGKILL')
  } catch {
    // Already gone.
  }
}

const inFlight = new WeakMap<ChildProcess, Promise<void>>()

async function killOnce(child: ChildProcess, options: KillTreeOptions): Promise<void> {
  const pid = child.pid
  // Never started (the spawn failed) or already reaped: nothing to stop, nothing to wait for.
  if (pid === undefined || hasExited(child)) return
  const platform = options.platform ?? process.platform
  const waitMs = options.exitWaitMs ?? KILL_EXIT_WAIT_MS

  if (platform === 'win32') {
    const taskkill = options.taskkillImpl ?? systemTaskkill(options.env ?? process.env)
    let code: number | null = null
    try {
      code = await taskkill(killTreeArgs(pid))
    } catch {
      code = null
    }
    // taskkill reports a refused kill through its exit code, not by throwing. A non-zero code
    // also covers "process not found" for a tree that died meanwhile; the plain kill below is
    // then a harmless no-op.
    if (code !== 0 && !hasExited(child)) {
      try {
        child.kill()
      } catch {
        // Already gone.
      }
    }
    await waitForExit(child, waitMs)
    return
  }

  try {
    child.kill('SIGKILL')
  } catch {
    // Already gone.
  }
  await waitForExit(child, waitMs)
}

/**
 * Kills `child` and its whole tree and resolves once it has exited (or after
 * {@link KILL_EXIT_WAIT_MS}, so a kill that never lands cannot hang the caller). Idempotent:
 * concurrent calls share one kill, and a child that is already gone resolves at once. Never
 * rejects.
 */
export function killProcessTree(child: ChildProcess, options: KillTreeOptions = {}): Promise<void> {
  const existing = inFlight.get(child)
  if (existing !== undefined) return existing
  const pending = killOnce(child, options).catch(() => undefined)
  inFlight.set(child, pending)
  return pending
}
