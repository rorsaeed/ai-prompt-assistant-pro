import { randomBytes } from 'node:crypto'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import {
  endServerLeftovers,
  isProgramInRuntimeFolder,
  type ServerLeftoverSweep,
  type ServerLeftoverSweepOptions
} from './process/server-leftovers'

/**
 * The key of Built-in AI · Text's llama-server, and the folder that carries it.
 *
 * llama-server answers any web origin, so without a key a page open in a browser on this computer could use the loaded
 * model. Every launch therefore has a random key of its own, handed over in a file
 * of the launch's own temp folder, named by `--api-key-file`, and sent on every request MAIN makes to that server. It is
 * never in the argument vector, a log, the status or anything that crosses the IPC bridge.
 *
 * **A server is an address and its key, one value** (`LocalEnhancerServer`): whoever is given the address to ask is given
 * the key with it, so no request path can be written that knows one and not the other.
 */
export interface LocalEnhancerServer {
  readonly baseUrl: string
  readonly apiKey: string
}

/** The headers every request to llama-server carries. */
export function localEnhancerAuthHeaders(server: LocalEnhancerServer): Record<string, string> {
  return { Authorization: `Bearer ${server.apiKey}` }
}

export const LLAMA_LAUNCH_PREFIX = 'apa-llama-'
export const LLAMA_KEY_FILE = 'key.txt'
export const LLAMA_SERVER_EXE = 'llama-server.exe'

/**
 * A key for one launch: 256 random bits. llama-server's most verbose log names a lone key by its last four characters,
 * so every key ends in the same ones, which say nothing of it.
 */
export function newLlamaServerKey(): string {
  return `${randomBytes(32).toString('base64url')}-apa`
}

/** Makes one launch's folder with its key file, and returns the folder. */
export async function makeLlamaLaunchFolder(tempRoot: string, key: string): Promise<string> {
  await mkdir(tempRoot, { recursive: true })
  const folder = await mkdtemp(join(tempRoot, LLAMA_LAUNCH_PREFIX))
  try {
    await writeFile(join(folder, LLAMA_KEY_FILE), `${key}\n`, { encoding: 'utf8', mode: 0o600 })
  } catch (error) {
    await removeLlamaLaunchFolder(folder)
    throw error
  }
  return folder
}

/** Never rejects: a folder that cannot be removed now is the next launch's (`endLlamaLeftovers`). */
export async function removeLlamaLaunchFolder(folder: string): Promise<void> {
  await rm(folder, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }).catch(() => undefined)
}

/** Whether a program is a `llama-server.exe` the app installed: never the user's own, nor another app's. */
export function isLlamaServerProgram(path: string): boolean {
  return isProgramInRuntimeFolder(path, LLAMA_SERVER_EXE, 'llama_cpp')
}

/** Ends the llama-servers of runs of the app that are gone, and removes their folders. Never rejects. */
export function endLlamaLeftovers(options: ServerLeftoverSweepOptions): Promise<ServerLeftoverSweep> {
  return endServerLeftovers({ launchPrefix: LLAMA_LAUNCH_PREFIX, isServerProgram: isLlamaServerProgram }, options)
}
