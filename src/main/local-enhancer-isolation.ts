import { isAbsolute, join, relative, resolve } from 'node:path'
import { LOCAL_ENHANCER_LABEL } from '@shared/config'

/**
 * What Built-in AI · Text's runtime (`LocalEnhancerRuntime`, llama.cpp's llama-server) may touch in this launch,
 * decided once, in the runtime's constructor, before any download, release read, catalogue read,
 * process start or read of another app's folder:
 *
 * 1. `APA_LLAMA_FAKE_ORIGIN` names a test's fake llama-server on this computer (an `http:` origin on 127.0.0.1, ::1
 *    or localhost, nothing but its origin; any other value is ignored). No llama-server is started and nothing is
 *    fetched from GitHub or Hugging Face: the release list, the archives, the published catalogue and the model
 *    files are read from that origin, at the real hosts' own paths, and the runtime talks to it as the running
 *    llama-server. Files are written (a build installed, a model downloaded) only under `APA_APP_DATA_ROOT`.
 * 2. Otherwise, with `APA_APP_DATA_ROOT` set (every test launch), llama.cpp reads "not installed" whatever is on the
 *    disk, and every install, download, release or catalogue read and server start is refused before any network or
 *    process use.
 * 3. Otherwise the real thing.
 *
 * Under a test data root (1 or 2) the default storage root is a folder inside it
 * (`localEnhancerTestStorageRoot`), never this computer's `%LOCALAPPDATA%\ai_prompt_writer\local_enhancer`, so a
 * test launch neither reads nor writes the real one; sd.cpp, which shares the root, is handed the same default.
 * Another app's folder (LM Studio's) is read only in a real launch, and so is the developer's own llama-server
 * (`AI_PROMPT_WRITER_LLAMA_SERVER_PATH`).
 *
 * The runtime reads nothing else of these variables, and no test can reach GitHub, Hugging Face, a real llama-server,
 * LM Studio's folders or this computer's storage root: each sets one of the two, or passes a policy in.
 */

export const LLAMA_FAKE_ORIGIN_ENV = 'APA_LLAMA_FAKE_ORIGIN'
export const LLAMA_APP_DATA_ROOT_ENV = 'APA_APP_DATA_ROOT'

export type LocalEnhancerIsolation =
  | { readonly mode: 'real' }
  /**
   * `origin` is the fake server's origin, `http://<loopback host>:<port>`, with no trailing slash; `dataRoot` the
   * test's `APA_APP_DATA_ROOT`, or null when none is set (then nothing is written).
   */
  | { readonly mode: 'fake'; readonly origin: string; readonly dataRoot: string | null }
  | { readonly mode: 'off'; readonly dataRoot: string }

/** The refusal under a test data root with no fake server, in the app's words. */
export const LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL = `${LOCAL_ENHANCER_LABEL} is not available in this test environment.`

/** The refusal of a write outside the test's own folder while a fake server stands in. */
export const LOCAL_ENHANCER_FAKE_OUTSIDE_REFUSAL = `In this test environment, ${LOCAL_ENHANCER_LABEL} writes only into the test’s own folder.`

/**
 * Where llama.cpp's archives are downloaded from under a fake origin: github.com's own path for them, on the fake, so
 * the fake serves every host the runtime reads (GitHub's API, its release downloads, Hugging Face) at that host's
 * paths on one origin.
 */
export const LLAMA_FAKE_RELEASES_PATH = '/ggml-org/llama.cpp/releases/download'

/**
 * Under a fake origin, where the runtime tells the fake the launch it would have made (`POST`, `{ build, args }`):
 * the argument vector llama-server would have been given, so a test can read it, and refuse it as a server that
 * exits while starting (any answer but 200, `{ code }` its exit code). Never a path of the real llama-server.
 */
export const LLAMA_FAKE_LAUNCH_PATH = '/__apa/launch'

/** Under a fake origin, where the runtime tells the fake that the server it stood in for was stopped (`POST`). */
export const LLAMA_FAKE_STOP_PATH = '/__apa/stop'

const LOOPBACK_HOSTS: ReadonlySet<string> = new Set(['127.0.0.1', '[::1]', 'localhost'])

/** A loopback `http:` origin, or null for anything else. */
export function llamaFakeOrigin(value: string | undefined): string | null {
  if (value === undefined || value.trim() === '') return null
  let url: URL
  try {
    url = new URL(value.trim())
  } catch {
    return null
  }
  if (url.protocol !== 'http:' || url.username !== '' || url.password !== '') return null
  if (!LOOPBACK_HOSTS.has(url.hostname)) return null
  if ((url.pathname !== '/' && url.pathname !== '') || url.search !== '' || url.hash !== '') return null
  return url.origin
}

function setting(env: NodeJS.ProcessEnv, name: string): string | null {
  const value = env[name]
  return typeof value === 'string' && value.trim().length > 0 ? value.trim() : null
}

export function localEnhancerIsolationPolicy(env: NodeJS.ProcessEnv = process.env): LocalEnhancerIsolation {
  const origin = llamaFakeOrigin(env[LLAMA_FAKE_ORIGIN_ENV])
  const dataRoot = setting(env, LLAMA_APP_DATA_ROOT_ENV)
  if (origin !== null) return { mode: 'fake', origin, dataRoot }
  if (dataRoot !== null) return { mode: 'off', dataRoot }
  return { mode: 'real' }
}

/**
 * The default storage root under a test data root: the place `%LOCALAPPDATA%\ai_prompt_writer\local_enhancer`
 * takes when `LOCALAPPDATA` is `<data root>\localappdata`. Null
 * in a real launch, and under a fake origin with no data root (nothing is written there).
 */
export function localEnhancerTestStorageRoot(policy: LocalEnhancerIsolation): string | null {
  if (policy.mode === 'real' || policy.dataRoot === null) return null
  return join(policy.dataRoot, 'localappdata', 'ai_prompt_writer', 'local_enhancer')
}

/** The hosts the runtime reads under a fake origin, every one of them that origin; null in any other mode. */
export function localEnhancerFakeEndpoints(
  policy: LocalEnhancerIsolation
): { readonly huggingFace: string; readonly llamaReleases: string; readonly githubApi: string } | null {
  if (policy.mode !== 'fake') return null
  return {
    huggingFace: policy.origin,
    llamaReleases: `${policy.origin}${LLAMA_FAKE_RELEASES_PATH}`,
    githubApi: policy.origin
  }
}

function isInside(root: string, path: string): boolean {
  const rel = relative(resolve(root), resolve(path))
  return rel === '' || (rel.length > 0 && !rel.startsWith('..') && !isAbsolute(rel))
}

/**
 * Null when the runtime may write `path` (a model file, a build's folder, an archive) in this launch; else the
 * sentence why not. A real launch writes where it always did; a test data root with no fake writes nothing; under a
 * fake origin only inside the test's `APA_APP_DATA_ROOT`.
 */
export function localEnhancerWriteProblem(policy: LocalEnhancerIsolation, path: string): string | null {
  if (policy.mode === 'real') return null
  if (policy.mode === 'off') return LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL
  return policy.dataRoot !== null && isInside(policy.dataRoot, path) ? null : LOCAL_ENHANCER_FAKE_OUTSIDE_REFUSAL
}

/**
 * Null when the runtime may read GitHub's or Hugging Face's answers (a release list, a published catalogue, a file)
 * in this launch, from the real hosts or the fake; the refusal under a test data root with no fake.
 */
export function localEnhancerNetworkProblem(policy: LocalEnhancerIsolation): string | null {
  return policy.mode === 'off' ? LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL : null
}

/**
 * Whether another app's folder (LM Studio's settings and models) may be read: only in a real launch. Under a test
 * hook it is never read, fake or not, so no test reaches anyone's LM Studio.
 */
export function localEnhancerReadsOtherApps(policy: LocalEnhancerIsolation): boolean {
  return policy.mode === 'real'
}

/**
 * Whether the developer's own llama-server (`AI_PROMPT_WRITER_LLAMA_SERVER_PATH`) is
 * honoured: only in a real launch. A test launch inherits the developer's environment, and would otherwise start it.
 */
export function localEnhancerHonoursDeveloperServer(policy: LocalEnhancerIsolation): boolean {
  return policy.mode === 'real'
}
