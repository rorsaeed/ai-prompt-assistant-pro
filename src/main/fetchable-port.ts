import { createServer, type Server } from 'node:net'

/**
 * The Fetch standard's "bad ports" (fetch.spec.whatwg.org/#port-blocking). Node's
 * fetch refuses to connect to any of them — `TypeError: fetch failed`, cause
 * `bad port` — and Chromium refuses them as `ERR_UNSAFE_PORT`.
 *
 * Asking the OS for port 0 normally lands far above them, because Windows' default
 * ephemeral range is 49152-65535. But that range is configurable
 * (`netsh int ipv4 set dynamicport`), and on a machine where it starts at 1024 the
 * OS now and then hands out 5060, 6000 or 6667. A local server started there —
 * llama-server — runs fine and answers nothing the app can fetch.
 */
export const FETCH_BLOCKED_PORTS: ReadonlySet<number> = new Set([
  1, 7, 9, 11, 13, 15, 17, 19, 20, 21, 22, 23, 25, 37, 42, 43, 53, 69, 77, 79, 87, 95, 101, 102,
  103, 104, 109, 110, 111, 113, 115, 117, 119, 123, 135, 137, 139, 143, 161, 179, 389, 427, 465,
  512, 513, 514, 515, 526, 530, 531, 532, 540, 548, 554, 556, 563, 587, 601, 636, 989, 990, 993,
  995, 1719, 1720, 1723, 2049, 3659, 4045, 4190, 5060, 5061, 6000, 6566, 6665, 6666, 6667, 6668,
  6669, 6679, 6697, 10080
])

/**
 * Far more than needed: the blocked ports are a few dozen of thousands, and the
 * longest consecutive run of them (6665-6669) is five.
 */
const MAX_ATTEMPTS = 64

function listenOnce(server: Server, host: string): Promise<number> {
  return new Promise((resolve, reject) => {
    const onError = (error: Error): void => reject(error)
    server.once('error', onError)
    server.listen(0, host, () => {
      server.off('error', onError)
      const address = server.address()
      resolve(typeof address === 'object' && address !== null ? address.port : 0)
    })
  })
}

/**
 * Listens `server` on a loopback port the OS chooses, choosing again while the OS
 * picks a port fetch refuses. Resolves with the port it is listening on.
 */
export async function listenOnFetchablePort(server: Server, host = '127.0.0.1'): Promise<number> {
  for (let attempt = 0; attempt < MAX_ATTEMPTS; attempt++) {
    const port = await listenOnce(server, host)
    if (!FETCH_BLOCKED_PORTS.has(port)) return port
    await new Promise<void>((resolve) => server.close(() => resolve()))
  }
  throw new Error(`No ${host} port outside fetch's blocked list after ${MAX_ATTEMPTS} attempts.`)
}

/** A free loopback port `fetch` agrees to connect to. */
export async function findFreePort(): Promise<number> {
  const server = createServer()
  const port = await listenOnFetchablePort(server)
  await new Promise<void>((resolve) => server.close(() => resolve()))
  return port
}
