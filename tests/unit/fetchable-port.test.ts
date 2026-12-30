import { EventEmitter } from 'node:events'
import { createServer as createHttpServer } from 'node:http'
import type { Server } from 'node:net'
import { describe, expect, it } from 'vitest'
import { FETCH_BLOCKED_PORTS, listenOnFetchablePort } from '../../src/main/fetchable-port'

/**
 * A free port is not enough: fetch refuses the Fetch standard's "bad ports", and a
 * machine whose ephemeral range starts at 1024 (this repository's own development
 * machine) is handed them now and then. That made the Local Enhancer's tests fail at
 * random with `fetch failed` / `bad port`, and would leave llama-server or
 * whisper-server running where the app cannot reach it.
 */

/** A `net.Server` stand-in that the OS hands `ports` in order. */
class FakeServer extends EventEmitter {
  listens = 0
  closes = 0
  private current = 0

  constructor(
    private readonly ports: number[],
    private readonly failWith: Error | null = null
  ) {
    super()
  }

  listen(_port: number, _host: string, onListening: () => void): this {
    this.listens++
    if (this.failWith !== null) {
      const error = this.failWith
      queueMicrotask(() => this.emit('error', error))
      return this
    }
    this.current = this.ports.shift() ?? this.current
    queueMicrotask(onListening)
    return this
  }

  address(): { port: number; address: string; family: string } {
    return { port: this.current, address: '127.0.0.1', family: 'IPv4' }
  }

  close(onClosed?: () => void): this {
    this.closes++
    queueMicrotask(() => onClosed?.())
    return this
  }
}

describe('fetchable port', () => {
  it('lists ports that fetch really refuses', async () => {
    for (const port of [5060, 6000, 6667, 10080]) {
      expect(FETCH_BLOCKED_PORTS.has(port)).toBe(true)
      await expect(fetch(`http://127.0.0.1:${port}/`)).rejects.toMatchObject({
        cause: { message: 'bad port' }
      })
    }
  })

  it('chooses again while the OS hands out blocked ports', async () => {
    const server = new FakeServer([6000, 6665, 6666, 51234])
    await expect(listenOnFetchablePort(server as unknown as Server)).resolves.toBe(51234)
    expect(server.listens).toBe(4)
    // Every refused port was released; the kept one is still listening.
    expect(server.closes).toBe(3)
  })

  it('keeps the first port when fetch accepts it', async () => {
    const server = new FakeServer([51234])
    await expect(listenOnFetchablePort(server as unknown as Server)).resolves.toBe(51234)
    expect(server.closes).toBe(0)
  })

  it('reports a listen failure instead of hanging', async () => {
    const server = new FakeServer([], new Error('EACCES'))
    await expect(listenOnFetchablePort(server as unknown as Server)).rejects.toThrow('EACCES')
  })

  it('gives up rather than loop forever', async () => {
    const server = new FakeServer(Array.from({ length: 100 }, () => 6000))
    await expect(listenOnFetchablePort(server as unknown as Server)).rejects.toThrow(
      /outside fetch's blocked list/
    )
  })

  it('serves on a real port that fetch reaches', async () => {
    const server = createHttpServer((_req, res) => res.end('ok'))
    try {
      const port = await listenOnFetchablePort(server)
      expect(FETCH_BLOCKED_PORTS.has(port)).toBe(false)
      const response = await fetch(`http://127.0.0.1:${port}/`)
      expect(await response.text()).toBe('ok')
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()))
    }
  })

})
