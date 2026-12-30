// A stand-in for `llama-server.exe`.
//
// It parses the same argv the real binary gets, answers `GET /v1/models` with
// 200 once it is listening, and serves `POST /v1/chat/completions`. That is
// everything `LocalEnhancerRuntime`, its readiness probe and the Local Enhancer
// chat path actually depend on, so the lifecycle tests drive a real child
// process over a real socket — no mocked spawn, no mocked fetch.
//
// `/v1/chat/completions` answers SSE when the body asks for `stream: true`, and
// a single llama.cpp-shaped JSON object otherwise — `choices`, `usage` and the
// `timings` block `GenerationStats.fromLlamaCppResponse` reads. The Local
// Enhancer path always sends `stream: false`.
//
// Behaviour is scripted through the environment so one fixture covers the
// happy path, the slow start and the crash:
//
//   FAKE_LLAMA_READY_DELAY_MS  wait this long before listening
//   FAKE_LLAMA_EXIT_AFTER_MS   exit instead of ever listening
//   FAKE_LLAMA_EXIT_CODE       the code used by the two exit paths (default 9)
//   FAKE_LLAMA_CHAT_STATUS     answer chat completions with this status instead
//
// It takes the key its `--api-key-file` holds, read from its working folder as the real one reads it, and
// refuses every llama-server path without it, in llama.cpp's words. Started with no key file, it refuses them all,
// so a launch that forgot the key never looks ready. The two `/__` paths below are the test's own and need none.
//
// `GET /__exit` makes a listening server die, which is how the crash-after-ready
// case is provoked. `GET /__last` returns the body of the most recent
// `/v1/chat/completions` request, so a test can assert what was actually sent
// without mocking fetch.

import { readFileSync } from 'node:fs'
import { createServer } from 'node:http'

const argv = process.argv.slice(2)

function flag(name) {
  const index = argv.indexOf(name)
  return index < 0 ? null : (argv[index + 1] ?? null)
}

const host = flag('--host') ?? '127.0.0.1'
const port = Number(flag('--port') ?? '0')
const modelPath = flag('-m') ?? ''
const keyFile = flag('--api-key-file')
const apiKeys =
  keyFile === null
    ? []
    : readFileSync(keyFile, 'utf8')
        .split(/\r?\n/)
        .filter((line) => line.length > 0 && !line.startsWith('#'))
const exitCode = Number(process.env['FAKE_LLAMA_EXIT_CODE'] ?? '9')
const chatStatus = Number(process.env['FAKE_LLAMA_CHAT_STATUS'] ?? '200')

// Written to stdout, which the runtime tees into its log file.
process.stdout.write(`fake-llama-server argv=${JSON.stringify(argv)}\n`)
process.stdout.write(`fake-llama-server cwd=${process.cwd()}\n`)

const exitAfter = process.env['FAKE_LLAMA_EXIT_AFTER_MS']
if (exitAfter !== undefined) {
  setTimeout(() => process.exit(exitCode), Number(exitAfter))
} else {
  /** The raw body of the most recent `/v1/chat/completions` request. */
  let lastChatBody = null

  const server = createServer((req, res) => {
    const bearer = (req.headers.authorization ?? '').replace(/^Bearer /, '')
    if (!req.url.startsWith('/__') && !apiKeys.includes(bearer)) {
      res.writeHead(401, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ error: { message: 'Invalid API Key', type: 'authentication_error', code: 401 } }))
      return
    }
    if (req.url === '/v1/models') {
      const body = JSON.stringify({
        object: 'list',
        data: [{ id: modelPath, object: 'model' }]
      })
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(body)
      return
    }
    if (req.url === '/__last') {
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(lastChatBody ?? 'null')
      return
    }
    if (req.url === '/v1/chat/completions') {
      let raw = ''
      req.on('data', (chunk) => {
        raw += chunk
      })
      req.on('end', () => {
        lastChatBody = raw
        if (chatStatus !== 200) {
          res.writeHead(chatStatus, { 'content-type': 'application/json' })
          res.end(JSON.stringify({ error: { message: 'model not loaded' } }))
          return
        }

        let wantsStream = true
        try {
          wantsStream = JSON.parse(raw).stream !== false
        } catch {
          wantsStream = true
        }

        if (!wantsStream) {
          res.writeHead(200, { 'content-type': 'application/json' })
          res.end(
            JSON.stringify({
              choices: [
                {
                  index: 0,
                  finish_reason: 'stop',
                  message: {
                    role: 'assistant',
                    content: '<think>weighing it up</think>A cinematic prompt.'
                  }
                }
              ],
              usage: { completion_tokens: 42 },
              timings: { predicted_per_second: 21.5, predicted_ms: 1950 }
            })
          )
          return
        }

        res.writeHead(200, {
          'content-type': 'text/event-stream',
          'cache-control': 'no-cache'
        })
        for (const piece of ['Hello', ' from', ' the', ' fake', ' server']) {
          res.write(
            `data: ${JSON.stringify({
              choices: [{ delta: { content: piece }, index: 0 }]
            })}\n\n`
          )
        }
        res.write('data: [DONE]\n\n')
        res.end()
      })
      return
    }
    if (req.url === '/__exit') {
      res.writeHead(200, { 'content-type': 'text/plain' })
      res.end('bye')
      setTimeout(() => process.exit(exitCode), 10)
      return
    }
    res.writeHead(404, { 'content-type': 'text/plain' })
    res.end('not found')
  })

  const delay = Number(process.env['FAKE_LLAMA_READY_DELAY_MS'] ?? '0')
  setTimeout(() => server.listen(port, host), delay)
}
