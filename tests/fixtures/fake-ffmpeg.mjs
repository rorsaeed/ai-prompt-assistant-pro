/**
 * A stand-in for ffmpeg's raw-frame pipe, run as a **real** child process.
 *
 * The orchestration tests drive an in-process fake, which is fast and
 * deterministic; this script exists for the one thing that cannot be faked in
 * process — proving that cancelling a scan really kills the decoder. It streams
 * rgb24 frames forever, with a `showinfo` line per frame on stderr, so a run has
 * to be stopped rather than waited out.
 *
 * Usage: `node fake-ffmpeg.mjs <width> <height> [intervalMs]`. The arguments the
 * service would have passed are ignored: this is spawned through an injected
 * `spawnImpl`, not by argument translation.
 */

const width = Number.parseInt(process.argv[2] ?? '64', 10)
const height = Number.parseInt(process.argv[3] ?? '36', 10)
const intervalMs = Number.parseInt(process.argv[4] ?? '5', 10)

const frameBytes = width * height * 3
let frame = 0

const timer = setInterval(() => {
  const buffer = Buffer.alloc(frameBytes, frame % 256)
  process.stderr.write(
    `[Parsed_showinfo_0 @ 0] n:${frame} pts:${frame * 512} pts_time:${(frame / 30).toFixed(6)}\n`
  )
  process.stdout.write(buffer)
  frame += 1
}, intervalMs)

// Nothing here should outlive its parent's kill, and an unref'd timer would let
// the process exit on its own and make the cancellation assertion meaningless.
timer.ref()
